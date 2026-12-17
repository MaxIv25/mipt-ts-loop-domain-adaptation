"""Pure-Python checks for the durable mask evaluation records."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from masked_eval import (
    ROW_FIELDS, _check_expected, _dataset_fingerprints, _file_sha256, _resume,
    _summaries, _validate_mask, mask_specs, _reuse_base_prediction,
)
from mcq import EXITS, Question


class MaskedEvaluationTest(unittest.TestCase):
    def test_mask_families(self):
        modes = {name: mask_specs(name) for name in ("baseline", "core", "full")}
        self.assertEqual([len(modes[k]) for k in modes], [1, 12, 24])
        specs = mask_specs("full", dropout=True)
        self.assertEqual(len(specs), 30)
        self.assertEqual(len({m["id"] for m in specs}), len(specs))
        for mask in specs:
            _validate_mask(mask)
            if mask["id"].endswith("_x2"):
                self.assertEqual(mask["scale"], 2)
                self.assertEqual(mask["loops"].count("1"), 2)
        joint = [m for m in specs if "_layers_" in m["id"] and not m["id"].startswith("drop")]
        self.assertEqual(len(joint), 6)
        self.assertTrue(all(m["loops"].count("1") * m["layers"].count("1") == 16 for m in joint))
        with self.assertRaises(ValueError):
            _validate_mask(dict(specs[0], id="../../other_run"))

    def setUp(self):
        q0 = Question("Question 0", ("yes", "no", "unknown"), "A")
        q1 = Question("Question 1", ("red", "green", "blue", "pink"), "B")
        self.data = {"example": [(0, q0, [10, 20, 30]), (1, q1, [10, 20])]}
        self.fingerprints, self.refs = _dataset_fingerprints(self.data)
        self.rows = []
        for item, q, ids in self.data["example"]:
            r = dict(dataset="example", item=item, choices=len(q.options), tokens=len(ids), gold=q.gold)
            for exit in EXITS:
                r[exit] = "A"
                r[f"{exit}_choice_nll"] = float(item)
                r[f"{exit}_full_nll"] = 1.5 + item
            self.rows.append(r)
        self.spec = mask_specs("baseline")[0]

    def test_nll_and_references(self):
        m = _summaries(self.rows, self.refs)["example"]
        self.assertEqual(m["correct"], [1] * 4)
        self.assertEqual(m["choice_nll"], [0.5] * 4)
        self.assertEqual(m["full_nll"], [2.0] * 4)
        self.assertEqual(m["prompt_tokens"], 5)
        with self.assertRaises(ValueError):
            _summaries([self.rows[0], dict(self.rows[1], gold="C")], self.refs)
        with self.assertRaises(ValueError):
            _summaries([self.rows[0], dict(self.rows[1], l1_full_nll=0.1)], self.refs)
        _check_expected("1111", {"example": m}, {"1111": {"example": [1]*4}})
        with self.assertRaises(ValueError):
            _check_expected("1111", {"example": m}, {"1111": {"example": [0]*4}})

    def test_reuse_base_checks_exact_input_and_checksum(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            source=root/"source"
            destination=root/"destination"
            source.mkdir()
            destination.mkdir()
            spec=next(m for m in mask_specs("core") if m["id"]=="0000")
            predictions=source/"predictions.csv"
            with predictions.open("w",newline="") as f:
                writer=csv.DictWriter(f,ROW_FIELDS)
                writer.writeheader()
                writer.writerows(self.rows)
            result=dict(mask=spec,data=self.fingerprints,
                        datasets=_summaries(self.rows,self.refs),
                        predictions_sha256=_file_sha256(predictions),elapsed_seconds=20.0)
            (source/"metrics.json").write_text(json.dumps(result))
            copied=_reuse_base_prediction(source,destination,spec,self.fingerprints,self.refs,None)
            self.assertEqual(copied["datasets"],result["datasets"])
            self.assertEqual(copied["reused_from"],str(source))
            self.assertEqual(_resume(destination,spec,self.fingerprints,self.refs,None),copied)
            bad_fingerprints={"example":{"n":2,"sha256":"other"}}
            self.assertIsNone(_reuse_base_prediction(source,destination,spec,bad_fingerprints,self.refs,None))
            self.assertIsNone(_reuse_base_prediction(source,destination,self.spec,self.fingerprints,self.refs,None))

    def test_resume_requires_matching_data_and_csv_checksum(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            self.assertIsNone(_resume(d, self.spec, self.fingerprints, self.refs, None))
            predictions = d / "predictions.csv"
            with predictions.open("w", newline="") as f:
                writer = csv.DictWriter(f, ROW_FIELDS)
                writer.writeheader()
                writer.writerows(self.rows)
            result = dict(mask=self.spec, data=self.fingerprints,
                          datasets=_summaries(self.rows, self.refs),
                          predictions_sha256=_file_sha256(predictions))
            (d / "metrics.json").write_text(json.dumps(result))
            self.assertEqual(_resume(d, self.spec, self.fingerprints, self.refs, None), result)
            modified = {"example": [(i, q, ids + [99]) for i, q, ids in self.data["example"]]}
            fingerprints, refs = _dataset_fingerprints(modified)
            with self.assertRaises(ValueError):
                _resume(d, self.spec, fingerprints, refs, None)
            predictions.write_text(predictions.read_text() + "\n")
            with self.assertRaises(ValueError):
                _resume(d, self.spec, self.fingerprints, self.refs, None)
