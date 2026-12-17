import csv
import hashlib
import math
import tempfile
import unittest
from pathlib import Path

from collect_all_results import PROBABILITY_CACHE, mean_answer_probabilities


class ProbabilitySummaryTest(unittest.TestCase):
    def test_arithmetic_mean_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"predictions.csv"
            fields=["dataset"]+[f"l{i}_{kind}_nll" for i in range(1,5) for kind in ("choice","full")]
            with path.open("w",newline="") as file:
                writer=csv.DictWriter(file,fieldnames=fields)
                writer.writeheader()
                for prob in (.1,.9):
                    writer.writerow(dict(dataset="demo",**{key:-math.log(prob if "choice" in key else prob/2)
                                                                      for key in fields[1:]}))
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            data=mean_answer_probabilities(path,digest,{"demo":2})
            self.assertEqual(data["demo"]["n"],2)
            for choice,full in zip(data["demo"]["choice"],data["demo"]["full"]):
                self.assertAlmostEqual(choice,.5)
                self.assertAlmostEqual(full,.25)
            with self.assertRaises(ValueError):
                mean_answer_probabilities(path,"0"*64,{"demo":2})
            PROBABILITY_CACHE.pop(digest,None)
