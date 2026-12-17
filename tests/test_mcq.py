import math
import unittest

from mcq import normalize, prompt, select, summarize, label_ids


class MCQTest(unittest.TestCase):
    def test_medqa_matches_keys_even_if_unordered(self):
        opts = [{"key": c, "value": c.lower()} for c in "DEABC"]
        q = normalize("medqa", dict(question=" What? ", options=opts,
                                     answer_idx="B", answer="b"))
        self.assertEqual(q.gold, "B")
        self.assertEqual(prompt(q), "Question: What?\nA. a\nB. b\nC. c\nD. d\nE. e\nAnswer:")

    def test_aqua_strips_label_never_includes_rationale(self):
        row = dict(question="x?", options=[k + ") " + k.lower() for k in "ABCDE"],
                   correct="C", rationale="secret")
        q = normalize("aqua", row)
        self.assertNotIn("secret", prompt(q))
        self.assertIn("C. c\n", prompt(q))
        row["options"][3] = "A) duplicate"
        with self.assertRaises(ValueError):
            normalize("aqua", row)

    def test_arc_numeric_three_and_missing_gold(self):
        row = dict(question="x?", choices=dict(label=["1", "2", "3"],
                                               text=["a", "b", "c"]), answerKey="2")
        q = normalize("arc", row)
        self.assertEqual(q.gold, "B")
        self.assertEqual(select([3, 4, 1, 10, 100], len(q.options)), "B")
        row["answerKey"] = "4"
        with self.assertRaises(ValueError):
            normalize("arc", row)

    def test_bad_boundary(self):
        with self.assertRaises(ValueError):
            label_ids(lambda text: [1, 2] if text.endswith(":") else [1, 3, 4])

    def test_summary(self):
        rows = [dict(gold="A", choices=3, l1="A", l2="A", l3="B", l4="B"),
                dict(gold="B", choices=4, l1="A", l2="B", l3="B", l4="B")]
        stats = summarize(rows)
        self.assertEqual(stats["correct"], [1, 2, 1, 1])
        self.assertEqual(stats["fixed"], [1, 0, 0])
        self.assertEqual(stats["lost"], [0, 1, 0])
        self.assertAlmostEqual(stats["chance"], (1/3 + 1/4)/2)

    def test_chance_is_stable_under_length_sorting(self):
        counts = [3] * 4 + [4] * 1165 + [5] * 3
        rows = [dict(gold="A", choices=n, l1="B", l2="A", l3="A", l4="A")
                for n in counts]
        expected = math.fsum(1/n for n in counts) / len(rows)
        self.assertEqual(summarize(rows)["chance"], expected)
        self.assertEqual(summarize(rows[::-1])["chance"], expected)
