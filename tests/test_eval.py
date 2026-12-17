import unittest

from evaluate import batches, verify_rows


class EvaluationTest(unittest.TestCase):
    def test_batch_limits_and_coverage(self):
        items = [(i, None, [0] * n) for i, n in enumerate([2, 1, 8, 2, 7, 3])]
        chunks = list(batches(items, 3, 10))
        self.assertEqual(sorted(i for b in chunks for i, _, _ in b), list(range(6)))
        for b in chunks:
            self.assertLessEqual(len(b), 3)
            self.assertLessEqual(max(len(x[2]) for x in b) * len(b), 10)
        with self.assertRaises(ValueError):
            list(batches(items, 3, 7))

    def test_reject_missing_duplicate_or_illegal_predictions(self):
        a = dict(item=0, choices=3, gold="A", l1="A", l2="A", l3="A", l4="B")
        verify_rows([a, dict(a, item=1)], 2)
        for bad in [[a], [a, a], [a, dict(a, item=1, l4="D")]]:
            with self.assertRaises(ValueError):
                verify_rows(bad, 2)
