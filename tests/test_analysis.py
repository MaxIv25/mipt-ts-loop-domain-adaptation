import unittest

from analyze import paired, wilson


class StatisticsTest(unittest.TestCase):
    def test_exact_discordant_pairs(self):
        fixed = dict(l3="A", l4="B", gold="B")
        tie = dict(l3="B", l4="B", gold="B")
        self.assertEqual(paired([fixed] * 5 + [tie])["exact_p"], 1/16)
        self.assertEqual(paired([tie])["exact_p"], 1)

    def test_wilson(self):
        a, b = wilson(50, 100)
        self.assertAlmostEqual(a, 0.40383, places=4)
        self.assertAlmostEqual(b, 1-a)
