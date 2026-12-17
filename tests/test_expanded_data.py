import unittest
from decimal import Decimal

from expanded_data import external_question, number, numeric_mcq, question_with_options
from mcq import LETTERS, prompt


class ExpandedDataTests(unittest.TestCase):
    def test_gsm8k_numeric_correct_and_distinct(self):
        for answer in ("0", "1", "-3", "1,200", "2.75"):
            record = {"question": "How many?", "answer": f"Compute <<8*4=32>>. #### {answer}"}
            q = numeric_mcq(record, 2026)
            self.assertEqual(q, numeric_mcq(record, 2026))
            numbers = [Decimal(value) for value in q.options]
            self.assertEqual(len(numbers), 5)
            self.assertEqual(len(set(numbers)), 5)
            self.assertEqual(numbers[LETTERS.index(q.gold)], number(answer))
            self.assertNotIn("Compute", prompt(q))

    def test_medmcqa_rejects_multiple_choice_answers(self):
        row = {
            "question": "Q", "opa": "a", "opb": "b", "opc": "c", "opd": "d",
            "cop": 2, "choice_type": "multi",
        }
        with self.assertRaises(ValueError):
            external_question("medmcqa", row, 0)
        row["choice_type"] = "single"
        self.assertEqual(external_question("medmcqa", row, 0).gold, "C")

    def test_sciq_shuffles_answer_and_drops_support(self):
        row = {"question": "Q", "correct_answer": "gold", "distractor1": "d1",
               "distractor2": "d2", "distractor3": "d3", "support": "evidence"}
        questions = [external_question("sciq", row, seed) for seed in range(10)]
        self.assertGreater(len({q.gold for q in questions}), 1)
        for q in questions:
            self.assertEqual(q.options[LETTERS.index(q.gold)], "gold")
            self.assertNotIn("evidence", prompt(q))

    def test_question_rejects_missing_answer(self):
        with self.assertRaises(ValueError):
            question_with_options("Q", ["a", "b", "c"], 3)


if __name__ == "__main__":
    unittest.main()
