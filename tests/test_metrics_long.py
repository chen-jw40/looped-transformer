import unittest
import random
import sys

from rouge import rouge_score

from ouro_pipeline.metrics import evaluate_task
from ouro_pipeline.rouge_compat import iterative_recon_lcs


class LongMetricTests(unittest.TestCase):
    def test_long_scienceqa_reasoning_keeps_default_recursion_limit(self):
        limit = sys.getrecursionlimit()
        reasoning = "anchor " + " ".join(f"word{index}" for index in range(limit + 20))
        result = evaluate_task("ScienceQA", ["A " + reasoning], ["A anchor"])
        self.assertEqual(result["accuracy"], 1.0)
        self.assertGreater(result["rouge-L"], 0.0)
        self.assertEqual(sys.getrecursionlimit(), limit)

    def test_iterative_lcs_preserves_original_ties_and_repeated_words(self):
        def recursive_original(x, y):
            table = rouge_score._lcs(x, y)

            def reconstruct(i, j):
                if i == 0 or j == 0:
                    return []
                if x[i - 1] == y[j - 1]:
                    return reconstruct(i - 1, j - 1) + [x[i - 1]]
                if table[i - 1, j] > table[i, j - 1]:
                    return reconstruct(i - 1, j)
                return reconstruct(i, j - 1)

            return reconstruct(len(x), len(y))

        generator = random.Random(44)
        pairs = [([], []), (["a", "b"], ["b", "a"]),
                 (["a", "a", "b"], ["a", "b", "a"])]
        pairs += [(generator.choices("abc", k=generator.randrange(12)),
                   generator.choices("abc", k=generator.randrange(12))) for _ in range(100)]
        for x, y in pairs:
            expected = recursive_original(x, y)
            for exclusive in (False, True):
                actual = iterative_recon_lcs(x, y, exclusive)._ngrams
                self.assertEqual(actual, set(expected) if exclusive else expected)

    def test_long_rouge_does_not_hit_python_recursion_limit(self):
        words = [f"word{index}" for index in range(1200)]
        text = " ".join(words)
        result = evaluate_task("MeetingBank", [text], [text])
        self.assertGreater(result["rouge-L"], 0.99)

    def test_sentence_less_rouge_input_is_zero_not_an_exception(self):
        result = evaluate_task("MeetingBank", ["..."], ["..."])
        self.assertEqual(result["rouge-L"], 0.0)

    def test_whitespace_prediction_is_a_format_failure(self):
        result = evaluate_task("MeetingBank", ["   "], ["reference"])
        self.assertEqual(result["format_failures"], 1)
        self.assertEqual(result["rouge-L"], 0.0)


if __name__ == "__main__":
    unittest.main()
