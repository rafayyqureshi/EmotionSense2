import unittest
from classify import load, predict


class InferenceTests(unittest.TestCase):
    def test_model(self):
        model = load()
        for text in ["I feel happy", "I am afraid", "I feel sad"]:
            result = predict(text, model)
            self.assertEqual(result, predict(text.upper(), model))
            self.assertAlmostEqual(sum(result.values()), 1)
        self.assertNotEqual(predict("happy", model), predict("afraid", model))
        self.assertIsNone(predict("12345 !!!", model))
        self.assertIsNone(predict("zzzqqqzzz", model))
