import json
import unittest

from mudakgpt.posttraining.reward import make_reward


class RewardTests(unittest.TestCase):
    def test_explicit_criteria_and_signed_scores(self):
        spec = json.loads('{"exact_match":"Да","required_phrases":["Да"],'
                          '"forbidden_phrases":["?"],"min_chars":2,"max_chars":2}')
        reward = make_reward(spec)
        self.assertEqual(reward("Да"), 1.0)
        self.assertAlmostEqual(reward("Да?"), -0.2)
        self.assertAlmostEqual(reward("???"), -0.6)
        spec["required_phrases"].clear()
        self.assertEqual(reward("Да"), 1.0)

    def test_exact_match_is_literal_and_empty_reference_is_valid(self):
        reward = make_reward({"exact_match": ""})
        self.assertEqual(reward(""), 1.0)
        self.assertEqual(reward(" "), -1.0)

    def test_invalid_specs(self):
        for spec in ({}, {"unknown": True}, {"exact_match": 1}, {"max_chars": None},
                     {"min_chars": True}, {"min_chars": 3, "max_chars": 2},
                     {"required_phrases": "x"}, {"forbidden_phrases": [""]}):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                make_reward(spec)
