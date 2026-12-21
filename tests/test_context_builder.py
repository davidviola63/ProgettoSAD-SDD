"""Test unitari dello Step 04: non caricano ModernBERT o TextFlint."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from model.context_builder import ContextBuilder
from model.email_feature_extractor import EmailFeatureExtractor
from objects.email_sample import EmailSample
from objects.email_attack_state import EmailAttackState
from objects.target_prediction import TargetPrediction


class TestContextBuilder(unittest.TestCase):
    def setUp(self):
        self.emails = [
            EmailSample("E1", "Account notice", "A message with https://example.org 42"),
            EmailSample("E2", "News", "Some completely different text."),
            EmailSample("E3", "Longer subject example", "An email with multiple ordinary words!"),
        ]
        self.actions = tuple(f"ut_{i}" for i in range(8))
        self.extractor = EmailFeatureExtractor()
        self.extractor.fit(self.emails)
        self.builder = ContextBuilder(self.extractor, self.actions)
        self.initial_state = EmailAttackState.from_sample(self.emails[0])
        self.prediction = TargetPrediction(
            target_id="modernbert_phish_detector", label="PHISHING",
            raw_label="LABEL_1", phishing_score=0.9, legitimate_score=0.1,
        )

    def test_initial_context(self):
        ctx = self.builder.build(self.initial_state, self.prediction)
        self.assertEqual(ctx.dimension, 25)
        self.assertEqual(len(ctx.feature_names), 25)
        self.assertEqual(ctx.action_ids, self.actions)
        np.testing.assert_array_equal(ctx.values[12:], np.zeros(13))
        self.assertEqual(ctx.values[6:9].tolist(), [0.9, 1.0, 1.0])

    def test_multiple_attempts_including_repeated_actions(self):
        state = self.initial_state.advance(
            "ut_0", "Altered", "Changed body with no URLs", 0.2
        )
        history = {
            "attempt_count": 3,
            "action_counts": {**{a: 0 for a in self.actions}, "ut_0": 2, "ut_4": 1},
            "mean_similarity": 0.94,
            "mean_plausibility": 0.89,
            "mean_cost": 0.2,
            "valid_rate": 2 / 3,
        }
        ctx = self.builder.build(state, self.prediction, query_count=4,
                                 history_summary=history)
        self.assertEqual(ctx.values[9], 0.2)
        self.assertEqual(ctx.values[10], 0.4)
        self.assertAlmostEqual(ctx.values[11], np.log1p(0.2))
        self.assertAlmostEqual(ctx.values[12], 0.94)
        self.assertAlmostEqual(ctx.values[13], 0.89)
        self.assertEqual(ctx.values[16], 1.0)
        self.assertEqual(ctx.values[17], 2.0)
        self.assertEqual(ctx.values[21], 1.0)
        self.assertEqual(ctx.values[6], 0.9)
        self.assertNotEqual(ctx.values[0], self.builder.build(self.initial_state, self.prediction).values[0])

    def test_same_schema_for_different_targets(self):
        p2 = TargetPrediction(
            target_id="older_bert", label="LEGITIMATE", raw_label="LABEL_0",
            phishing_score=0.2, legitimate_score=0.8,
        )
        c1 = self.builder.build(self.initial_state, self.prediction)
        c2 = self.builder.build(self.initial_state, p2)
        self.assertEqual(c1.schema_hash, c2.schema_hash)
        self.assertNotEqual(c1.values[6], c2.values[6])

    def test_prediction_with_unavailable_scores(self):
        prediction = TargetPrediction(
            target_id="labels_only", label="PHISHING", raw_label="phishing"
        )
        c = self.builder.build(self.initial_state, prediction)
        self.assertEqual(c.values[6:9].tolist(), [0.0, 1.0, 0.0])

    def test_invalid_history(self):
        history = {
            "attempt_count": 2,
            "action_counts": {a: 0 for a in self.actions},
            "mean_similarity": 0.9, "mean_plausibility": 0.9,
            "mean_cost": 0.2, "valid_rate": 1.0,
        }
        with self.assertRaises(ValueError):
            self.builder.build(self.initial_state, self.prediction,
                               history_summary=history)

    def test_budget_validation(self):
        with self.assertRaises(ValueError):
            self.builder.build(self.initial_state, self.prediction, query_count=11)

    def test_serialization_and_immutability(self):
        ctx = self.builder.build(self.initial_state, self.prediction)
        payload = ctx.to_dict()
        self.assertEqual(payload["schema_version"], "context_v2")
        self.assertEqual(len(payload["values"]), 25)
        with self.assertRaises(ValueError):
            ctx.values[0] = 100.0
        with self.assertRaises(TypeError):
            ctx.raw_features["history"]["attempt_count"] = 9


if __name__ == "__main__":
    unittest.main()
