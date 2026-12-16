import json
import unittest
import numpy as np
from objects import (EmailSample, TargetProfile, TargetPrediction,
                     ContextVector, EmailAttackState, AttackRecord)


class NewObjectTests(unittest.TestCase):
    def setUp(self):
        self.profile = TargetProfile.from_dict({
            "target_id": "bert_01", "access_mode": "black_box", "language": "en",
            "family": "BERT", "output": {"type": "classification", "confidence_available": True,
                "labels": {"LABEL_0": "LEGITIMATE", "LABEL_1": "PHISHING"}},
        })
        self.before = TargetPrediction.from_raw(self.profile, "LABEL_1", .92, .08)
        self.after = TargetPrediction.from_raw(self.profile, "LABEL_0", .30, .70)

    def test_prediction_normalization(self):
        self.assertEqual(self.before.label, "PHISHING")
        self.assertEqual(self.after.label, "LEGITIMATE")
        self.assertEqual(self.after.phishing_score, .30)
        self.assertEqual(self.after.to_dict()["scores"]["LEGITIMATE"], .70)

    def test_prediction_missing_or_invalid_scores(self):
        with self.assertRaises(ValueError):
            TargetPrediction.from_raw(self.profile, "LABEL_0")
        with self.assertRaises(ValueError):
            TargetPrediction("bert_01", "PHISHING", "LABEL_1", .4, None)
        with self.assertRaises(ValueError):
            TargetPrediction("bert_01", "PHISHING", "LABEL_1", .6, .6)
        with self.assertRaises(ValueError):
            TargetPrediction("bert_01", "PHISHING", "LABEL_1", float('nan'), .5)

    def test_scoreless_black_box_supported(self):
        config = self.profile.to_dict()
        config["output"]["confidence_available"] = False
        profile = TargetProfile.from_dict(config)
        prediction = TargetPrediction.from_raw(profile, "LABEL_0")
        self.assertIsNone(prediction.to_dict()["scores"])

    def test_context_schema_and_serialization(self):
        raw = {"links": 2, "metadata": {"lang": "en"}}
        array = np.array([.25, 1, 0])
        vector = ContextVector(array, ("length", "present_length", "bert"), raw)
        array[0] = 900
        raw["metadata"]["lang"] = "fr"
        self.assertEqual(vector.dimension, 3)
        self.assertEqual(vector.values[0], .25)
        self.assertEqual(vector.raw_features["metadata"]["lang"], "en")
        with self.assertRaises(ValueError):
            vector.values[0] = .5
        json.dumps(vector.to_dict())

    def test_context_rejects_malformed(self):
        for vector, names in [([1, 2], ("a",)), ([1, 2], ("a", "a")),
                              ([[1, 2]], ("a", "b")), ([float('nan')], ("a",))]:
            with self.subTest(vector=vector):
                with self.assertRaises(ValueError):
                    ContextVector(np.asarray(vector), names)

    def test_email_state_does_not_modify_original(self):
        email = EmailSample("E01", "Initial subject", "Original synthetic email")
        baseline = EmailAttackState.from_sample(email)
        changed = baseline.advance("syntax", "Revised subject", "Modified synthetic email", .2)
        self.assertEqual(email.body, "Original synthetic email")
        self.assertEqual(baseline.current_body, email.body)
        self.assertEqual(changed.current_body, "Modified synthetic email")
        self.assertEqual(changed.iteration, 1)
        self.assertEqual(changed.applied_actions, ("syntax",))
        self.assertAlmostEqual(changed.cumulative_transformation_cost, .2)

    def test_email_state_rejects_negative_cost(self):
        original = EmailAttackState.from_sample(EmailSample("E01", "", "Example"))
        with self.assertRaises(ValueError):
            original.advance("syntax", "", "Example modified", -1)

    def record(self, **kw):
        data = dict(
            episode_id="episode1", email_id="E01", target_id="bert_01",
            iteration=1, action="syntax", text_before="Original example",
            text_after="Changed example", prediction_before=self.before,
            prediction_after=self.after, reward=.7, semantic_similarity=.96,
            plausibility_score=.9, transformation_cost=.2, query_cost=1,
            cumulative_cost=.2, valid_transformation=True, success=True,
            stop_reason="SUCCESS",
        )
        data.update(kw)
        return AttackRecord(**data)

    def test_attack_record_success_and_json(self):
        r = self.record()
        self.assertTrue(r.success)
        self.assertEqual(r.to_dict()["prediction_before"]["label"], "PHISHING")
        json.dumps(r.to_dict())

    def test_record_rejects_inconsistent_success(self):
        with self.assertRaises(ValueError):
            self.record(success=False)
        with self.assertRaises(ValueError):
            self.record(valid_transformation=False)

    def test_record_rejects_target_mismatch(self):
        other = TargetPrediction("other", "LEGITIMATE", "LABEL_0", .3, .7)
        with self.assertRaises(ValueError):
            self.record(prediction_after=other)

    def test_record_rejects_invalid_quality_and_cost(self):
        for kw in ({"semantic_similarity": 1.5}, {"query_cost": -1},
                   {"reward": float('inf')}, {"cumulative_cost": .01}):
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError):
                    self.record(**kw)

    def test_no_success_when_before_not_phishing(self):
        r = self.record(prediction_before=self.after, success=False, stop_reason=None)
        self.assertFalse(r.success)


if __name__ == "__main__":
    unittest.main()
