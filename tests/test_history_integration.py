
import unittest

from model.attack_history_manager import AttackHistoryManager
from model.context_builder import ContextBuilder
from model.email_feature_extractor import EmailFeatureExtractor

from objects.attack_record import AttackRecord
from objects.email_sample import EmailSample
from objects.email_attack_state import EmailAttackState
from objects.target_prediction import TargetPrediction


ACTIONS = tuple(f"UT{i:02d}" for i in range(1, 9))


class TestHistoryIntegration(unittest.TestCase):

    def setUp(self):
        email = EmailSample(
            email_id="E001",
            subject="Test subject",
            body="This is a test message."
        )

        self.state = EmailAttackState.from_sample(email)

        self.prediction = TargetPrediction(
            target_id="modernbert_phish_detector",
            label="PHISHING",
            raw_label="LABEL_1",
            phishing_score=0.9,
            legitimate_score=0.1,
        )

        extractor = EmailFeatureExtractor()
        extractor.fit([email])

        self.builder = ContextBuilder(
            extractor,
            action_ids=ACTIONS,
            max_iterations=5,
            max_queries=10,
        )

        self.history = AttackHistoryManager(
            episode_id="EP001",
            email_id="E001",
            target_id="modernbert_phish_detector",
            action_ids=ACTIONS,
        )

    def build_context(self):
        return self.builder.build(
            state=self.state,
            prediction=self.prediction,
            query_count=1,
            history_summary=(
                self.history.get_summary().to_context_dict()
            ),
        )

    def test_empty_history(self):
        context = self.build_context()

        self.assertEqual(context.dimension, 25)
        self.assertEqual(context.values[16], 0.0)
        self.assertEqual(sum(context.values[17:25]), 0.0)

    def test_missing_quality_scores(self):
        record = AttackRecord(
            episode_id="EP001",
            email_id="E001",
            target_id="modernbert_phish_detector",
            iteration=1,
            action="UT03",
            status="NOT_APPLICABLE",
            text_before="This is a test message.",
            transformation_cost=0.0,
            cumulative_cost=0.0,
        )

        self.history.add_record(record)

        context = self.build_context()

        self.assertEqual(context.dimension, 25)
        self.assertEqual(context.values[16], 0.0)
        self.assertEqual(context.values[19], 1.0)
        self.assertIsNone(
            context.raw_features["history"]["mean_similarity"]
        )

    def test_quality_scores_available(self):
        record = AttackRecord(
            episode_id="EP001",
            email_id="E001",
            target_id="modernbert_phish_detector",
            iteration=1,
            action="UT01",
            status="ACCEPTED",
            text_before="This is a test message.",
            text_after="This is a modified test message.",
            semantic_similarity=0.95,
            plausibility_score=0.90,
            transformation_cost=0.1,
            cumulative_cost=0.1,
        )

        self.history.add_record(record)

        context = self.build_context()

        self.assertEqual(context.dimension, 25)
        self.assertAlmostEqual(context.values[12], 0.95)
        self.assertAlmostEqual(context.values[13], 0.90)
        self.assertEqual(context.values[16], 1.0)
        self.assertEqual(context.values[17], 1.0)


if __name__ == "__main__":
    unittest.main()
