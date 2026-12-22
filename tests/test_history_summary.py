
import unittest

from objects.attack_record import AttackRecord
from objects.history_summary import HistorySummary


ACTIONS = tuple(f"UT{i:02d}" for i in range(1, 9))


def make_record(
    iteration,
    action,
    status,
    similarity=None,
    plausibility=None,
    cost=0.0,
):
    return AttackRecord(
        episode_id="EP001",
        email_id="E000240",
        target_id="modernbert_phish_detector",
        iteration=iteration,
        action=action,
        status=status,
        text_before="Original message",
        text_after=(
            "Modified message"
            if status in ("ACCEPTED", "REJECTED")
            else None
        ),
        semantic_similarity=similarity,
        plausibility_score=plausibility,
        transformation_cost=cost,
        cumulative_cost=cost,
    )


class TestHistorySummary(unittest.TestCase):

    def test_empty_history(self):
        summary = HistorySummary.from_records([], ACTIONS)

        self.assertEqual(summary.attempt_count, 0)
        self.assertIsNone(summary.mean_similarity)
        self.assertEqual(sum(dict(summary.action_counts).values()), 0)

        self.assertIsNone(
            summary.to_context_dict()["mean_cost"]
        )

    def test_multiple_attempts(self):
        records = [
            make_record(1, "UT01", "ACCEPTED", 0.96, 0.94, 0.1),
            make_record(2, "UT02", "REJECTED", 0.80, 0.70, 0.2),
            make_record(3, "UT01", "ACCEPTED", 0.92, 0.90, 0.1),
        ]

        summary = HistorySummary.from_records(records, ACTIONS)

        self.assertEqual(summary.attempt_count, 3)
        self.assertEqual(dict(summary.action_counts)["UT01"], 2)
        self.assertEqual(dict(summary.action_counts)["UT02"], 1)

        self.assertAlmostEqual(summary.mean_similarity, 0.89333333)
        self.assertAlmostEqual(summary.mean_plausibility, 0.84666667)
        self.assertAlmostEqual(summary.mean_cost, 0.13333333)
        self.assertAlmostEqual(summary.valid_rate, 2 / 3)

        context_data = summary.to_context_dict()
        self.assertEqual(context_data["attempt_count"], 3)

    def test_missing_quality_scores(self):
        records = [
            make_record(1, "UT03", "NOT_APPLICABLE"),
            make_record(2, "UT01", "ACCEPTED", 0.95, 0.90),
        ]

        summary = HistorySummary.from_records(records, ACTIONS)

        self.assertAlmostEqual(summary.mean_similarity, 0.95)
        self.assertAlmostEqual(summary.mean_plausibility, 0.90)
        self.assertAlmostEqual(summary.valid_rate, 0.5)

    def test_all_quality_scores_missing(self):
        record = make_record(
            1, "UT03", "NOT_APPLICABLE"
        )

        summary = HistorySummary.from_records(
            [record], ACTIONS
        )

        self.assertIsNone(summary.mean_similarity)
        self.assertIsNone(summary.mean_plausibility)
        self.assertEqual(summary.mean_cost, 0.0)

        context_data = summary.to_context_dict()

        self.assertIsNone(context_data["mean_similarity"])
        self.assertIsNone(context_data["mean_plausibility"])

    def test_unknown_action(self):
        record = make_record(
            1, "UNKNOWN", "NOT_APPLICABLE"
        )

        with self.assertRaises(ValueError):
            HistorySummary.from_records([record], ACTIONS)


if __name__ == "__main__":
    unittest.main()
