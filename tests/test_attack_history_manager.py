
import json
import tempfile
import unittest
from pathlib import Path

from model.attack_history_manager import AttackHistoryManager
from objects.attack_record import AttackRecord


ACTIONS = tuple(f"UT{i:02d}" for i in range(1, 9))


def make_record(
    iteration,
    action,
    status,
    cost,
    cumulative_cost,
    email_id="E000240",
):
    return AttackRecord(
        episode_id="EP001",
        email_id=email_id,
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
        transformation_cost=cost,
        cumulative_cost=cumulative_cost,
    )


class TestAttackHistoryManager(unittest.TestCase):

    def setUp(self):
        self.history = AttackHistoryManager(
            episode_id="EP001",
            email_id="E000240",
            target_id="modernbert_phish_detector",
            action_ids=ACTIONS,
        )

    def test_empty_history(self):
        self.assertEqual(self.history.attempt_count, 0)
        self.assertEqual(self.history.cumulative_cost, 0)
        self.assertEqual(self.history.total_queries, 0)
        self.assertIsNone(self.history.get_last_record())
        self.assertEqual(self.history.get_summary().attempt_count, 0)

    def test_multiple_attempts(self):
        records = [
            make_record(1, "UT01", "ACCEPTED", 0.1, 0.1),
            make_record(2, "UT02", "REJECTED", 0.2, 0.3),
            make_record(3, "UT01", "NOT_APPLICABLE", 0.0, 0.3),
        ]

        for record in records:
            self.history.add_record(record)

        self.assertEqual(self.history.attempt_count, 3)
        self.assertAlmostEqual(self.history.cumulative_cost, 0.3)

        summary = self.history.get_summary()
        self.assertEqual(dict(summary.action_counts)["UT01"], 2)
        self.assertEqual(dict(summary.action_counts)["UT02"], 1)
        self.assertAlmostEqual(summary.valid_rate, 1 / 3)

        self.assertEqual(self.history.get_last_record(), records[-1])

    def test_invalid_iteration(self):
        record = make_record(
            2, "UT01", "ACCEPTED", 0.1, 0.1
        )

        with self.assertRaises(ValueError):
            self.history.add_record(record)

        self.assertEqual(self.history.attempt_count, 0)

    def test_invalid_cumulative_cost(self):
        record = make_record(
            1, "UT01", "ACCEPTED", 0.1, 0.5
        )

        with self.assertRaises(ValueError):
            self.history.add_record(record)

    def test_wrong_email(self):
        record = make_record(
            1, "UT01", "ACCEPTED",
            0.1, 0.1, email_id="OTHER"
        )

        with self.assertRaises(ValueError):
            self.history.add_record(record)

    def test_unknown_action(self):
        record = make_record(
            1, "UNKNOWN", "ACCEPTED", 0.1, 0.1
        )

        with self.assertRaises(ValueError):
            self.history.add_record(record)

    def test_json_export(self):
        record = make_record(
            1, "UT01", "ACCEPTED", 0.1, 0.1
        )
        self.history.add_record(record)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.json"

            self.history.save(path)

            data = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(data["attempt_count"], 1)
        self.assertEqual(data["records"][0]["action"], "UT01")
        self.assertEqual(data["summary"]["valid_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
