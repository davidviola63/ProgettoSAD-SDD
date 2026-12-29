"""Test unitari dello Step 06, con feedback sintetici non legati al detector."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from model.linucb_policy import LinUCBPolicy
from objects.context_vector import ContextVector


ACTIONS = ("SEQ01", "SEQ02", "SEQ03")


def make_context(*, actions=ACTIONS, names=None, values=None):
    if names is None:
        names = ("f1", "f2", "bias")
    if values is None:
        values = (0.25, 0.5, 1.0)
    return ContextVector(
        values=np.asarray(values, dtype=float),
        feature_names=names,
        schema_version="context_v3",
        action_ids=actions,
    )


class TestLinUCBPolicy(unittest.TestCase):
    def test_initial_scores_identical(self):
        model = LinUCBPolicy(ACTIONS, dimension=3)
        scores = model.score_actions(make_context())
        self.assertAlmostEqual(scores["SEQ01"], scores["SEQ03"])
        self.assertEqual(model.select_action(make_context()), "SEQ01")

    def test_update_only_selected_arm(self):
        model = LinUCBPolicy(ACTIONS, dimension=3, alpha=0)
        x = make_context()
        model.update(x, "SEQ02", 0.9)
        self.assertGreater(model.score_actions(x)["SEQ02"], 0)
        self.assertEqual(model.score_actions(x)["SEQ01"], 0)
        self.assertEqual(model.update_counts, {"SEQ01": 0, "SEQ02": 1, "SEQ03": 0})

    def test_exploration_changes_choice(self):
        model = LinUCBPolicy(ACTIONS, dimension=3, alpha=1)
        x = make_context()
        self.assertEqual(model.select_action(x), "SEQ01")
        model.update(x, "SEQ01", 0)
        self.assertEqual(model.select_action(x), "SEQ02")

    def test_freeze_disables_updates_and_exploration(self):
        model = LinUCBPolicy(ACTIONS, dimension=3)
        x = make_context()
        model.update(x, "SEQ03", 1)
        model.freeze()
        self.assertEqual(model.select_action(x), "SEQ03")
        with self.assertRaises(RuntimeError):
            model.update(x, "SEQ03", 1)

    def test_save_load_roundtrip(self):
        model = LinUCBPolicy(ACTIONS, dimension=3)
        x = make_context()
        model.update(x, "SEQ02", 0.75)
        model.freeze()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "linucb.json"
            model.save(path)
            loaded = LinUCBPolicy.load(path, context=x)
            self.assertEqual(loaded.update_counts, model.update_counts)
            self.assertEqual(loaded.schema_hash, x.schema_hash)
            self.assertTrue(loaded.frozen)
            self.assertEqual(loaded.score_actions(x), model.score_actions(x))

    def test_reject_incompatible_context(self):
        model = LinUCBPolicy(ACTIONS, dimension=3)
        model.select_action(make_context())
        with self.assertRaises(ValueError):
            model.select_action(make_context(names=("other", "f2", "bias")))
        with self.assertRaises(ValueError):
            model.select_action(make_context(actions=("SEQ01", "SEQ02")))
        with self.assertRaises(ValueError):
            model.select_action(make_context(values=(1.0, 1.0), names=("f1", "f2")))

    def test_reject_invalid_rewards(self):
        model = LinUCBPolicy(ACTIONS, dimension=3)
        for invalid in [float("nan"), float("inf"), True]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                model.update(make_context(), "SEQ01", invalid)


if __name__ == "__main__":
    unittest.main()
