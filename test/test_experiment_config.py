
import unittest
from dataclasses import FrozenInstanceError

from objects.experiment_config import ExperimentConfig


class ExperimentConfigTests(unittest.TestCase):

    def setUp(self):
        self.config = ExperimentConfig.from_json(
            "data/configs/experiment.json"
        )

    def test_load_config(self):
        self.assertEqual(self.config.experiment_name,
                         "bert_like_phishing_robustness")
        self.assertEqual(self.config.split_seed, 12)
        self.assertEqual(self.config.train_ratio, 0.8)
        self.assertEqual(self.config.max_iterations_per_email, 5)
        self.assertEqual(self.config.max_queries_per_email, 10)
        self.assertEqual(self.config.min_semantic_similarity, 0.85)
        self.assertEqual(self.config.linucb_alpha, 1.0)

    def test_immutable_config(self):
        with self.assertRaises(FrozenInstanceError):
            self.config.split_seed = 42

    def test_invalid_budget(self):
        data = {
            field: getattr(self.config, field)
            for field in self.config.__dataclass_fields__
        }

        data["max_queries_per_email"] = -1

        with self.assertRaises(ValueError):
            ExperimentConfig(**data)

    def test_invalid_similarity(self):
        data = {
            field: getattr(self.config, field)
            for field in self.config.__dataclass_fields__
        }

        data["min_semantic_similarity"] = 1.5

        with self.assertRaises(ValueError):
            ExperimentConfig(**data)


if __name__ == "__main__":
    unittest.main()
