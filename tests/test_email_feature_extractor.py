
import math
import tempfile
import unittest
from pathlib import Path

from objects.email_sample import EmailSample
from objects.email_attack_state import EmailAttackState
from model.email_feature_extractor import EmailFeatureExtractor


class TestEmailFeatureExtractor(unittest.TestCase):

    def setUp(self):
        # Piccolo training sintetico: non modifica il fit reale.
        self.emails = [
            EmailSample(
                email_id="E1",
                subject="Account alert",
                body="Visit https://example.com now 123"
            ),
            EmailSample(
                email_id="E2",
                subject="Password expiration warning",
                body="Please update your account immediately"
            ),
            EmailSample(
                email_id="E3",
                subject="Security",
                body=(
                    "Open https://example.org and "
                    "https://example.net today!"
                )
            ),
        ]

        self.extractor = EmailFeatureExtractor()
        self.extractor.fit(self.emails)

    def test_feature_structure(self):
        """Le feature devono essere sei e in ordine fisso."""
        features = self.extractor.extract(self.emails[0])

        self.assertEqual(
            tuple(features.keys()),
            EmailFeatureExtractor.FEATURE_NAMES
        )

        self.assertEqual(len(features), 6)

        for value in features.values():
            self.assertIsInstance(value, (int, float))
            self.assertTrue(math.isfinite(value))

    def test_standardization(self):
        """Le feature standardizzate hanno media circa zero."""
        names = self.extractor.STANDARDIZED_FEATURES

        for name in names:
            values = [
                self.extractor.extract(email)[name]
                for email in self.emails
            ]

            average = sum(values) / len(values)

            self.assertAlmostEqual(
                average, 0.0, places=10
            )

    def test_raw_ratios(self):
        """I due rapporti devono restare tra zero e uno."""
        features = self.extractor.extract(self.emails[0])

        for name in ("digit_ratio", "special_char_ratio"):
            self.assertGreaterEqual(features[name], 0.0)
            self.assertLessEqual(features[name], 1.0)

    def test_save_and_load(self):
        """Salvare e caricare i parametri non cambia le feature."""
        original = self.extractor.extract(self.emails[0])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.json"

            self.extractor.save(path)

            restored = EmailFeatureExtractor()
            restored.load(path)

            loaded = restored.extract(self.emails[0])

        for name in self.extractor.FEATURE_NAMES:
            self.assertAlmostEqual(
                original[name],
                loaded[name],
                places=10
            )

    def test_attack_state_updates_features(self):
        """Il testo modificato deve produrre nuove feature."""
        email = self.emails[0]

        state = EmailAttackState.from_sample(email)

        modified = state.advance(
            action="test_action",
            new_subject="Updated account",
            new_body="Completely different message without links",
            transformation_cost=0.2
        )

        original_features = self.extractor.extract(state)
        modified_features = self.extractor.extract(modified)

        self.assertNotEqual(
            original_features["body_length"],
            modified_features["body_length"]
        )

        self.assertNotEqual(
            original_features["url_count"],
            modified_features["url_count"]
        )

        # L'EmailSample originale non deve essere modificato.
        self.assertEqual(
            email.body,
            "Visit https://example.com now 123"
        )

    def test_extract_before_fit(self):
        """L'estrazione richiede parametri già calcolati."""
        extractor = EmailFeatureExtractor()

        with self.assertRaises(RuntimeError):
            extractor.extract(self.emails[0])

    def test_invalid_input(self):
        """Un dizionario non è un input valido per extract."""
        with self.assertRaises(TypeError):
            self.extractor.extract({
                "subject": "Test",
                "body": "Example"
            })


if __name__ == "__main__":
    unittest.main()
