
import unittest

from objects.email_sample import EmailSample
from objects.target_profile import TargetProfile


DATA = {
    "target_id": "detector_bert_01",
    "family": "bert",
    "access_mode": "black_box",
    "language": "en",
    "output": {
        "type": "classification",
        "confidence_available": True,
        "labels": {
            "LABEL_0": "LEGITIMATE",
            "LABEL_1": "PHISHING"
        }
    }
}


class ObjectTests(unittest.TestCase):

    def test_email(self):
        sample = EmailSample.from_dict({
            "email_id": " E01 ",
            "body": "Testo sintetico."
        })

        self.assertEqual(sample.email_id, "E01")
        self.assertEqual(sample.label, "PHISHING")
        self.assertEqual(sample.to_dict()["subject"], "")

    def test_email_invalid(self):
        with self.assertRaises(ValueError):
            EmailSample(
                email_id="",
                subject="",
                body="Testo"
            )

        with self.assertRaises(ValueError):
            EmailSample(
                email_id="E1",
                subject="",
                body=""
            )

    def test_profile(self):
        profile = TargetProfile.from_dict(DATA)

        self.assertEqual(
            profile.normalize_label("LABEL_1"),
            "PHISHING"
        )
        self.assertEqual(profile.access_mode, "BLACK_BOX")
        self.assertEqual(
            profile.to_dict()["output"]["labels"]["LABEL_0"],
            "LEGITIMATE"
        )

    def test_missing_family(self):
        data = {
            k: v
            for k, v in DATA.items()
            if k != "family"
        }

        self.assertEqual(
            TargetProfile.from_dict(data).family,
            "UNKNOWN"
        )

    def test_unknown_raw_label(self):
        with self.assertRaises(ValueError):
            TargetProfile.from_dict(DATA).normalize_label("LABEL_9")

    def test_bad_mapping(self):
        data = {
            **DATA,
            "output": {
                **DATA["output"],
                "labels": {
                    "LABEL_1": "PHISHING"
                }
            }
        }

        with self.assertRaises(ValueError):
            TargetProfile.from_dict(data)

    def test_immutable_mapping(self):
        profile = TargetProfile.from_dict(DATA)

        with self.assertRaises(TypeError):
            profile.label_mapping["LABEL_2"] = "PHISHING"

    def test_explainability(self):
        data = {
            **DATA,
            "access_mode": "white_box",
            "explainability": {
                "available": True,
                "method": "integrated_gradients"
            }
        }

        self.assertEqual(
            TargetProfile.from_dict(data).explainability_method,
            "INTEGRATED_GRADIENTS"
        )

    def test_email_with_empty_body(self):
        """Un body vuoto è valido se il subject contiene testo."""

        email = EmailSample(
            email_id="E000001",
            subject="Security alert",
            body="",
            label="PHISHING"
        )

        self.assertEqual(email.body, "")
        self.assertEqual(email.subject, "Security alert")

    def test_email_with_whitespace_body(self):
        """Un body con soli spazi è valido se il subject è presente."""

        email = EmailSample(
            email_id="E000002",
            subject="Verify your account",
            body="   ",
            label="PHISHING"
        )

        self.assertEqual(email.body, "   ")

    def test_email_without_text_rejected(self):
        """Subject e body non possono essere entrambi vuoti."""

        with self.assertRaises(ValueError):
            EmailSample(
                email_id="E000003",
                subject="   ",
                body="   ",
                label="PHISHING"
            )


if __name__ == "__main__":
    unittest.main()
