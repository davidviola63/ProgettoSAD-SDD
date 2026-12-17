import json
import tempfile
import unittest
from pathlib import Path
from manager.dataset_manager import (
    load_records,
    save_split,
    split_records,
    load_label_mapping,
    to_email_sample,
)

class DatasetManagerTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"sender": f"sender{i}@example.test", "receiver": "r@example.test", "date": "2020-01-01", "subject": f"S{i}", "body": f"Synthetic body {i}", "label": 1, "urls": 0} for i in range(100)]

    def test_exact_split(self):
        a, b = split_records(self.rows)
        self.assertEqual((len(a), len(b)), (80, 20))
        self.assertFalse(set(x['email_id'] for x in a) & set(x['email_id'] for x in b))

    def test_repeatable(self):
        self.assertEqual(split_records(self.rows, seed=42), split_records(self.rows, seed=42))
        self.assertNotEqual(split_records(self.rows, seed=42), split_records(self.rows, seed=43))

    def test_preserves_fields(self):
        train, _ = split_records(self.rows)
        self.assertIn('sender', train[0]); self.assertIn('urls', train[0])

    def test_wrong_label_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / 'data.json'
            file.write_text(json.dumps([{**self.rows[0], 'label': 0}]), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_records(file)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / 'raw.json'; dest = Path(d) / 'out'
            src.write_text(json.dumps(self.rows), encoding='utf-8')
            summary = save_split(src, dest)
            self.assertEqual(summary['total'], 100)
            self.assertEqual(len(json.loads((dest/'test.json').read_text())), 20)
            self.assertTrue((dest/'split_manifest.json').exists())

    def test_load_label_mapping(self):
        """Verifica il caricamento del mapping di Nazario."""

        mapping = load_label_mapping("data/configs/nazario.json")

        self.assertEqual(mapping["1"], "PHISHING")
        self.assertEqual(mapping["0"], "LEGITIMATE")


    def test_to_email_sample(self):
        """Verifica la conversione di un record in EmailSample."""

        mapping = load_label_mapping("data/configs/nazario.json")

        record = {
            "email_id": "E000001",
            "subject": "Security alert",
            "body": "Please verify your account.",
            "label": 1,
        }

        email = to_email_sample(record, mapping)

        self.assertEqual(email.email_id, "E000001")
        self.assertEqual(email.label, "PHISHING")
        self.assertEqual(email.subject, record["subject"])
        self.assertEqual(email.body, record["body"])

        # Il record originale non deve essere modificato.
        self.assertEqual(record["label"], 1)

if __name__ == '__main__':
    unittest.main()
