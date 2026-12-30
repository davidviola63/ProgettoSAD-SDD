"""Smoke test autonomo: eseguire dalla root del progetto dopo aver sostituito i due file."""
import unittest
import numpy as np

from model.context_builder import ContextBuilder
from model.email_feature_extractor import EmailFeatureExtractor
from objects.email_sample import EmailSample
from objects.email_attack_state import EmailAttackState


class TestContextBuilderCompatto(unittest.TestCase):
    def setUp(self):
        self.email = EmailSample(email_id="E001", subject="Verifica account", body="Test con https://example.org", label="PHISHING")
        self.extractor = EmailFeatureExtractor()
        self.extractor.fit([self.email])
        self.builder = ContextBuilder(self.extractor, ("SEQ01", "SEQ02", "SEQ03"))

    def test_dimensione_bias_e_catalogo(self):
        context = self.builder.build(self.email)
        self.assertEqual(context.dimension, 7)
        self.assertEqual(context.feature_names[-1], "bias")
        self.assertEqual(context.values[-1], 1.0)
        self.assertEqual(context.action_ids, ("SEQ01", "SEQ02", "SEQ03"))
        self.assertEqual(context.schema_version, "context_v3")

    def test_contesto_fisso_anche_con_stato_modificato(self):
        state = EmailAttackState.from_sample(self.email)
        changed = state.advance(
            action="SEQ01", new_subject="Oggetto modificato",
            new_body="Contenuto molto diverso", transformation_cost=1.0
        )
        before = self.builder.build(state)
        after = self.builder.build(changed)
        np.testing.assert_array_equal(before.values, after.values)
        self.assertEqual(before.schema_hash, after.schema_hash)

    def test_catalogo_cambia_hash_non_dimensione(self):
        first = self.builder.build(self.email)
        second = ContextBuilder(self.extractor, ("SEQ01", "SEQ99")).build(self.email)
        self.assertEqual(first.dimension, second.dimension)
        self.assertNotEqual(first.schema_hash, second.schema_hash)

    def test_action_ids_non_validi(self):
        with self.assertRaises(ValueError):
            ContextBuilder(self.extractor, ("SEQ01", "SEQ01"))
        with self.assertRaises(ValueError):
            ContextBuilder(self.extractor, ())


if __name__ == "__main__":
    unittest.main()
