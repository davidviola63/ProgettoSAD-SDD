"""Test senza installazione di TextFlint: backend controllato e riproducibile."""
import unittest
from pathlib import Path
from model.textflint_adapter import TextFlintSequenceExecutor

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "data" / "configs"


def fake_backend(name, text):
    # Un passo volutamente non applicabile; le altre UT aggiungono un marcatore.
    if name == "Punctuation":
        return None
    if name == "Typos" and "FAIL" in text:
        raise RuntimeError("Errore simulato")
    return text + f" [{name}]"


class TestSequenceExecutor(unittest.TestCase):
    def setUp(self):
        self.executor = TextFlintSequenceExecutor(
            CONFIG / "textflint_actions.json",
            CONFIG / "textflint_sequences.json",
            backend=fake_backend,
        )

    def test_catalog_10_sequences(self):
        self.assertEqual(len(self.executor.sequence_ids), 10)
        self.assertEqual(len(self.executor.sequences["SEQ01"]["transformations"]), 3)
        self.assertEqual(len(self.executor.sequences["SEQ10"]["transformations"]), 6)

    def test_executes_in_order(self):
        result = self.executor.execute("SEQ01", "The workshop starts Monday.")
        self.assertEqual(result.status, "ACCEPTED")
        self.assertEqual(result.applied_count, 3)
        self.assertEqual([s.name for s in result.steps], ["Keyboard", "Typos", "SwapSynWordNet"])
        self.assertTrue(result.transformed_text.endswith("[SwapSynWordNet]"))

    def test_nonapplicable_step_is_recorded(self):
        result = self.executor.execute("SEQ02", "The workshop starts Monday.")
        self.assertEqual(result.steps[0].status, "NOT_APPLICABLE")
        self.assertEqual(result.applied_count, 2)

    def test_independent_execution_uses_original(self):
        original = "The workshop starts Monday."
        first = self.executor.execute("SEQ01", original)
        second = self.executor.execute("SEQ02", original)
        self.assertEqual(first.original_text, second.original_text)
        self.assertNotIn("[Keyboard]", second.transformed_text)

    def test_backend_error_is_visible(self):
        result = self.executor.execute("SEQ01", "FAIL test")
        self.assertEqual(result.status, "ERROR")
        self.assertEqual([step.status for step in result.steps], ["APPLIED", "ERROR"])
        self.assertEqual(result.applied_count, 1)

    def test_unknown_sequence(self):
        with self.assertRaises(ValueError):
            self.executor.execute("SEQ99", "Hello")


if __name__ == "__main__":
    unittest.main()
