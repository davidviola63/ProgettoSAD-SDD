"""Step 07 - Esecuzione di sequenze TextFlint per test di qualità linguistica.

La classe non contiene classificatori, predizioni, reward o aggiornamenti LinUCB.
Un'azione composta (SEQxx) e' una lista ORDINATA di trasformazioni UT.

Nota: la libreria TextFlint deve essere installata per l'esecuzione reale.
Nei test unitari viene usato un backend fittizio, senza dipendenze esterne.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping


# 1. Risultato: separa i singoli passaggi dall'esito dell'intera sequenza.
@dataclass(frozen=True, slots=True)
class TransformationStep:
    action_id: str
    name: str
    status: str  # APPLIED, NOT_APPLICABLE, ERROR
    error: str | None = None


@dataclass(frozen=True, slots=True)
class SequenceResult:
    sequence_id: str
    original_text: str
    transformed_text: str
    status: str  # ACCEPTED, NOT_APPLICABLE, ERROR
    steps: tuple[TransformationStep, ...]

    @property
    def applied_count(self) -> int:
        return sum(step.status == "APPLIED" for step in self.steps)

    @property
    def attempted_count(self) -> int:
        return len(self.steps)


# 2. Backend reale: istanzia una trasformazione TextFlint e la applica.
#    I riferimenti alla libreria sono caricati solo quando serve.
class TextFlintBackend:
    """Interfaccia ridotta: __call__(nome_trasformazione, testo) -> testo | None."""

    def __init__(self) -> None:
        self._classes: dict[str, type] = {}

    def __call__(self, transformation_name: str, text: str) -> str | None:
        try:
            from textflint.input.component.sample.ut_sample import UTSample
        except ImportError as exc:
            raise RuntimeError(
                "TextFlint non disponibile: installare la dipendenza nell'ambiente del progetto"
            ) from exc

        if transformation_name not in self._classes:
            # TextFlint impiega un modulo distinto per ciascuna UT. Es.: WordCase -> word_case.
            # Associa ogni classe TextFlint al suo modulo effettivo.
            TRANSFORMATION_MODULES = {
                "WordCase": "word_case",
                "Punctuation": "punctuation",
                "Contraction": "contraction",
                "Keyboard": "keyboard",
                "Typos": "typos",
                "SpellingError": "spelling_error",
                "SwapSynWordNet": "swap_syn_wordnet",
                "InsertAdv": "insert_adv",
            }

            module_name = TRANSFORMATION_MODULES[transformation_name]
            last_error: ImportError | None = None
            for prefix in (
                "textflint.generation.transformation.UT",
                "textflint.generation_layer.transformation.UT",
            ):
                try:
                    module = importlib.import_module(f"{prefix}.{module_name}")
                    self._classes[transformation_name] = getattr(module, transformation_name)
                    break
                except (ImportError, AttributeError) as exc:
                    last_error = ImportError(str(exc))
            else:
                raise RuntimeError(
                    f"Trasformazione TextFlint non importabile: {transformation_name}"
                ) from last_error

        transformation = self._classes[transformation_name]()
        samples = transformation.transform(UTSample({"x": text}), n=1, field="x")
        if not samples:
            return None
        output = samples[0].dump()["x"]
        if not isinstance(output, str):
            raise TypeError("TextFlint ha restituito un testo non valido")
        return output


# 3. Catalogo: verifica i riferimenti tra sequenze e trasformazioni elementari.
class TextFlintSequenceExecutor:
    def __init__(
        self,
        actions_path: str | Path,
        sequences_path: str | Path,
        *,
        backend: Callable[[str, str], str | None] | None = None,
    ) -> None:
        actions = json.loads(Path(actions_path).read_text(encoding="utf-8"))
        sequences = json.loads(Path(sequences_path).read_text(encoding="utf-8"))

        self.transformations: Mapping[str, str] = actions["transformations"]
        self.sequence_ids = tuple(sequences["action_ids"])
        self.sequences: Mapping[str, dict] = sequences["sequences"]
        self.backend = backend if backend is not None else TextFlintBackend()

        if not self.sequence_ids or len(set(self.sequence_ids)) != len(self.sequence_ids):
            raise ValueError("Il catalogo richiede ID di sequenza univoci")
        if set(self.sequence_ids) != set(self.sequences):
            raise ValueError("Le sequenze non corrispondono agli action_ids")
        if set(actions["action_ids"]) != set(self.transformations):
            raise ValueError("Il catalogo delle UT non e' coerente")
        for seq_id in self.sequence_ids:
            item = self.sequences[seq_id]
            steps = item["transformations"]
            if not isinstance(steps, list) or not 3 <= len(steps) <= 6:
                raise ValueError(f"Lunghezza non valida per {seq_id}")
            if item.get("length") != len(steps):
                raise ValueError(f"Campo length incoerente per {seq_id}")
            if len(set(steps)) != len(steps):
                raise ValueError(f"Trasformazioni ripetute in {seq_id}")
            if any(step not in self.transformations for step in steps):
                raise ValueError(f"UT sconosciuta in {seq_id}")

    # 4. Esecuzione: ogni sequenza parte dal testo dato, senza stato condiviso.
    #    Se una UT non produce variazioni, si prosegue con quella successiva.
    def execute(self, sequence_id: str, original_text: str) -> SequenceResult:
        if sequence_id not in self.sequences:
            raise ValueError(f"Sequenza sconosciuta: {sequence_id}")
        if not isinstance(original_text, str) or not original_text.strip():
            raise ValueError("original_text deve essere una stringa non vuota")

        current = original_text
        steps: list[TransformationStep] = []
        for ut_id in self.sequences[sequence_id]["transformations"]:
            name = self.transformations[ut_id]
            try:
                candidate = self.backend(name, current)
                if candidate is not None and not isinstance(candidate, str):
                    raise TypeError("Il backend deve restituire str oppure None")
                if candidate is None or candidate == current or not candidate.strip():
                    steps.append(TransformationStep(ut_id, name, "NOT_APPLICABLE"))
                    continue
                current = candidate
                steps.append(TransformationStep(ut_id, name, "APPLIED"))
            except Exception as exc:
                steps.append(TransformationStep(ut_id, name, "ERROR", str(exc)))
                # Non nascondiamo un'esecuzione parziale: il chiamante vede ERROR.
                return SequenceResult(sequence_id, original_text, current, "ERROR", tuple(steps))

        status = "ACCEPTED" if current != original_text else "NOT_APPLICABLE"
        return SequenceResult(sequence_id, original_text, current, status, tuple(steps))
