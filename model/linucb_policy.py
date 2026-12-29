"""Step 06 - Disjoint LinUCB per selezionare azioni composte.

La classe non conosce TextFlint, le e-mail o i detector: riceve soltanto
un ContextVector e un reward numerico associato alla qualita' dell'output.
Ogni action_id identifica una sequenza predefinita (es. "SEQ01").
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from objects.context_vector import ContextVector


class LinUCBPolicy:
    """Disjoint LinUCB: ogni azione possiede una propria coppia (A, b)."""

    MODEL_VERSION = "disjoint_linucb_v1"

    # 1. Inizializzazione: definisce i bracci e lo stato matematico iniziale.
    def __init__(
        self,
        action_ids: Sequence[str],
        dimension: int = 7,
        alpha: float = 1.0,
    ) -> None:
        actions = tuple(action_ids)
        if not actions or any(not isinstance(a, str) or not a.strip() for a in actions):
            raise ValueError("action_ids deve contenere almeno un identificativo valido")
        if len(set(actions)) != len(actions):
            raise ValueError("Gli identificativi delle azioni devono essere univoci")
        if type(dimension) is not int or dimension <= 0:
            raise ValueError("dimension deve essere un intero positivo")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha deve essere un numero finito e non negativo")

        self.action_ids = actions
        self.dimension = dimension
        self.alpha = float(alpha)
        # A = I: regolarizzazione iniziale, evita matrici singolari.
        self._A = {a: np.eye(dimension, dtype=np.float64) for a in actions}
        # b = 0: nessuna osservazione e nessuna preferenza iniziale.
        self._b = {a: np.zeros(dimension, dtype=np.float64) for a in actions}
        self._updates = {a: 0 for a in actions}
        self._schema_hash: str | None = None
        self._frozen = False

    @property
    def frozen(self) -> bool:
        return self._frozen

    @property
    def schema_hash(self) -> str | None:
        return self._schema_hash

    @property
    def update_counts(self) -> dict[str, int]:
        return dict(self._updates)

    # 2. Validazione: impedisce di mescolare feature o cataloghi diversi.
    def _checked_features(self, context: ContextVector) -> np.ndarray:
        if not isinstance(context, ContextVector):
            raise TypeError("context deve essere un ContextVector")
        if context.dimension != self.dimension:
            raise ValueError("Dimensione del contesto incompatibile")
        if context.action_ids != self.action_ids:
            raise ValueError("Catalogo/ordine delle azioni incompatibile")
        if self._schema_hash is None:
            # Il primo contesto stabilisce lo schema per tutto l'addestramento.
            self._schema_hash = context.schema_hash
        elif context.schema_hash != self._schema_hash:
            raise ValueError("Schema delle feature incompatibile")
        return context.values

    # 3. Punteggio: stima del reward + bonus di incertezza.
    def score_actions(self, context: ContextVector) -> dict[str, float]:
        """Restituisce un punteggio per azione; non aggiorna A o b."""
        x = self._checked_features(context)
        scores = {}
        for action in self.action_ids:
            A, b = self._A[action], self._b[action]
            # solve(A, b) = theta, senza calcolare esplicitamente A^-1.
            theta = np.linalg.solve(A, b)
            expected_reward = float(x @ theta)
            # solve(A, x) permette di calcolare x^T A^-1 x.
            uncertainty_sq = max(0.0, float(x @ np.linalg.solve(A, x)))
            # In valutazione frozen scegliamo in base alla sola stima.
            exploration = 0.0 if self._frozen else self.alpha * math.sqrt(uncertainty_sq)
            scores[action] = expected_reward + exploration
        return scores

    # 4. Selezione: sceglie il braccio con punteggio maggiore.
    def select_action(self, context: ContextVector) -> str:
        """In caso di parita' sceglie il primo ID (ordine riproducibile)."""
        scores = self.score_actions(context)
        return max(self.action_ids, key=lambda a: scores[a])

    # 5. Aggiornamento: impara solo dal reward dell'azione osservata.
    def update(self, context: ContextVector, action_id: str, reward: float) -> None:
        if self._frozen:
            raise RuntimeError("La policy frozen non puo' essere aggiornata")
        if action_id not in self._A:
            raise ValueError("Azione non presente nel catalogo")
        if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(reward):
            raise ValueError("reward deve essere numerico e finito")
        x = self._checked_features(context)
        # A_a <- A_a + x x^T; b_a <- b_a + r x.
        self._A[action_id] += np.outer(x, x)
        self._b[action_id] += float(reward) * x
        self._updates[action_id] += 1

    # 6. Frozen policy: interrompe l'apprendimento e la esplorazione UCB.
    def freeze(self) -> None:
        self._frozen = True

    # 7. Persistenza: salva parametri, schema e catalogo in JSON leggibile.
    def save(self, path: str | Path) -> None:
        if self._schema_hash is None:
            raise RuntimeError("Usare almeno un ContextVector prima di salvare")
        payload = {
            "model_version": self.MODEL_VERSION,
            "action_ids": list(self.action_ids),
            "dimension": self.dimension,
            "alpha": self.alpha,
            "schema_hash": self._schema_hash,
            "frozen": self._frozen,
            "A": {a: self._A[a].tolist() for a in self.action_ids},
            "b": {a: self._b[a].tolist() for a in self.action_ids},
            "update_counts": self._updates,
        }
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, *, context: ContextVector | None = None) -> "LinUCBPolicy":
        """Ricarica il modello; context opzionale verifica subito lo schema."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("model_version") != cls.MODEL_VERSION:
            raise ValueError("Versione del modello incompatibile")
        model = cls(payload["action_ids"], payload["dimension"], payload["alpha"])
        schema = payload["schema_hash"]
        if not isinstance(schema, str) or not schema:
            raise ValueError("schema_hash non valido")
        for action in model.action_ids:
            A = np.asarray(payload["A"][action], dtype=np.float64)
            b = np.asarray(payload["b"][action], dtype=np.float64)
            count = payload["update_counts"][action]
            if (A.shape != (model.dimension, model.dimension)
                    or b.shape != (model.dimension,)
                    or not np.isfinite(A).all() or not np.isfinite(b).all()
                    or not np.allclose(A, A.T)
                    or np.linalg.eigvalsh(A).min() <= 0
                    or type(count) is not int or count < 0):
                raise ValueError(f"Parametri non validi per {action}")
            model._A[action] = A
            model._b[action] = b
            model._updates[action] = count
        model._schema_hash = schema
        frozen = payload["frozen"]
        if type(frozen) is not bool:
            raise ValueError("Valore frozen non valido")
        model._frozen = frozen
        if context is not None:
            model._checked_features(context)
        return model
