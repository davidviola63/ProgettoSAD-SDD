"""Step 04 - Costruzione del contesto numerico per il monitoraggio di robustezza.

Non applica trasformazioni, non interroga il detector e non aggiorna LinUCB.
La parte storica descrive esclusivamente i tentativi gia' conclusi.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from model.email_feature_extractor import EmailFeatureExtractor
from objects.context_vector import ContextVector
from objects.email_attack_state import EmailAttackState
from objects.target_prediction import TargetPrediction


class ContextBuilder:
    """Produce 25 feature: 6 testo, 3 predizione, 3 episodio, 5 qualita', 8 azioni."""

    HISTORY_FIELDS = (
        "mean_similarity", "mean_plausibility", "mean_cost", "valid_rate"
    )

    def __init__(
        self,
        extractor: EmailFeatureExtractor,
        action_ids: Sequence[str],
        *,
        max_iterations: int = 5,
        max_queries: int = 10,
    ) -> None:
        if not isinstance(extractor, EmailFeatureExtractor):
            raise TypeError("extractor deve essere un EmailFeatureExtractor")
        actions = tuple(action_ids)
        if (len(actions) != 8 or any(not isinstance(a, str) or not a.strip() for a in actions)
                or len(set(actions)) != 8):
            raise ValueError("Occorrono 8 action_ids univoci e non vuoti")
        if type(max_iterations) is not int or max_iterations <= 0:
            raise ValueError("max_iterations deve essere un intero positivo")
        if type(max_queries) is not int or max_queries <= 0:
            raise ValueError("max_queries deve essere un intero positivo")
        self.extractor = extractor
        self.action_ids = actions
        self.max_iterations = max_iterations
        self.max_queries = max_queries
        self.feature_names = (
            *EmailFeatureExtractor.FEATURE_NAMES,
            "phishing_score", "predicted_phishing", "score_available",
            "iteration_ratio", "query_usage_ratio", "log_cumulative_cost",
            "mean_similarity", "mean_plausibility", "log_mean_cost",
            "valid_rate", "quality_available",
            *(f"action_{i}_count" for i in range(8)),
        )
        assert len(self.feature_names) == 25

    @staticmethod
    def _number(value: object, name: str, *, minimum: float = 0.0,
                maximum: float | None = None) -> float:
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            raise ValueError(f"{name} deve essere numerico e finito")
        value = float(value)
        if value < minimum or (maximum is not None and value > maximum):
            raise ValueError(f"{name} fuori intervallo")
        return value

    def _read_history(self, summary: Mapping | None) -> tuple[list[float], dict]:
        """Accetta un riepilogo di tentativi conclusi, non l'intero AttackRecord.

        Schema (se presente):
          attempt_count: int
          action_counts: dict[action_id, int] (tutte le 8 chiavi)
          mean_similarity: float in [0,1] oppure None
          mean_plausibility: float in [0,1] oppure None
          mean_cost: float >=0 oppure None
          valid_rate: float in [0,1] oppure None
        Le quattro medie/tassi devono essere tutte presenti o tutte None.
        """
        if summary is None:
            summary = {
                "attempt_count": 0,
                "action_counts": {action: 0 for action in self.action_ids},
                **{name: None for name in self.HISTORY_FIELDS},
            }
        if not isinstance(summary, Mapping):
            raise TypeError("history_summary deve essere una mappa o None")

        count = summary.get("attempt_count")
        if type(count) is not int or count < 0:
            raise ValueError("attempt_count deve essere un intero non negativo")
        counts = summary.get("action_counts")
        if not isinstance(counts, Mapping) or set(counts) != set(self.action_ids):
            raise ValueError("action_counts deve contenere esattamente le 8 azioni")
        if any(type(n) is not int or n < 0 for n in counts.values()):
            raise ValueError("I conteggi delle azioni devono essere interi non negativi")
        if sum(counts.values()) != count:
            raise ValueError("La somma degli utilizzi deve coincidere con attempt_count")

        metrics = [summary.get(name) for name in self.HISTORY_FIELDS]
        if count == 0:
            if any(v is not None for v in metrics):
                raise ValueError("Senza tentativi, le statistiche devono essere None")
            metrics_numeric = [0.0] * 4
            available = 0.0
        else:
            if any(v is None for v in metrics):
                raise ValueError("Con tentativi, tutte le statistiche devono essere presenti")
            metrics_numeric = [
                self._number(metrics[0], "mean_similarity", maximum=1.0),
                self._number(metrics[1], "mean_plausibility", maximum=1.0),
                self._number(metrics[2], "mean_cost"),
                self._number(metrics[3], "valid_rate", maximum=1.0),
            ]
            available = 1.0

        sim, plaus, cost, valid = metrics_numeric
        values = [sim, plaus, math.log1p(cost), valid, available]
        values.extend(float(counts[action]) for action in self.action_ids)
        raw = {
            "attempt_count": count,
            "action_counts": dict(counts),
            "mean_similarity": metrics[0],
            "mean_plausibility": metrics[1],
            "mean_cost": metrics[2],
            "valid_rate": metrics[3],
        }
        return values, raw

    def build(
        self,
        state: EmailAttackState,
        prediction: TargetPrediction,
        *,
        query_count: int = 0,
        history_summary: Mapping | None = None,
    ) -> ContextVector:
        """Costruisce il contesto prima della prossima scelta; nessun dato futuro."""
        if not isinstance(state, EmailAttackState):
            raise TypeError("state deve essere EmailAttackState")
        if not isinstance(prediction, TargetPrediction):
            raise TypeError("prediction deve essere TargetPrediction")
        if type(query_count) is not int or not 0 <= query_count <= self.max_queries:
            raise ValueError("query_count fuori budget")
        if state.iteration > self.max_iterations:
            raise ValueError("iteration fuori budget")

        email = self.extractor.extract(state)
        if tuple(email) != tuple(EmailFeatureExtractor.FEATURE_NAMES):
            raise ValueError("Schema dell'EmailFeatureExtractor incompatibile")

        score_available = float(prediction.phishing_score is not None)
        prediction_features = [
            prediction.phishing_score if prediction.phishing_score is not None else 0.0,
            float(prediction.label == "PHISHING"),
            score_available,
        ]
        state_features = [
            state.iteration / self.max_iterations,
            query_count / self.max_queries,
            math.log1p(state.cumulative_transformation_cost),
        ]
        history_values, history_raw = self._read_history(history_summary)

        values = np.asarray(
            [*(float(email[name]) for name in EmailFeatureExtractor.FEATURE_NAMES),
             *prediction_features, *state_features, *history_values],
            dtype=np.float64,
        )
        return ContextVector(
            values=values,
            feature_names=self.feature_names,
            raw_features={
                "email": dict(email),
                "prediction": prediction.to_dict(),
                "state": state.to_dict(),
                "query_count": query_count,
                "history": history_raw,
            },
            schema_version="context_v2",
            action_ids=self.action_ids,
        )
