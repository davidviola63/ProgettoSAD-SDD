
"""Record immutabile di un tentativo di trasformazione."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

from .target_prediction import TargetPrediction


AttackStatus = Literal[
    "ACCEPTED",
    "REJECTED",
    "NOT_APPLICABLE",
    "ERROR",
]


@dataclass(frozen=True, slots=True)
class AttackRecord:
    # Identificazione del tentativo
    episode_id: str
    email_id: str
    target_id: str
    iteration: int
    action: str

    # Risultato della trasformazione
    status: AttackStatus
    text_before: str
    text_after: str | None = None

    # Predizioni del detector
    prediction_before: TargetPrediction | None = None
    prediction_after: TargetPrediction | None = None

    # Valutazioni e feedback
    semantic_similarity: float | None = None
    plausibility_score: float | None = None
    reward: float | None = None

    # Costi
    transformation_cost: float = 0.0
    query_cost: int = 0
    cumulative_cost: float = 0.0

    # Informazioni aggiuntive
    failure_reason: str | None = None
    stop_reason: str | None = None

    def __post_init__(self):
        # Controllo degli identificativi
        for name in ("episode_id", "email_id", "target_id", "action"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} non valido")

        if type(self.iteration) is not int or self.iteration < 1:
            raise ValueError("iteration deve essere >= 1")

        if self.status not in (
            "ACCEPTED", "REJECTED", "NOT_APPLICABLE", "ERROR"
        ):
            raise ValueError("Stato del tentativo non valido")

        # Controllo dei testi
        if not isinstance(self.text_before, str) or not self.text_before.strip():
            raise ValueError("text_before non valido")

        if self.text_after is not None and not isinstance(self.text_after, str):
            raise TypeError("text_after deve essere una stringa oppure None")

        if self.status in ("ACCEPTED", "REJECTED"):
            if not self.text_after or self.text_after == self.text_before:
                raise ValueError("È necessario un testo candidato modificato")

        if self.status == "NOT_APPLICABLE" and self.text_after is not None:
            raise ValueError("NOT_APPLICABLE non può avere un testo candidato")

        # Controllo delle metriche
        for name in ("semantic_similarity", "plausibility_score"):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"{name} non valido")
                if not isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"{name} deve essere in [0,1]")

        # Controllo dei costi e del reward
        for name in ("reward", "transformation_cost", "cumulative_cost"):
            value = getattr(self, name)
            if value is None and name == "reward":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} non valido")
            if not isfinite(value):
                raise ValueError(f"{name} deve essere finito")

        if self.transformation_cost < 0 or self.cumulative_cost < 0:
            raise ValueError("I costi non possono essere negativi")

        if self.cumulative_cost < self.transformation_cost:
            raise ValueError("Costo cumulativo incoerente")

        if type(self.query_cost) is not int or self.query_cost < 0:
            raise ValueError("query_cost non valido")

        # Controllo delle predizioni
        for prediction in (self.prediction_before, self.prediction_after):
            if prediction is not None:
                if not isinstance(prediction, TargetPrediction):
                    raise TypeError("Predizione non valida")
                if prediction.target_id != self.target_id:
                    raise ValueError("target_id della predizione non coerente")

        for name in ("failure_reason", "stop_reason"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, str) or not value.strip()
            ):
                raise ValueError(f"{name} non valido")

    @property
    def valid_transformation(self) -> bool:
        """Indica se il candidato è stato accettato."""
        return self.status == "ACCEPTED"

    def to_dict(self) -> dict:
        """Restituisce una rappresentazione serializzabile."""
        return {
            "episode_id": self.episode_id,
            "email_id": self.email_id,
            "target_id": self.target_id,
            "iteration": self.iteration,
            "action": self.action,
            "status": self.status,
            "text_before": self.text_before,
            "text_after": self.text_after,
            "prediction_before": (
                self.prediction_before.to_dict()
                if self.prediction_before else None
            ),
            "prediction_after": (
                self.prediction_after.to_dict()
                if self.prediction_after else None
            ),
            "semantic_similarity": self.semantic_similarity,
            "plausibility_score": self.plausibility_score,
            "reward": self.reward,
            "transformation_cost": self.transformation_cost,
            "query_cost": self.query_cost,
            "cumulative_cost": self.cumulative_cost,
            "valid_transformation": self.valid_transformation,
            "failure_reason": self.failure_reason,
            "stop_reason": self.stop_reason,
        }
