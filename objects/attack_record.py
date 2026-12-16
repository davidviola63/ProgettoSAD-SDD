"""Record di una singola iterazione di valutazione adversarial."""
from dataclasses import dataclass
from math import isfinite
from .target_prediction import TargetPrediction


def _unit(name: str, value: float | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} deve appartenere a [0,1] oppure essere None")


@dataclass(frozen=True, slots=True)
class AttackRecord:
    """Osservazione di un singolo tentativo; lo storico viene gestito altrove.

    'success' e' vero soltanto se il detector inizialmente classificava
    PHISHING e, dopo la trasformazione valida, classifica LEGITIMATE.
    """

    episode_id: str
    email_id: str
    target_id: str
    iteration: int
    action: str
    text_before: str
    text_after: str
    prediction_before: TargetPrediction
    prediction_after: TargetPrediction
    reward: float
    semantic_similarity: float | None
    plausibility_score: float | None
    transformation_cost: float
    query_cost: int
    cumulative_cost: float
    valid_transformation: bool
    success: bool
    stop_reason: str | None = None

    def __post_init__(self) -> None:
        for name in ("episode_id", "email_id", "target_id", "action", "text_before", "text_after"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} deve essere una stringa non vuota")
        if type(self.iteration) is not int or self.iteration < 1:
            raise ValueError("iteration deve essere >= 1")
        if type(self.query_cost) is not int or self.query_cost < 0:
            raise ValueError("query_cost deve essere un intero non negativo")
        for name in ("reward", "transformation_cost", "cumulative_cost"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError(f"{name} deve essere finito")
        if self.transformation_cost < 0 or self.cumulative_cost < 0:
            raise ValueError("I costi non possono essere negativi")
        if self.cumulative_cost < self.transformation_cost:
            raise ValueError("Il costo cumulativo non puo' essere inferiore al costo dell'azione")
        _unit("semantic_similarity", self.semantic_similarity)
        _unit("plausibility_score", self.plausibility_score)
        if type(self.valid_transformation) is not bool or type(self.success) is not bool:
            raise TypeError("valid_transformation e success devono essere booleani")
        if self.stop_reason is not None and (not isinstance(self.stop_reason, str) or not self.stop_reason.strip()):
            raise ValueError("stop_reason deve essere None o una stringa non vuota")
        if not isinstance(self.prediction_before, TargetPrediction) or not isinstance(self.prediction_after, TargetPrediction):
            raise TypeError("Le prediction devono essere TargetPrediction")
        if self.target_id != self.prediction_before.target_id or self.target_id != self.prediction_after.target_id:
            raise ValueError("Le prediction devono provenire dallo stesso target_id")
        expected_success = (self.valid_transformation
                            and self.prediction_before.label == "PHISHING"
                            and self.prediction_after.label == "LEGITIMATE")
        if self.success != expected_success:
            raise ValueError("success non coerente con le label e la validita' della trasformazione")

    def to_dict(self) -> dict:
        return {
            "episode_id": self.episode_id, "email_id": self.email_id, "target_id": self.target_id,
            "iteration": self.iteration, "action": self.action,
            "text_before": self.text_before, "text_after": self.text_after,
            "prediction_before": self.prediction_before.to_dict(),
            "prediction_after": self.prediction_after.to_dict(),
            "reward": float(self.reward), "semantic_similarity": self.semantic_similarity,
            "plausibility_score": self.plausibility_score,
            "transformation_cost": float(self.transformation_cost), "query_cost": self.query_cost,
            "cumulative_cost": float(self.cumulative_cost),
            "valid_transformation": self.valid_transformation,
            "success": self.success, "stop_reason": self.stop_reason,
        }
