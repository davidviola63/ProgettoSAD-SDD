"""Output canonico di un detector di phishing binario."""
from dataclasses import dataclass
from math import isclose, isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .target_profile import TargetProfile

LABELS = frozenset({"PHISHING", "LEGITIMATE"})


@dataclass(frozen=True, slots=True)
class TargetPrediction:
    """Label canonica; le due probabilita' sono presenti insieme oppure assenti.

    Gli score sono probabilita' riferite alle stesse classi, NON alla classe
    predetta a ogni chiamata. Sono opzionali se il target espone solo label.
    """

    target_id: str
    label: str
    raw_label: str
    phishing_score: float | None = None
    legitimate_score: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.target_id, str) or not self.target_id.strip():
            raise ValueError("target_id non valido")
        if not isinstance(self.label, str) or self.label.strip().upper() not in LABELS:
            raise ValueError("label deve essere PHISHING o LEGITIMATE")
        if not isinstance(self.raw_label, str) or not self.raw_label.strip():
            raise ValueError("raw_label deve essere una stringa non vuota")
        object.__setattr__(self, "target_id", self.target_id.strip())
        object.__setattr__(self, "label", self.label.strip().upper())
        object.__setattr__(self, "raw_label", self.raw_label.strip())

        p, q = self.phishing_score, self.legitimate_score
        if (p is None) != (q is None):
            raise ValueError("Specificare entrambi gli score o nessuno")
        if p is not None:
            for name, value in (("phishing_score", p), ("legitimate_score", q)):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"{name} deve essere una probabilita' finita in [0,1]")
            if not isclose(p + q, 1.0, abs_tol=1e-4, rel_tol=0.0):
                raise ValueError("Gli score delle due classi devono sommare a 1")
            object.__setattr__(self, "phishing_score", float(p))
            object.__setattr__(self, "legitimate_score", float(q))

    @classmethod
    def from_raw(cls, profile: "TargetProfile", raw_label: str | int,
                 phishing_score: float | None = None,
                 legitimate_score: float | None = None) -> "TargetPrediction":
        """Il TargetAdapter usa il mapping esplicito del TargetProfile."""
        if profile.confidence_available and (phishing_score is None or legitimate_score is None):
            raise ValueError("Il profilo dichiara gli score disponibili: fornirli entrambi")
        if not profile.confidence_available and (phishing_score is not None or legitimate_score is not None):
            raise ValueError("Il profilo non dichiara score disponibili")
        return cls(
            target_id=profile.target_id,
            label=profile.normalize_label(raw_label),
            raw_label=str(raw_label),
            phishing_score=phishing_score,
            legitimate_score=legitimate_score,
        )

    def to_dict(self) -> dict:
        return {
            "target_id": self.target_id,
            "label": self.label,
            "raw_label": self.raw_label,
            "scores": {"PHISHING": self.phishing_score, "LEGITIMATE": self.legitimate_score}
            if self.phishing_score is not None else None,
        }
