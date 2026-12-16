"""Contesto numerico a dimensione fissa utilizzato da LinUCB."""
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Mapping, Any
import numpy as np


def _json_value(value: Any) -> Any:
    """Copia difensiva di primitive JSON; rifiuta oggetti non serializzabili."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and isfinite(value):
        return value
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    raise TypeError(f"Feature grezza non serializzabile: {type(value).__name__}")


@dataclass(frozen=True, slots=True, eq=False)
class ContextVector:
    values: np.ndarray
    feature_names: tuple[str, ...]
    raw_features: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        vector = np.asarray(self.values, dtype=np.float64).copy()
        if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError("values deve essere un vettore 1D non vuoto di valori finiti")
        names = tuple(self.feature_names)
        if len(names) != vector.size or any(not isinstance(n, str) or not n.strip() for n in names):
            raise ValueError("feature_names deve contenere un nome valido per componente")
        if len(names) != len(set(names)):
            raise ValueError("I nomi delle feature devono essere univoci")
        if not isinstance(self.raw_features, Mapping):
            raise TypeError("raw_features deve essere una mappa")
        snapshot = _json_value(dict(self.raw_features))
        vector.flags.writeable = False
        object.__setattr__(self, "values", vector)
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "raw_features", MappingProxyType(snapshot))

    def to_dict(self) -> dict:
        return {
            "values": self.values.tolist(),
            "feature_names": list(self.feature_names),
            "raw_features": _json_value(dict(self.raw_features)),
        }

    @property
    def dimension(self) -> int:
        return int(self.values.size)
