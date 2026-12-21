
"""Vettore numerico immutabile per gli esperimenti."""

from dataclasses import dataclass, field
from hashlib import sha256
from json import dumps
from math import isfinite
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np


def _json_copy(value: Any) -> Any:
    """Converte ricorsivamente i dati in valori JSON validi."""
    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float) and isfinite(value):
        return value

    if isinstance(value, Mapping):
        return {
            str(k): _json_copy(v)
            for k, v in value.items()
        }

    if isinstance(value, (tuple, list)):
        return [_json_copy(v) for v in value]

    raise TypeError("Valore non serializzabile")


def _freeze(value: Any) -> Any:
    """Protegge anche le strutture annidate dalle modifiche."""
    if isinstance(value, dict):
        return MappingProxyType({
            k: _freeze(v) for k, v in value.items()
        })

    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)

    return value


@dataclass(frozen=True, slots=True, eq=False)
class ContextVector:

    values: np.ndarray
    feature_names: tuple[str, ...]
    raw_features: Mapping[str, Any] = field(default_factory=dict)

    schema_version: str = "context_v2"
    action_ids: tuple[str, ...] = ()

    def __post_init__(self):

        vector = np.array(
            self.values,
            dtype=np.float64,
            copy=True
        )

        if (
            vector.ndim != 1
            or vector.size == 0
            or not np.isfinite(vector).all()
        ):
            raise ValueError("Vettore numerico non valido")

        names = tuple(self.feature_names)

        if (
            len(names) != vector.size
            or any(not isinstance(n, str) or not n.strip()
                   for n in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("Schema delle feature non valido")

        actions = tuple(self.action_ids)

        if (
            any(not isinstance(a, str) or not a.strip()
                for a in actions)
            or len(actions) != len(set(actions))
        ):
            raise ValueError("Identificativi azione non validi")

        if (
            not isinstance(self.schema_version, str)
            or not self.schema_version.strip()
        ):
            raise ValueError("Versione dello schema non valida")

        if not isinstance(self.raw_features, Mapping):
            raise TypeError("raw_features deve essere una mappa")

        raw = _freeze(_json_copy(self.raw_features))

        vector.flags.writeable = False

        object.__setattr__(self, "values", vector)
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "action_ids", actions)
        object.__setattr__(self, "raw_features", raw)

    @property
    def dimension(self) -> int:
        return int(self.values.size)

    @property
    def schema_hash(self) -> str:
        """Hash della struttura, non dei valori numerici."""
        schema = {
            "version": self.schema_version,
            "features": self.feature_names,
            "actions": self.action_ids,
        }

        encoded = dumps(
            schema,
            sort_keys=True,
            ensure_ascii=False
        ).encode("utf-8")

        return sha256(encoded).hexdigest()

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "schema_hash": self.schema_hash,
            "action_ids": list(self.action_ids),
            "values": self.values.tolist(),
            "feature_names": list(self.feature_names),
            "raw_features": _json_copy(self.raw_features),
        }
