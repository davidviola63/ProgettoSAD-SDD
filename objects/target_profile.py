from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True, slots=True)
class TargetProfile:
    """Descrizione iniziale e statica di un detector di phishing BERT-like."""

    target_id: str
    access_mode: str
    language: str
    label_mapping: Mapping[str, str]
    family: str = "UNKNOWN"
    architecture: str | None = None
    output_type: str = "CLASSIFICATION"
    confidence_available: bool = False
    explainability_available: bool = False
    explainability_method: str | None = None

    def __post_init__(self) -> None:
        for name in ("target_id", "access_mode", "language", "family", "output_type"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} deve essere una stringa non vuota")

        access = self.access_mode.strip().upper()
        if access not in {"BLACK_BOX", "WHITE_BOX"}:
            raise ValueError("access_mode deve essere BLACK_BOX o WHITE_BOX")
        object.__setattr__(self, "access_mode", access)
        object.__setattr__(self, "target_id", self.target_id.strip())
        object.__setattr__(self, "language", self.language.strip().lower())
        object.__setattr__(self, "family", self.family.strip().upper())

        output = self.output_type.strip().upper()
        if output != "CLASSIFICATION":
            raise ValueError("Il prototipo supporta solo output_type=CLASSIFICATION")
        object.__setattr__(self, "output_type", output)

        for name in ("confidence_available", "explainability_available"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} deve essere booleano")

        if self.architecture is not None:
            if not isinstance(self.architecture, str) or not self.architecture.strip():
                raise ValueError("architecture deve essere una stringa non vuota o None")
            object.__setattr__(self, "architecture", self.architecture.strip().upper())

        if self.explainability_available:
            if not isinstance(self.explainability_method, str) or not self.explainability_method.strip():
                raise ValueError("Se explainability_available=True, indicare explainability_method")
            object.__setattr__(self, "explainability_method", self.explainability_method.strip().upper())
        elif self.explainability_method is not None:
            raise ValueError("explainability_method richiede explainability_available=True")

        if not isinstance(self.label_mapping, Mapping) or not self.label_mapping:
            raise ValueError("label_mapping deve essere una mappa non vuota")
        normalized: dict[str, str] = {}
        for raw, semantic in self.label_mapping.items():
            raw_key = str(raw).strip()
            if not raw_key or not isinstance(semantic, str):
                raise ValueError("Le label originali devono essere non vuote e i valori stringhe")
            canon = semantic.strip().upper()
            if canon not in {"PHISHING", "LEGITIMATE"}:
                raise ValueError(f"Label canonica non valida per {raw_key}: {semantic}")
            if raw_key in normalized:
                raise ValueError(f"Label originale duplicata: {raw_key}")
            normalized[raw_key] = canon
        if set(normalized.values()) != {"PHISHING", "LEGITIMATE"}:
            raise ValueError("Il mapping deve includere PHISHING e LEGITIMATE")
        object.__setattr__(self, "label_mapping", MappingProxyType(normalized))

    def normalize_label(self, raw_label: str | int) -> str:
        key = str(raw_label).strip()
        if key not in self.label_mapping:
            raise ValueError(f"Label non riconosciuta dal profilo: {key}")
        return self.label_mapping[key]

    @classmethod
    def from_dict(cls, data: dict) -> "TargetProfile":
        output = data["output"]
        explainability = data.get("explainability") or {}
        return cls(
            target_id=data["target_id"],
            access_mode=data["access_mode"],
            language=data["language"],
            family=data.get("family", "UNKNOWN"),
            architecture=data.get("architecture"),
            output_type=output.get("type", "CLASSIFICATION"),
            confidence_available=output.get("confidence_available", False),
            label_mapping=output["labels"],
            explainability_available=explainability.get("available", False),
            explainability_method=explainability.get("method"),
        )

    def to_dict(self) -> dict:
        return {
            "target_id": self.target_id,
            "family": self.family,
            "architecture": self.architecture,
            "access_mode": self.access_mode,
            "language": self.language,
            "output": {
                "type": self.output_type,
                "confidence_available": self.confidence_available,
                "labels": dict(self.label_mapping),
            },
            "explainability": {
                "available": self.explainability_available,
                "method": self.explainability_method,
            },
        }
