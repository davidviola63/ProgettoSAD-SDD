
"""Configurazione condivisa degli esperimenti."""

from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    experiment_name: str
    split_seed: int
    train_ratio: float
    max_iterations_per_email: int
    max_queries_per_email: int
    min_semantic_similarity: float
    linucb_alpha: float

    def __post_init__(self):
        """Verifica la validità dei parametri."""

        if not isinstance(self.experiment_name, str) or not self.experiment_name.strip():
            raise ValueError("Nome esperimento non valido")

        if type(self.split_seed) is not int or self.split_seed < 0:
            raise ValueError("Il seed deve essere un intero non negativo")

        for name in ("max_iterations_per_email", "max_queries_per_email"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} deve essere un intero positivo")

        for name in ("train_ratio", "min_semantic_similarity", "linucb_alpha"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} deve essere un numero finito")

        if not 0 < self.train_ratio < 1:
            raise ValueError("train_ratio deve essere compreso tra 0 e 1")

        if not 0 <= self.min_semantic_similarity <= 1:
            raise ValueError("Similarità semantica fuori dall'intervallo [0,1]")

        if self.linucb_alpha < 0:
            raise ValueError("LinUCB alpha non può essere negativo")

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        """Carica una configurazione dal file JSON."""

        with Path(path).open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError("La configurazione deve essere un oggetto JSON")

        try:
            dataset = data["dataset"]
            attack = data["attack"]
            quality = data["quality"]
            linucb = data["linucb"]

            return cls(
                experiment_name=data["experiment_name"],
                split_seed=dataset["split_seed"],
                train_ratio=dataset["train_ratio"],
                max_iterations_per_email=attack["max_iterations_per_email"],
                max_queries_per_email=attack["max_queries_per_email"],
                min_semantic_similarity=quality["min_semantic_similarity"],
                linucb_alpha=linucb["alpha"],
            )

        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"Configurazione incompleta o non valida: {exc}"
            ) from exc
