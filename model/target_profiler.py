"""Step 03 - Profilazione statica; nessuna dipendenza dal provider del modello."""
import json
from pathlib import Path

from objects.target_profile import TargetProfile


class TargetProfiler:
    """Valida un file JSON e costruisce il TargetProfile immutabile esistente."""

    @staticmethod
    def from_json(path: str | Path) -> TargetProfile:
        with Path(path).open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError("Il JSON del target deve contenere un oggetto")
        return TargetProfile.from_dict(data)
