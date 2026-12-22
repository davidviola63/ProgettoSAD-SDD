
"""Gestione dello storico dei tentativi di un singolo episodio."""

import json
from math import isclose
from pathlib import Path

from objects.attack_record import AttackRecord
from objects.history_summary import HistorySummary


class AttackHistoryManager:
    def __init__(
        self,
        episode_id: str,
        email_id: str,
        target_id: str,
        action_ids: tuple[str, ...],
    ):
        for name, value in (
            ("episode_id", episode_id),
            ("email_id", email_id),
            ("target_id", target_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} non valido")

        actions = tuple(action_ids)

        if (
            len(actions) != 8
            or len(set(actions)) != 8
            or any(
                not isinstance(a, str) or not a.strip()
                for a in actions
            )
        ):
            raise ValueError("Sono richiesti 8 action_ids univoci")

        self.episode_id = episode_id
        self.email_id = email_id
        self.target_id = target_id
        self.action_ids = actions

        self._records: list[AttackRecord] = []

    def add_record(self, record: AttackRecord) -> None:
        """Registra un tentativo dopo averne verificato la coerenza."""

        if not isinstance(record, AttackRecord):
            raise TypeError("Il record deve essere un AttackRecord")

        if (
            record.episode_id != self.episode_id
            or record.email_id != self.email_id
            or record.target_id != self.target_id
        ):
            raise ValueError("Il record appartiene a un altro episodio")

        if record.action not in self.action_ids:
            raise ValueError(f"Azione non prevista: {record.action}")

        expected_iteration = len(self._records) + 1

        if record.iteration != expected_iteration:
            raise ValueError(
                f"Iterazione attesa: {expected_iteration}"
            )

        expected_cost = (
            self.cumulative_cost + record.transformation_cost
        )

        if not isclose(
            record.cumulative_cost,
            expected_cost,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError("Costo cumulativo incoerente")

        self._records.append(record)

    @property
    def attempt_count(self) -> int:
        return len(self._records)

    @property
    def cumulative_cost(self) -> float:
        return sum(
            record.transformation_cost
            for record in self._records
        )

    @property
    def total_queries(self) -> int:
        return sum(record.query_cost for record in self._records)

    def get_records(self) -> tuple[AttackRecord, ...]:
        """Restituisce i record in ordine cronologico."""
        return tuple(self._records)

    def get_last_record(self) -> AttackRecord | None:
        """Restituisce l'ultimo tentativo, se presente."""
        return self._records[-1] if self._records else None

    def get_summary(self) -> HistorySummary:
        """Calcola le statistiche dello storico corrente."""
        return HistorySummary.from_records(
            self._records,
            self.action_ids,
        )

    def to_dict(self) -> dict:
        """Esporta lo storico come dizionario serializzabile."""
        return {
            "episode_id": self.episode_id,
            "email_id": self.email_id,
            "target_id": self.target_id,
            "action_ids": list(self.action_ids),
            "attempt_count": self.attempt_count,
            "cumulative_cost": self.cumulative_cost,
            "total_queries": self.total_queries,
            "summary": self.get_summary().to_dict(),
            "records": [
                record.to_dict()
                for record in self._records
            ],
        }

    def save(self, path: str | Path) -> None:
        """Salva lo storico completo in un file JSON."""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)

        output.write_text(
            json.dumps(
                self.to_dict(),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
