"""Step 05 - Gestione dello storico di sequenze di trasformazioni per episodio.

Ogni record rappresenta un tentativo di una sequenza (SEQ01, SEQ02, ...),
non una singola trasformazione elementare. Lo storico non e' un input
necessario del ContextBuilder a contesto fisso.
"""

import json
from math import isclose
from pathlib import Path
from collections.abc import Sequence

from objects.attack_record import AttackRecord
from objects.history_summary import HistorySummary


class AttackHistoryManager:
    def __init__(
        self,
        episode_id: str,
        email_id: str,
        target_id: str,
        action_ids: Sequence[str],
    ) -> None:
        for name, value in (
            ("episode_id", episode_id),
            ("email_id", email_id),
            ("target_id", target_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} non valido")

        actions = tuple(action_ids)
        if (
            not actions
            or any(not isinstance(a, str) or not a.strip() for a in actions)
            or len(set(actions)) != len(actions)
        ):
            raise ValueError("Occorre almeno un action_id univoco e non vuoto")

        self.episode_id = episode_id
        self.email_id = email_id
        self.target_id = target_id
        self.action_ids = actions
        self._records: list[AttackRecord] = []

    def add_record(self, record: AttackRecord) -> None:
        """Registra un tentativo, verificando episodio, azione, ordine e costi."""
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
            raise ValueError(f"Iterazione attesa: {expected_iteration}")

        expected_cost = self.cumulative_cost + record.transformation_cost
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
        return sum(record.transformation_cost for record in self._records)

    @property
    def total_queries(self) -> int:
        return sum(record.query_cost for record in self._records)

    def get_records(self) -> tuple[AttackRecord, ...]:
        return tuple(self._records)

    def get_last_record(self) -> AttackRecord | None:
        return self._records[-1] if self._records else None

    def get_summary(self) -> HistorySummary:
        return HistorySummary.from_records(self._records, self.action_ids)

    def to_dict(self) -> dict:
        return {
            "episode_id": self.episode_id,
            "email_id": self.email_id,
            "target_id": self.target_id,
            "action_ids": list(self.action_ids),
            "attempt_count": self.attempt_count,
            "cumulative_cost": self.cumulative_cost,
            "total_queries": self.total_queries,
            "summary": self.get_summary().to_dict(),
            "records": [record.to_dict() for record in self._records],
        }

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
