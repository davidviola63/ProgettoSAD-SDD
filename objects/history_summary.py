"""Step 05 - Riepilogo dei tentativi di sequenze in un episodio.

Le azioni sono sequenze predefinite, identificate da ID arbitrari univoci.
Una sequenza intera corrisponde a un tentativo, indipendentemente dal numero
di trasformazioni elementari che contiene.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean

from .attack_record import AttackRecord


@dataclass(frozen=True, slots=True)
class HistorySummary:
    attempt_count: int
    action_counts: tuple[tuple[str, int], ...]
    mean_similarity: float | None
    mean_plausibility: float | None
    mean_cost: float | None
    valid_rate: float | None

    @classmethod
    def from_records(
        cls,
        records: Sequence[AttackRecord],
        action_ids: Sequence[str],
    ) -> "HistorySummary":
        """Calcola le statistiche sui tentativi dell'episodio."""
        actions = tuple(action_ids)
        if (
            not actions
            or any(not isinstance(a, str) or not a.strip() for a in actions)
            or len(set(actions)) != len(actions)
        ):
            raise ValueError("Occorre almeno un action_id univoco e non vuoto")

        if any(not isinstance(record, AttackRecord) for record in records):
            raise TypeError("Lo storico deve contenere AttackRecord")

        counts = {action: 0 for action in actions}
        for record in records:
            if record.action not in counts:
                raise ValueError(f"Azione sconosciuta: {record.action}")
            counts[record.action] += 1

        if not records:
            return cls(
                attempt_count=0,
                action_counts=tuple(counts.items()),
                mean_similarity=None,
                mean_plausibility=None,
                mean_cost=None,
                valid_rate=None,
            )

        similarities = [
            record.semantic_similarity for record in records
            if record.semantic_similarity is not None
        ]
        plausibilities = [
            record.plausibility_score for record in records
            if record.plausibility_score is not None
        ]
        accepted = sum(record.status == "ACCEPTED" for record in records)

        return cls(
            attempt_count=len(records),
            action_counts=tuple(counts.items()),
            mean_similarity=mean(similarities) if similarities else None,
            mean_plausibility=mean(plausibilities) if plausibilities else None,
            mean_cost=mean(record.transformation_cost for record in records),
            valid_rate=accepted / len(records),
        )

    def to_dict(self) -> dict:
        return {
            "attempt_count": self.attempt_count,
            "action_counts": dict(self.action_counts),
            "mean_similarity": self.mean_similarity,
            "mean_plausibility": self.mean_plausibility,
            "mean_cost": self.mean_cost,
            "valid_rate": self.valid_rate,
        }

    def to_context_dict(self) -> dict:
        """Compatibilita' con le vecchie integrazioni; il nuovo contesto non lo usa."""
        return self.to_dict()
