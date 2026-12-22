
"""Riepilogo delle trasformazioni eseguite in un episodio."""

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
        records: list[AttackRecord],
        action_ids: tuple[str, ...],
    ) -> "HistorySummary":
        """Calcola le statistiche sui tentativi dell'episodio."""

        if len(action_ids) != 8 or len(set(action_ids)) != 8:
            raise ValueError("Sono richiesti 8 action_ids univoci")

        if any(not isinstance(a, str) or not a.strip()
               for a in action_ids):
            raise ValueError("Identificativo azione non valido")

        if any(not isinstance(r, AttackRecord) for r in records):
            raise TypeError("Lo storico deve contenere AttackRecord")

        counts = {action: 0 for action in action_ids}

        for record in records:
            if record.action not in counts:
                raise ValueError(
                    f"Azione sconosciuta: {record.action}"
                )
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
            r.semantic_similarity
            for r in records
            if r.semantic_similarity is not None
        ]

        plausibilities = [
            r.plausibility_score
            for r in records
            if r.plausibility_score is not None
        ]

        accepted = sum(
            r.status == "ACCEPTED" for r in records
        )

        return cls(
            attempt_count=len(records),
            action_counts=tuple(counts.items()),
            mean_similarity=(
                mean(similarities) if similarities else None
            ),
            mean_plausibility=(
                mean(plausibilities) if plausibilities else None
            ),
            mean_cost=mean(
                r.transformation_cost for r in records
            ),
            valid_rate=accepted / len(records),
        )

    def to_dict(self) -> dict:
        """Restituisce un riepilogo serializzabile."""
        return {
            "attempt_count": self.attempt_count,
            "action_counts": dict(self.action_counts),
            "mean_similarity": self.mean_similarity,
            "mean_plausibility": self.mean_plausibility,
            "mean_cost": self.mean_cost,
            "valid_rate": self.valid_rate,
        }

    def to_context_dict(self) -> dict:
        """Restituisce le statistiche per ContextBuilder."""
        return self.to_dict()
