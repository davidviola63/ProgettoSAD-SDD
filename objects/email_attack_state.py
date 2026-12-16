"""Stato corrente dell'e-mail, distinto dal campione originale immutabile."""
from dataclasses import dataclass
from math import isfinite
from .email_sample import EmailSample


@dataclass(frozen=True, slots=True)
class EmailAttackState:
    original: EmailSample
    current_subject: str
    current_body: str
    applied_actions: tuple[str, ...] = ()
    iteration: int = 0
    cumulative_transformation_cost: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.original, EmailSample):
            raise TypeError("original deve essere un EmailSample")
        if not isinstance(self.current_subject, str) or not isinstance(self.current_body, str) or not self.current_body.strip():
            raise ValueError("Il testo corrente deve avere subject e body validi")
        if type(self.iteration) is not int or self.iteration < 0:
            raise ValueError("iteration deve essere un intero non negativo")
        if not isinstance(self.applied_actions, tuple) or any(not isinstance(a, str) or not a.strip() for a in self.applied_actions):
            raise ValueError("applied_actions deve essere una tupla di azioni valide")
        if len(self.applied_actions) != self.iteration:
            raise ValueError("iteration deve coincidere con il numero di azioni applicate")
        cost = self.cumulative_transformation_cost
        if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not isfinite(cost) or cost < 0:
            raise ValueError("cumulative_transformation_cost non valido")

    @classmethod
    def from_sample(cls, email: EmailSample) -> "EmailAttackState":
        return cls(original=email, current_subject=email.subject, current_body=email.body)

    def advance(self, action: str, new_subject: str, new_body: str, transformation_cost: float) -> "EmailAttackState":
        if not isinstance(action, str) or not action.strip():
            raise ValueError("action non valida")
        if isinstance(transformation_cost, bool) or not isinstance(transformation_cost, (int, float)) or not isfinite(transformation_cost) or transformation_cost < 0:
            raise ValueError("transformation_cost non valido")
        return EmailAttackState(
            original=self.original, current_subject=new_subject, current_body=new_body,
            applied_actions=self.applied_actions + (action.strip(),),
            iteration=self.iteration + 1,
            cumulative_transformation_cost=self.cumulative_transformation_cost + transformation_cost,
        )

    def to_dict(self) -> dict:
        return {
            "email_id": self.original.email_id,
            "current_subject": self.current_subject,
            "current_body": self.current_body,
            "applied_actions": list(self.applied_actions),
            "iteration": self.iteration,
            "cumulative_transformation_cost": self.cumulative_transformation_cost,
        }
