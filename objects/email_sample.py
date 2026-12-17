
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EmailSample:
    """E-mail originale con etichetta reale, indipendente dalle predizioni."""

    email_id: str
    subject: str
    body: str
    label: str = "PHISHING"

    def __post_init__(self) -> None:
        if not isinstance(self.email_id, str) or not self.email_id.strip():
            raise ValueError("email_id deve essere una stringa non vuota")

        if not isinstance(self.subject, str):
            raise ValueError("subject deve essere una stringa")

        if not isinstance(self.body, str):
            raise ValueError("body deve essere una stringa")

        if not self.subject.strip() and not self.body.strip():
            raise ValueError(
                "Almeno uno tra subject e body deve contenere testo"
            )

        if not isinstance(self.label, str):
            raise TypeError("label deve essere una stringa")

        label = self.label.strip().upper()

        if label not in {"PHISHING", "LEGITIMATE"}:
            raise ValueError("label deve essere PHISHING o LEGITIMATE")

        object.__setattr__(self, "email_id", self.email_id.strip())
        object.__setattr__(self, "label", label)

    @classmethod
    def from_dict(cls, data: dict) -> "EmailSample":
        return cls(
            email_id=data["email_id"],
            subject=data.get("subject", ""),
            body=data["body"],
            label=data.get("label", "PHISHING"),
        )

    def to_dict(self) -> dict:
        return {
            "email_id": self.email_id,
            "subject": self.subject,
            "body": self.body,
            "label": self.label,
        }
