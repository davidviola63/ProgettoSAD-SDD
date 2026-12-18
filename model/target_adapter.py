"""Step 03 - Interfaccia uniforme e adapter per detector binari Hugging Face.

Il TargetProfiler e gli oggetti condivisi rimangono indipendenti dal provider.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from math import isfinite

from objects.email_sample import EmailSample
from objects.target_prediction import TargetPrediction
from objects.target_profile import TargetProfile


class TargetAdapter(ABC):
    def __init__(self, profile: TargetProfile):
        self.profile = profile

    @abstractmethod
    def predict(self, email: EmailSample) -> TargetPrediction:
        """Restituisce label e score normalizzati, senza modificare l'e-mail."""


def default_input_formatter(subject: str, body: str) -> str:
    """Formato iniziale; sostituire se il detector usa token speciali propri."""
    return f"{subject}\n\n{body}" if subject.strip() else body


def normalize_binary_output(
    profile: TargetProfile,
    probabilities: Sequence[float],
    id2label: Mapping[int | str, str],
) -> TargetPrediction:
    """Converte le probabilità ordinate per ID nelle due classi canoniche.

    Impone un mapping dichiarato e coerente: nessun LABEL_0=LEGITIMATE implicito.
    """
    if len(probabilities) != 2:
        raise ValueError("Il prototipo richiede un classificatore binario con 2 score")
    if not profile.confidence_available:
        raise ValueError("Il profilo deve dichiarare confidence_available=True")

    scores: dict[str, float] = {}
    raw_labels: list[str] = []
    for i, score in enumerate(probabilities):
        if isinstance(score, bool) or not isinstance(score, (float, int)):
            raise ValueError(f"Score non numerico per classe {i}")
        p = float(score)
        if not isfinite(p) or not 0 <= p <= 1:
            raise ValueError(f"Score invalido per classe {i}: {p}")
        raw = id2label.get(i, id2label.get(str(i)))
        if raw is None:
            raise ValueError(f"id2label non contiene la classe {i}")
        raw_label = str(raw)
        canonical = profile.normalize_label(raw_label)
        if canonical in scores:
            raise ValueError("Due output del modello mappati sulla stessa classe")
        scores[canonical] = p
        raw_labels.append(raw_label)

    if set(scores) != {"PHISHING", "LEGITIMATE"}:
        raise ValueError("Il mapping delle classi non è binario e completo")
    predicted_index = max(range(2), key=lambda idx: probabilities[idx])
    return TargetPrediction.from_raw(
        profile=profile,
        raw_label=raw_labels[predicted_index],
        phishing_score=scores["PHISHING"],
        legitimate_score=scores["LEGITIMATE"],
    )


class HuggingFaceBertAdapter(TargetAdapter):
    """Carica un classificatore BERT-like o usa model/tokenizer già istanziati.

    I modelli target rimangono invariati; eseguiamo solo inferenza su CPU.
    """
    def __init__(
        self,
        profile: TargetProfile,
        model_name_or_path: str | None = None,
        *,
        max_length: int = 512,
        input_formatter: Callable[[str, str], str] = default_input_formatter,
        model=None,
        tokenizer=None,
    ):
        super().__init__(profile)
        if profile.output_type != "CLASSIFICATION" or not profile.confidence_available:
            raise ValueError("Questo adapter richiede classificazione binaria con score")
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
            raise ValueError("max_length deve essere un intero positivo")
        if not callable(input_formatter):
            raise TypeError("input_formatter deve essere una funzione")
        if (model is None) != (tokenizer is None):
            raise ValueError("Specificare sia model che tokenizer, oppure nessuno")
        if model is None:
            if not model_name_or_path:
                raise ValueError("Specificare model_name_or_path")
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError as exc:
                raise ImportError("Installare transformers e torch per caricare il target") from exc
            tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
            model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.input_formatter = input_formatter
        self.model.eval()
        config = self.model.config
        if int(config.num_labels) != 2:
            raise ValueError("Il detector deve avere esattamente due classi")
        if not hasattr(config, "id2label"):
            raise ValueError("Configurazione priva di id2label")
        self.id2label = config.id2label
        # Verifica anticipata della coerenza del profilo con le label reali.
        for idx in (0, 1):
            raw = self.id2label.get(idx, self.id2label.get(str(idx)))
            if raw is None:
                raise ValueError(f"Label {idx} assente dal modello")
            self.profile.normalize_label(str(raw))

    def predict_text(self, subject: str, body: str) -> TargetPrediction:
        if not isinstance(subject, str) or not isinstance(body, str):
            raise TypeError("Subject e body devono essere stringhe")
        import torch

        text = self.input_formatter(subject, body)
        encoded = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=self.max_length
        )
        with torch.no_grad():
            outputs = self.model(**encoded)
            probs = torch.softmax(outputs.logits, dim=-1)
        if probs.ndim != 2 or probs.shape != (1, 2):
            raise ValueError("Output atteso: logits di forma [1,2]")
        return normalize_binary_output(self.profile, probs[0].tolist(), self.id2label)

    def predict(self, email: EmailSample) -> TargetPrediction:
        if not isinstance(email, EmailSample):
            raise TypeError("predict richiede un EmailSample")
        return self.predict_text(email.subject, email.body)
