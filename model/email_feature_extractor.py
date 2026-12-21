
"""Step 04 - Estrazione e normalizzazione delle feature testuali."""

import json
import math
import re
from pathlib import Path
from statistics import mean, pstdev

from objects.email_sample import EmailSample
from objects.email_attack_state import EmailAttackState


class EmailFeatureExtractor:

    FEATURE_NAMES = (
        "subject_length",
        "body_length",
        "word_count",
        "url_count",
        "digit_ratio",
        "special_char_ratio",
    )

    # Le prime quattro feature richiedono standardizzazione.
    STANDARDIZED_FEATURES = FEATURE_NAMES[:4]

    URL_PATTERN = re.compile(
        r"https?://[^\s<>\"']+",
        re.IGNORECASE
    )

    def __init__(self):
        # Parametri appresi esclusivamente sul training.
        self.stats = {}

    @staticmethod
    def _get_text(email):
        """Recupera il testo originale o quello modificato."""

        if isinstance(email, EmailAttackState):
            return email.current_subject, email.current_body

        if isinstance(email, EmailSample):
            return email.subject, email.body

        raise TypeError(
            "L'input deve essere EmailSample o EmailAttackState"
        )

    def _raw_features(self, email):
        """Calcola le sei feature prima della normalizzazione."""

        subject, body = self._get_text(email)
        full_text = subject + "\n" + body

        chars = [c for c in full_text if not c.isspace()]
        total = len(chars)

        digits = sum(c.isdigit() for c in chars)
        special = sum(not c.isalnum() for c in chars)

        return {
            "subject_length": len(subject),
            "body_length": len(body),
            "word_count": len(body.split()),
            "url_count": len(self.URL_PATTERN.findall(full_text)),
            "digit_ratio": digits / total if total else 0.0,
            "special_char_ratio": special / total if total else 0.0,
        }

    def fit(self, emails):
        """
        Calcola media e deviazione standard sul training.

        Il fit deve essere effettuato una sola volta,
        prima dell'addestramento di LinUCB.
        """

        raw_data = [
            self._raw_features(email)
            for email in emails
        ]

        if not raw_data:
            raise ValueError("Il training set non può essere vuoto")

        stats = {}

        for name in self.STANDARDIZED_FEATURES:

            # La trasformazione log1p riduce l'effetto
            # delle lunghezze e dei conteggi elevati.
            values = [
                math.log1p(row[name])
                for row in raw_data
            ]

            avg = mean(values)
            std = pstdev(values)

            # Evita la divisione per zero.
            if std == 0:
                std = 1.0

            stats[name] = {
                "mean": avg,
                "std": std,
            }

        self.stats = stats

    def extract(self, email):
        """Restituisce le sei feature normalizzate."""

        if not self.stats:
            raise RuntimeError(
                "Eseguire fit() o load() prima di extract()"
            )

        features = self._raw_features(email)

        for name in self.STANDARDIZED_FEATURES:
            value = math.log1p(features[name])

            avg = self.stats[name]["mean"]
            std = self.stats[name]["std"]

            features[name] = (value - avg) / std

        return features

    def save(self, path):
        """Salva i parametri del training in JSON."""

        if not self.stats:
            raise RuntimeError("Nessun parametro da salvare")

        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)

        output.write_text(
            json.dumps(self.stats, indent=2),
            encoding="utf-8"
        )

    def load(self, path):
        """Carica i parametri senza ricalcolarli."""

        loaded = json.loads(
            Path(path).read_text(encoding="utf-8")
        )

        if set(loaded) != set(self.STANDARDIZED_FEATURES):
            raise ValueError(
                "Schema delle feature non compatibile"
            )

        for name in self.STANDARDIZED_FEATURES:
            item = loaded[name]
            avg = item["mean"]
            std = item["std"]
            if (
                type(avg) not in (int, float)
                or type(std) not in (int, float)
                or not math.isfinite(avg)
                or not math.isfinite(std)
                or std <= 0
            ):
                raise ValueError(
                    f"Parametri non validi per {name}"
                )

        self.stats = loaded
