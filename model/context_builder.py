"""Step 04 - Contesto fisso per la selezione di sequenze con LinUCB.

Ogni tentativo indipendente utilizza le feature dell'e-mail ORIGINALE.
Il contesto non include predizioni del detector, storico o costi.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from model.email_feature_extractor import EmailFeatureExtractor
from objects.context_vector import ContextVector
from objects.email_attack_state import EmailAttackState
from objects.email_sample import EmailSample


class ContextBuilder:
    """Produce 7 feature: 6 caratteristiche testuali normalizzate e 1 bias."""

    SCHEMA_VERSION = "context_v3"
    FEATURE_NAMES = (*EmailFeatureExtractor.FEATURE_NAMES, "bias")

    def __init__(
        self,
        extractor: EmailFeatureExtractor,
        action_ids: Sequence[str],
    ) -> None:
        if not isinstance(extractor, EmailFeatureExtractor):
            raise TypeError("extractor deve essere un EmailFeatureExtractor")

        actions = tuple(action_ids)
        if (
            not actions
            or any(not isinstance(action, str) or not action.strip() for action in actions)
            or len(set(actions)) != len(actions)
        ):
            raise ValueError("Occorre almeno un action_id, con identificativi univoci e non vuoti")

        self.extractor = extractor
        self.action_ids = actions
        self.feature_names = self.FEATURE_NAMES

    def build(self, email: EmailSample | EmailAttackState) -> ContextVector:
        """Costruisce il contesto dall'originale, indipendentemente dal tentativo.

        Se riceve un EmailAttackState, usa state.original e non il testo
        corrente: in questo modo i tentativi sulla stessa e-mail condividono x.
        """
        if isinstance(email, EmailAttackState):
            original = email.original
        elif isinstance(email, EmailSample):
            original = email
        else:
            raise TypeError("email deve essere EmailSample o EmailAttackState")

        extracted = self.extractor.extract(original)
        if tuple(extracted) != tuple(EmailFeatureExtractor.FEATURE_NAMES):
            raise ValueError("Schema dell'EmailFeatureExtractor incompatibile")

        values = np.asarray(
            [
                *(float(extracted[name]) for name in
                EmailFeatureExtractor.FEATURE_NAMES),
                1.0
            ],
            dtype=np.float64,
        )

        return ContextVector(
            values=values,
            feature_names=self.feature_names,
            raw_features={"email_id": original.email_id, "email": dict(extracted)},
            schema_version=self.SCHEMA_VERSION,
            action_ids=self.action_ids,
        )
