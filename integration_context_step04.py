"""Smoke test Step 04: integrazione Nazario -> baseline ModernBERT -> ContextVector.

Eseguire dalla root del progetto:
    python integration_context_step04.py

Usa una predizione ModernBERT gia' calcolata nel CSV baseline:
NON carica il modello e NON esegue nuove inferenze.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

from model.email_feature_extractor import EmailFeatureExtractor
from model.context_builder import ContextBuilder
from objects.email_sample import EmailSample
from objects.email_attack_state import EmailAttackState
from objects.target_prediction import TargetPrediction

TRAIN_PATH = Path("data/processed/train.json")
BASELINE_PATH = Path("data/results/baseline_modernbert_train.csv")
STATS_PATH = Path("data/configs/email_feature_stats.json")
ACTION_CATALOG_PATH = Path("data/configs/textflint_actions.json")
OUTPUT_PATH = Path("data/results/context_integration_smoke.json")

# Ordine stabilito nella fase 04; deve rimanere invariato in training e test.
EXPECTED_ACTIONS = tuple(f"UT{i:02d}" for i in range(1, 9))


def read_first_matching_pair():
    records = json.loads(TRAIN_PATH.read_text(encoding="utf-8"))
    by_id = {str(r["email_id"]): r for r in records}
    with BASELINE_PATH.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["email_id"] in by_id:
                return by_id[row["email_id"]], row
    raise ValueError("Nessuna email_id in comune fra training e baseline.")


def read_action_ids():
    if not ACTION_CATALOG_PATH.is_file():
        # Il catalogo puo' non essere ancora salvato localmente.
        print("NOTA: catalogo TextFlint assente; uso gli 8 ID concordati.")
        return EXPECTED_ACTIONS
    catalog = json.loads(ACTION_CATALOG_PATH.read_text(encoding="utf-8"))
    actions = tuple(catalog["action_ids"])
    if actions != EXPECTED_ACTIONS:
        raise ValueError(f"Ordine action_ids inatteso: {actions}")
    return actions


def main():
    for path in (TRAIN_PATH, BASELINE_PATH, STATS_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"File mancante: {path}")

    raw_email, raw_prediction = read_first_matching_pair()
    email = EmailSample(
        email_id=str(raw_email["email_id"]),
        subject=str(raw_email.get("subject") or ""),
        body=str(raw_email.get("body") or ""),
        label="PHISHING",
    )
    state = EmailAttackState.from_sample(email)

    prediction = TargetPrediction(
        target_id="modernbert_phish_detector",
        label=raw_prediction["predicted_label"],
        raw_label=raw_prediction["raw_label"],
        phishing_score=float(raw_prediction["phishing_score"]),
        legitimate_score=float(raw_prediction["legitimate_score"]),
    )

    extractor = EmailFeatureExtractor()
    extractor.load(STATS_PATH)  # Solo load: non rifacciamo fit sul test.
    actions = read_action_ids()
    builder = ContextBuilder(
        extractor,
        action_ids=actions,
        max_iterations=5,
        max_queries=10,
    )

    # Il CSV baseline fornisce la predizione gia' disponibile: una query
    # al detector e' stata effettuata per ottenerla.
    context = builder.build(
        state=state,
        prediction=prediction,
        query_count=1,
        history_summary=None,
    )

    assert context.dimension == 25
    assert context.action_ids == actions
    assert tuple(context.feature_names) == tuple(builder.feature_names)
    assert np.isfinite(context.values).all()
    assert context.values[6] == prediction.phishing_score
    assert context.values[7] == float(prediction.label == "PHISHING")
    assert context.values[8] == 1.0
    assert context.values[9] == 0.0  # Nessuna trasformazione
    assert math.isclose(context.values[10], 0.1)  # 1 query su 10
    np.testing.assert_array_equal(context.values[11:], np.zeros(14))
    assert context.schema_hash
    assert len(context.to_dict()["values"]) == 25

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(context.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("INTEGRAZIONE STEP 04: OK")
    print(f"E-mail: {email.email_id} | target: {prediction.target_id}")
    print(f"Predizione: {prediction.label} | phishing_score: {prediction.phishing_score:.6f}")
    print(f"Dimensione: {context.dimension} | schema: {context.schema_version}")
    print(f"Schema hash: {context.schema_hash}")
    print(f"Prime 6 feature: {dict(zip(context.feature_names[:6], np.round(context.values[:6], 4)))}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
