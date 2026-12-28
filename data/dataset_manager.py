
"""Step 02 - Suddivisione riproducibile di un corpus phishing validato.

Accetta CSV, JSON (array di record) o JSONL; richiede sender, subject,
body, label e conserva gli altri campi senza modificarli.
L'originale resta intatto.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from objects.email_sample import EmailSample


# Aumenta il limite di dimensione dei campi CSV a 10 MiB.
csv.field_size_limit(10 * 1024 * 1024)

REQUIRED = {"sender", "subject", "body", "label"}

# Parametri predefiniti per lo split del dataset.
DEFAULT_SEED = 12
DEFAULT_TRAIN_RATIO = 0.8


def load_label_mapping(config_path: str | Path) -> dict[str, str]:
    """Carica e valida il mapping delle label di un dataset."""

    config_path = Path(config_path)

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    mapping = config.get("label_mapping")

    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Mapping delle label mancante o non valido")

    valid_labels = {"PHISHING", "LEGITIMATE"}

    for raw_label, canonical_label in mapping.items():
        if not isinstance(raw_label, str):
            raise ValueError("Le chiavi del mapping devono essere stringhe")

        if canonical_label not in valid_labels:
            raise ValueError(
                f"Label canonica non valida: {canonical_label}"
            )

    return mapping


def to_email_sample(
    record: dict,
    label_mapping: dict[str, str]
) -> EmailSample:
    """Converte un record del dataset in un EmailSample."""

    raw_label = str(record["label"]).strip()

    if raw_label not in label_mapping:
        raise ValueError(f"Label sconosciuta: {raw_label}")

    return EmailSample(
        email_id=record["email_id"],
        subject=record["subject"],
        body=record["body"],
        label=label_mapping[raw_label]
    )


def load_records(path: Path) -> list[dict]:
    """Carica e valida un corpus composto esclusivamente da email phishing."""

    suffix = path.suffix.lower()

    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))

    elif suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            records = json.load(f)

    elif suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

    else:
        raise ValueError(
            "Formato non supportato: usare .csv, .json o .jsonl"
        )

    if not isinstance(records, list) or not records:
        raise ValueError("Il dataset deve contenere almeno un record")

    for i, record in enumerate(records, start=1):
        if not isinstance(record, dict) or not REQUIRED <= record.keys():
            raise ValueError(
                f"Record {i}: colonne richieste: {sorted(REQUIRED)}"
            )

        if (
            str(record["label"]).strip() not in {"1", "1.0"}
            or isinstance(record["label"], bool)
        ):
            raise ValueError(
                f"Record {i}: label non phishing (atteso 1)"
            )

    return records


def split_records(
    records: list[dict],
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    seed: int = DEFAULT_SEED
) -> tuple[list[dict], list[dict]]:
    """Divide i record in training e test usando un seed riproducibile."""

    if not 0 < train_ratio < 1:
        raise ValueError(
            "train_ratio deve essere tra 0 e 1, estremi esclusi"
        )

    if len(records) < 2:
        raise ValueError("Servono almeno 2 record per lo split")

    indices = list(range(len(records)))
    random.Random(seed).shuffle(indices)

    n_train = max(
        1,
        min(len(records) - 1, int(len(records) * train_ratio))
    )

    # Copia ogni record aggiungendo un ID basato sulla posizione originale.
    def with_id(i):
        return {
            "email_id": f"E{i + 1:06d}",
            **records[i]
        }

    train = [with_id(i) for i in indices[:n_train]]
    test = [with_id(i) for i in indices[n_train:]]

    return train, test


def save_split(
    input_path: str | Path,
    output_dir: str | Path,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    seed: int = DEFAULT_SEED
):
    """Genera e salva gli split, insieme al relativo manifest."""

    input_path = Path(input_path)
    output_dir = Path(output_dir)

    records = load_records(input_path)
    train, test = split_records(records, train_ratio, seed)

    # Esclusione delle due email Nazario che superano il limite di 8192 token
    excluded_ids = {"E000001", "E000534"}
    train = [email for email in train if email["email_id"] not in excluded_ids]

    output_dir.mkdir(parents=True, exist_ok=True)

    # JSON conserva i tipi e tutte le colonne originali.
    for name, items in (
        ("train.json", train),
        ("test.json", test)
    ):
        (output_dir / name).write_text(
            json.dumps(items, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    manifest = {
        "source_file": input_path.name,
        "seed": seed,
        "train_ratio": train_ratio,
        "total": len(records),
        "train_count": len(train),
        "test_count": len(test),
        "train_ids": [item["email_id"] for item in train],
        "test_ids": [item["email_id"] for item in test],
    }

    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split 80/20 riproducibile, solo email phishing"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="File sorgente .csv/.json/.jsonl"
    )

    parser.add_argument(
        "--output",
        default="data/processed"
    )

    parser.add_argument(
        "--ratio",
        type=float,
        default=DEFAULT_TRAIN_RATIO
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED
    )

    args = parser.parse_args()

    manifest = save_split(
        args.input,
        args.output,
        args.ratio,
        args.seed
    )

    print(
        f"Split creato: {manifest['train_count']} train, "
        f"{manifest['test_count']} test (seed={args.seed})"
    )
