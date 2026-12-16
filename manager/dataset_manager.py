"""Step 02 - Solo suddivisione riproducibile di un corpus phishing validato.

Accetta CSV, JSON (array di record) o JSONL; richiede sender, subject,
body, label e accetta gli altri campi senza modificarli. L'originale resta intatto.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path


# Aumenta il limite di dimensione dei campi CSV a 10 MiB.
csv.field_size_limit(10 * 1024 * 1024)

REQUIRED = {"sender", "subject", "body", "label"}


def load_records(path: Path) -> list[dict]:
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
        raise ValueError("Formato non supportato: usare .csv, .json o .jsonl")
    if not isinstance(records, list) or not records:
        raise ValueError("Il dataset deve contenere almeno un record")
    for i, record in enumerate(records, start=1):
        if not isinstance(record, dict) or not REQUIRED <= record.keys():
            raise ValueError(f"Record {i}: colonne richieste: {sorted(REQUIRED)}")
        if str(record["label"]).strip() not in {"1", "1.0"} or isinstance(record["label"], bool):
            raise ValueError(f"Record {i}: label non phishing (atteso 1)")
    return records


def split_records(records: list[dict], train_ratio: float = 0.8, seed: int = 12):
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio deve essere tra 0 e 1, estremi esclusi")
    if len(records) < 2:
        raise ValueError("Servono almeno 2 record per lo split")
    indices = list(range(len(records)))
    random.Random(seed).shuffle(indices)
    n_train = max(1, min(len(records) - 1, int(len(records) * train_ratio)))
    # Copia ogni record e aggiunge ID stabile basato sulla posizione originale.
    def with_id(i):
        return {"email_id": f"E{i+1:06d}", **records[i]}
    return [with_id(i) for i in indices[:n_train]], [with_id(i) for i in indices[n_train:]]


def save_split(input_path: str | Path, output_dir: str | Path, train_ratio: float = 0.8, seed: int = 12):
    input_path, output_dir = Path(input_path), Path(output_dir)
    records = load_records(input_path)
    train, test = split_records(records, train_ratio, seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    # JSON mantiene i tipi e tutte le colonne originali senza perdita.
    for name, items in (("train.json", train), ("test.json", test)):
        (output_dir / name).write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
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
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split 80/20 riproducibile, solo email phishing")
    parser.add_argument("--input", required=True, help="File sorgente .csv/.json/.jsonl")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = save_split(args.input, args.output, args.ratio, args.seed)
    print(f"Split creato: {manifest['train_count']} train, {manifest['test_count']} test (seed={args.seed})")
