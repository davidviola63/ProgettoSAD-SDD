"""
Mostra dati sui token
Aiuta a capire il valore ottimale di token da impostare per il tokenizer, mostra media mediana e massimo dei valori di token
per i dataset generati a partire da nazario, token relativi a subject e body che verranno somministrati al modello detector Modernbert per effettuareùl'analisi baseline
e il pretraining del modello attaccante. Bisognerà considerare chee le trasformazioni non devono far sforare il numero di token
"""
import csv
import json
from pathlib import Path
from statistics import mean, median, quantiles

from transformers import AutoTokenizer

# Tokenizer utilizzato nella baseline ModernBERT
MODEL_ID = "rudycaz/modernbert-phish-detector"
LIMITS = [512, 1024, 2048, 4096, 8192]

try:
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, subfolder="pytorch"
    )
except OSError:
    tokenizer = AutoTokenizer.from_pretrained(
        "answerdotai/ModernBERT-base"
    )


def analyze(path):
    # Legge il dataset già ripulito.
    with open(path, encoding="utf-8") as file:
        emails = json.load(file)

    results = []

    for email in emails:
        # Stesso formato della baseline.
        text = (
            f"Subject: {email['subject']}\n\n"
            f"Body:\n{email['body']}"
        )

        # Conta i token senza tagliare il testo.
        tokens = tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False,
            verbose=False
        )

        results.append({
            "email_id": email["email_id"],
            "dataset": Path(path).stem,
            "token_count": len(tokens)
        })

    lengths = [row["token_count"] for row in results]

    print(f"\nDataset: {path}")
    print(f"Email: {len(lengths)}")
    print(f"Media: {mean(lengths):.1f}")
    print(f"Mediana: {median(lengths):.1f}")
    print(f"Massimo: {max(lengths)}")

    q1, _, q3 = quantiles(lengths, n=4)
    print(f"Q1: {q1:.1f} | Q3: {q3:.1f}")

    return results


# Analizza entrambi gli insiemi.
results = (
    analyze("data/processed/train.json")
    + analyze("data/processed/test.json")
)

# Valuta la copertura sull'intero dataset.
lengths = [row["token_count"] for row in results]
total = len(lengths)

print("\nCOPERTURA COMPLESSIVA")

recommended = None

for limit in LIMITS:
    covered = sum(n <= limit for n in lengths)
    coverage = covered / total * 100

    print(f"{limit:5d} token: {coverage:.2f}%")

    if coverage == 100 and recommended is None:
        recommended = limit

print(f"\nLimite consigliato: {recommended}")

# Esporta i dati per l'analisi statistica.
output = Path("data/results/token_lengths.csv")
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"Risultati salvati in: {output}")
