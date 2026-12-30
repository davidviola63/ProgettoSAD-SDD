"""Baseline ModernBERT sul dataset Nazario (Step 03).

COME SI SVOLGE L'ESECUZIONE
1. Lo script legge il file JSON che descrive il detector e verifica il
   significato delle classi (LABEL_0 = LEGITIMATE, LABEL_1 = PHISHING).
2. Carica una sola volta ModernBERT e il tokenizer da Hugging Face.
3. Legge le e-mail di train.json oppure test.json, una alla volta.
4. Per ogni e-mail invia a ModernBERT il subject e il body, raccoglie
   la predizione e gli score e li confronta con la label reale.
5. Salva un CSV con una riga per e-mail e mostra il detection rate.

Con --inspect mostra solo la configurazione del modello, senza caricarne i pesi.
Il programma non modifica i dataset, il modello o la policy LinUCB.
"""

import argparse
import csv
import json
from pathlib import Path

from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from model.target_profiler import TargetProfiler
from model.target_adapter import HuggingFaceBertAdapter
from objects.email_sample import EmailSample

# Checkpoint verificato durante lo Step 03: i pesi sono nella cartella pytorch.
MODEL_ID = "rudycaz/modernbert-phish-detector"
SUBFOLDER = "pytorch"
BASE_TOKENIZER = "answerdotai/ModernBERT-base"
MAX_LENGTH = 8192


def inspect_model():
    """Mostra le informazioni essenziali senza scaricare i pesi."""
    config = AutoConfig.from_pretrained(MODEL_ID, subfolder=SUBFOLDER)
    print(json.dumps({
        "model_type": config.model_type,
        "num_labels": config.num_labels,
        "id2label": config.id2label,
        "max_position_embeddings": getattr(config, "max_position_embeddings", None),
    }, indent=2, ensure_ascii=False))


def load_adapter(target_path: Path, max_length: int):
    """Controlla il mapping e prepara il detector per le predizioni."""
    profile = TargetProfiler.from_json(target_path)
    config = AutoConfig.from_pretrained(MODEL_ID, subfolder=SUBFOLDER)

    if config.num_labels != 2:
        raise ValueError("Il modello deve avere esattamente due classi")

    # Le etichette NON si deducono dagli indici: si leggono dal JSON target.
    normalized = [profile.normalize_label(config.id2label[i]) for i in range(2)]
    if set(normalized) != {"PHISHING", "LEGITIMATE"}:
        raise ValueError("Il mapping delle classi nel JSON non e' valido")
    print(f"Mapping: {config.id2label[0]}={normalized[0]}, "
          f"{config.id2label[1]}={normalized[1]}")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, subfolder=SUBFOLDER
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder=SUBFOLDER)
    except OSError:
        # Il repository puo' non includere il tokenizer del checkpoint.
        tokenizer = AutoTokenizer.from_pretrained(BASE_TOKENIZER)

    # ModernBERT riceve un solo testo, costruito con subject e body.
    def format_email(subject: str, body: str) -> str:
        return f"Subject: {subject}\n\nBody:\n{body}"

    return HuggingFaceBertAdapter(
        profile, model=model, tokenizer=tokenizer,
        max_length=max_length, input_formatter=format_email,
    )


def run_baseline(dataset_path: Path, target_path: Path,
                 output_path: Path, limit: int, max_length: int):
    """Classifica le e-mail e salva le predizioni nel CSV."""
    if limit < 0:
        raise ValueError("--limit deve essere >= 0")

    records = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Il dataset deve essere un array JSON non vuoto")

    adapter = load_adapter(target_path, max_length)
    results = []

    # limit=0 significa esaminare tutte le e-mail.
    selected = records if limit == 0 else records[:limit]
    for row in selected:
        if str(row.get("label", "")).strip() not in {"1", "1.0"}:
            raise ValueError(f"Email {row.get('email_id')}: label diversa da phishing=1")

        email = EmailSample(
            email_id=str(row["email_id"]),
            subject=str(row.get("subject") or ""),
            body=str(row.get("body") or ""),
            label="PHISHING",
        )
        prediction = adapter.predict(email)

        results.append({
            "email_id": email.email_id,
            "true_label": email.label,
            "predicted_label": prediction.label,
            "raw_label": prediction.raw_label,
            "phishing_score": prediction.phishing_score,
            "legitimate_score": prediction.legitimate_score,
            "correct": int(prediction.label == email.label),
        })

    if not results:
        raise ValueError("Nessuna e-mail selezionata")

    # CSV con una riga per e-mail, utile per analisi successive in R.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    recognized = sum(row["correct"] for row in results)
    print(f"Output: {output_path}")
    print(f"Phishing riconosciuti: {recognized}/{len(results)} "
          f"({recognized / len(results):.1%})")


def main():
    parser = argparse.ArgumentParser(description="Baseline ModernBERT su Nazario")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--target", default="data/configs/modernbert_target.json")
    parser.add_argument("--dataset", default="data/processed/test.json")
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=5, help="0 = intero dataset")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    args = parser.parse_args()

    if args.inspect:
        inspect_model()
        return

    if args.max_length <= 0:
        parser.error("--max-length deve essere positivo")
    dataset_path = Path(args.dataset)
    # Nome distinto per train/test, cosi' non si sovrascrivono i risultati.
    output_path = Path(args.output) if args.output else Path(
        f"data/results/baseline_modernbert_{dataset_path.stem}.csv"
    )
    run_baseline(dataset_path, Path(args.target), output_path,
                 args.limit, args.max_length)


if __name__ == "__main__":
    main()
