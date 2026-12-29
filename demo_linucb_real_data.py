"""Demo su Nazario reale: ContextBuilder + LinUCB + TextFlint.

Training *dimostrativo* basato sulla qualità superficiale del testo, NON sulle
predizioni dei classificatori. Ogni tentativo parte dall'e-mail originale.

Esempio:
    python demo_linucb_real_data.py --emails 10 --attempts 2

Richiede TextFlint funzionante nell'ambiente locale. NON usa backend fittizi.
"""

from __future__ import annotations

import argparse
import csv
import json
from difflib import SequenceMatcher
from pathlib import Path

from model.context_builder import ContextBuilder
from model.email_feature_extractor import EmailFeatureExtractor
from model.linucb_policy import LinUCBPolicy
from model.textflint_adapter import TextFlintSequenceExecutor
from objects.email_sample import EmailSample

ROOT = Path(__file__).resolve().parent


def load_nazario(path: Path, limit: int) -> list[EmailSample]:
    """1. Carica i record reali nel formato del repository, senza inventare dati."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Il dataset deve essere una lista JSON di e-mail")
    samples = []
    for row in data:
        if not isinstance(row, dict):
            continue
        subject, body = row.get("subject", ""), row.get("body", "")
        if not isinstance(subject, str) or not isinstance(body, str):
            continue
        if not (subject.strip() or body.strip()):
            continue
        samples.append(EmailSample(
            email_id=str(row["email_id"]), subject=subject, body=body,
            label="PHISHING" if str(row.get("label", "1")) in ("1", "PHISHING") else "LEGITIMATE",
        ))
        if len(samples) == limit:
            break
    if not samples:
        raise ValueError("Nessun record valido presente nel dataset")
    return samples


def demo_quality_reward(original: str, transformed: str, applied: int, total: int, status: str) -> float:
    """2. Proxy dimostrativo: validità + somiglianza lessicale - costo.

    NON misura plausibilità o similarità semantica; lo Step 08 userà
    valutatori dedicati. NON usa la risposta del detector.
    """
    if status != "ACCEPTED" or applied == 0:
        return 0.0
    similarity = SequenceMatcher(None, original, transformed, autojunk=False).ratio()
    cost_penalty = 0.10 * (total / 6.0)
    return round(max(0.0, min(1.0, similarity - cost_penalty)), 5)


def run(root: Path, emails: int, attempts: int, alpha: float, output: Path,
        executor: TextFlintSequenceExecutor | None = None):
    """3. Una decisione = una sequenza completa; x è fisso per e-mail."""
    data_path = root / "data/processed/train.json"
    stats_path = root / "data/configs/email_feature_stats.json"
    samples = load_nazario(data_path, emails)

    # Il normalizzatore è quello appreso sul training, non viene ricalibrato.
    extractor = EmailFeatureExtractor()
    extractor.load(stats_path)

    if executor is None:
        # Backend reale: nessun parametro backend=fake_transform.
        executor = TextFlintSequenceExecutor(
            root / "data/configs/textflint_actions.json",
            root / "data/configs/textflint_sequences.json",
        )

    builder = ContextBuilder(extractor, executor.sequence_ids)
    policy = LinUCBPolicy(action_ids=executor.sequence_ids, dimension=7, alpha=alpha)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for sample in samples:
        context = builder.build(sample)  # Contesto della baseline: non cambia nei tentativi.
        original_text = f"{sample.subject}\n\n{sample.body}".strip()
        already_tested = set()
        for trial in range(1, min(attempts, len(executor.sequence_ids)) + 1):
            # Impediamo la ripetizione della stessa sequenza sulla stessa e-mail.
            # La scelta UCB resta contestuale, ma limitata ai bracci non ancora provati.
            scores = policy.score_actions(context)
            action = max((a for a in executor.sequence_ids if a not in already_tested),
                         key=lambda a: scores[a])
            already_tested.add(action)

            result = executor.execute(action, original_text)
            reward = demo_quality_reward(original_text, result.transformed_text,
                                         result.applied_count, result.attempted_count,
                                         result.status)
            policy.update(context, action, reward)
            errors = "; ".join(s.error or "" for s in result.steps if s.status == "ERROR")
            rows.append({
                "email_id": sample.email_id, "trial": trial, "sequence": action,
                "status": result.status, "applied": result.applied_count,
                "attempted": result.attempted_count, "reward_proxy": reward,
                "original_chars": len(original_text),
                "transformed_chars": len(result.transformed_text),
                "error": errors[:400],
            })
            print(f"{sample.email_id} | {trial} | {action} | {result.status} | "
                  f"{result.applied_count}/{result.attempted_count} | proxy={reward:.3f}")

    # Audit senza esportare i corpi delle e-mail potenzialmente sensibili.
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    policy.save(output.with_suffix(".model.json"))
    print(f"\nRiepilogo: {output}")
    print(f"Modello dimostrativo: {output.with_suffix('.model.json')}")
    print("Attenzione: reward proxy lessicale, non misura robustezza del detector.")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Demo LinUCB + TextFlint reale su Nazario")
    parser.add_argument("--emails", type=int, default=10)
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=Path("data/results/linucb_textflint_real_demo.csv"))
    args = parser.parse_args()
    if args.emails < 1 or args.attempts < 1:
        parser.error("--emails e --attempts devono essere maggiori di zero")
    try:
        run(ROOT, args.emails, args.attempts, args.alpha, ROOT / args.output)
    except (ImportError, RuntimeError) as exc:
        raise SystemExit(f"Ambiente TextFlint non pronto: {exc}") from exc


if __name__ == "__main__":
    main()
