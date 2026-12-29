"""Demo sintetica end-to-end: LinUCB + catalogo + executor fittizio.

NON importa modelli di phishing e NON usa il loro punteggio come reward.
Per provare TextFlint reale, omettere il parametro backend nell'esecutore.
"""

from pathlib import Path
import numpy as np

from model.linucb_policy import LinUCBPolicy
from model.textflint_adapter import TextFlintSequenceExecutor
from objects.context_vector import ContextVector

ROOT = Path(__file__).resolve().parent


def fake_transform(name: str, text: str) -> str | None:
    """Simula una trasformazione in maniera deterministica: NON e' TextFlint."""
    if name == "Punctuation":
        return None  # Simula una trasformazione non applicabile.
    return text + f" [{name}]"


def quality_reward(result) -> float:
    """Reward SOLO dimostrativo: successo dei passi, penalita' per la lunghezza.

    Non costituisce una vera misura di similarita' o plausibilita'.
    Lo Step 08 sostituira' questa funzione con valutatori di qualita'.
    """
    if result.status == "ERROR":
        return 0.0
    steps = result.attempted_count
    success = result.applied_count / steps
    cost = steps / 6
    return round(max(0.0, success - 0.2 * cost), 3)


def main():
    executor = TextFlintSequenceExecutor(
        ROOT / "data/configs/textflint_actions.json",
        ROOT / "data/configs/textflint_sequences.json",
        backend=fake_transform,
    )

    # 7 feature illustrative: sei valori normalizzati + bias fisso.
    context = ContextVector(
        values=np.array([0.3, -0.2, 0.1, 0.0, 0.02, 0.04, 1.0]),
        feature_names=(
            "subject_length", "body_length", "word_count", "url_count",
            "digit_ratio", "special_char_ratio", "bias"
        ),
        schema_version="context_v3",
        action_ids=executor.sequence_ids,
    )
    policy = LinUCBPolicy(action_ids=executor.sequence_ids, dimension=7, alpha=2.5)

    # Ogni tentativo parte dallo stesso testo benigno, quindi x non cambia.
    original = "The community library will host an open reading workshop on Monday."
    print("\nTRAINING FITTIZIO: contesto costante, aggiornamento di LinUCB")
    for iteration in range(1, 16):
        action = policy.select_action(context)
        result = executor.execute(action, original)
        reward = quality_reward(result)
        policy.update(context, action, reward)
        print(
            f"{iteration:02d} | {action} | applicate {result.applied_count}/"
            f"{result.attempted_count} | status={result.status} | reward={reward:.3f}"
        )

    policy.freeze()
    print("\nFROZEN POLICY (esplorazione disattivata):", policy.select_action(context))
    print("Conteggi aggiornamenti:", policy.update_counts)
    print("Nota: backend e reward sono fittizi, non risultati di TextFlint reale.")


if __name__ == "__main__":
    main()
