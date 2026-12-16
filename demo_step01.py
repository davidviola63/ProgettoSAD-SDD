"""Esecuzione: python demo_step01.py, dalla radice del pacchetto."""
import json
import numpy as np
from pathlib import Path
from objects import EmailSample, TargetProfile, TargetPrediction, ContextVector, EmailAttackState, AttackRecord

profile = TargetProfile.from_dict(json.loads(Path("data/configs/example_target.json").read_text(encoding="utf-8")))
email = EmailSample("E001", "Synthetic example", "Synthetic message for a controlled robustness test", "PHISHING")
state = EmailAttackState.from_sample(email)
baseline = TargetPrediction.from_raw(profile, "LABEL_1", .94, .06)
next_state = state.advance("syntax", "Synthetic example", "Synthetic message for a robustness evaluation", .10)
after = TargetPrediction.from_raw(profile, "LABEL_1", .81, .19)
context = ContextVector(np.array([.6, .94, 1.0, 0.0]),
                        ("normalized_length", "phishing_score", "is_bert", "history_available"),
                        {"language": "en", "queries_used": None})
record = AttackRecord("run1", email.email_id, profile.target_id, 1, "syntax",
                      state.current_body, next_state.current_body,
                      baseline, after, .12, .98, .93, .10, 1, .10, True, False)
print(json.dumps({"profile": profile.to_dict(), "email": email.to_dict(),
                  "current_state": next_state.to_dict(), "context": context.to_dict(),
                  "record": record.to_dict()}, indent=2, ensure_ascii=False))
