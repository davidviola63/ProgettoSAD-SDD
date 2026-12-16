"""Oggetti condivisi del prototipo BERT-like."""
from .email_sample import EmailSample
from .target_profile import TargetProfile
from .target_prediction import TargetPrediction
from .context_vector import ContextVector
from .email_attack_state import EmailAttackState
from .attack_record import AttackRecord

__all__ = ["EmailSample", "TargetProfile", "TargetPrediction", "ContextVector", "EmailAttackState", "AttackRecord"]
