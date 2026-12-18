"""Context Proposal-QMIL: utility-gated contextual-proposal multiple-instance learning for videos."""

from .losses import utility_gated_loss
from .model import ContextProposalQMIL, build_model

__all__ = ["ContextProposalQMIL", "build_model", "utility_gated_loss"]
