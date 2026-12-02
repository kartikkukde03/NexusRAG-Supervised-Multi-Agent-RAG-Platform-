"""
src/guardrails/access_guardrails.py

Backward compatibility module re-exporting AccessControlGuardrail and NeMoGuardrailService.
"""

from config.guardrails.actions import RBACManager
from src.guardrails.nemo_guardrail import AccessControlGuardrail, NeMoGuardrailService

if not hasattr(AccessControlGuardrail, "get_document_record"):
    AccessControlGuardrail.get_document_record = classmethod(lambda cls, fn: RBACManager.get_document_record(fn))

if not hasattr(NeMoGuardrailService, "get_document_record"):
    NeMoGuardrailService.get_document_record = classmethod(lambda cls, fn: RBACManager.get_document_record(fn))

__all__ = [
    "AccessControlGuardrail",
    "NeMoGuardrailService",
]

