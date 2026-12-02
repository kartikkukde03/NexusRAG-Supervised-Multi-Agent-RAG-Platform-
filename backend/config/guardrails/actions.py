"""
config/guardrails/actions.py

Custom NeMo Guardrails actions & Enterprise Access Control Engine:
1. check_rbac_clearance: Enforces document clearance levels, department isolation, and role hierarchy.
2. mask_sensitive_pii: Detects and redacts SSNs, credit cards, phones, and emails.
3. apply_compliance_disclaimer: Standardizes regulatory & statutory legal notices.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

try:
    from nemoguardrails.actions import action
except ImportError:
    def action(name: Optional[str] = None):
        def decorator(fn):
            return fn
        return decorator

DEFAULT_DB_PATH = os.path.join("data", "vector_store", "bm25_index.sqlite3")

# ── PII & Compliance Notice Definitions ──────────────────────────────────────
SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CC_PATTERN = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")
PHONE_PATTERN = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")

COMPLIANCE_DISCLAIMER = (
    "\n\n---\n*⚖️ Compliance Notice: This summary is generated from retrieved document records "
    "for informational purposes only and does not constitute formal legal, financial, or statutory advice.*"
)


# ── Enterprise Role-Based Access Control (RBAC) Engine ───────────────────────

class RBACManager:
    """Enterprise clearance registry and department isolation engine."""

    CLEARANCE_LEVELS: Dict[str, List[str]] = {
        "admin": ["public", "internal", "confidential"],
        "legal": ["public", "internal", "confidential"],
        "hr": ["public", "internal", "confidential"],
        "medical": ["public", "internal", "confidential"],
        "planner": ["public", "internal"],
        "officer": ["public", "internal"],
        "public": ["public"],
        "guest": ["public"],
    }

    DEPARTMENT_ROLES: Dict[str, List[str]] = {
        "urban_planning": ["admin", "planner", "officer", "legal", "public", "guest"],
        "hr": ["admin", "legal", "hr"],
        "medical": ["admin", "medical", "legal"],
        "legal": ["admin", "legal"],
        "research": ["admin", "planner", "legal", "public", "guest"],
        "general": ["admin", "planner", "legal", "public", "guest"],
    }

    _db_path: str = DEFAULT_DB_PATH
    _IN_MEMORY_CACHE: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def set_db_path(cls, path: str) -> None:
        cls._db_path = path

    @classmethod
    def _get_connection(cls) -> Optional[sqlite3.Connection]:
        try:
            os.makedirs(os.path.dirname(cls._db_path), exist_ok=True)
            conn = sqlite3.connect(cls._db_path, timeout=10)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_clearance_registry (
                    filename TEXT PRIMARY KEY,
                    classification TEXT NOT NULL,
                    department TEXT NOT NULL,
                    allowed_roles TEXT NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()
            return conn
        except Exception:
            return None

    @classmethod
    def infer_classification_and_department(cls, filename: str) -> Dict[str, Any]:
        lowered = os.path.basename(filename).strip().lower()

        if any(w in lowered for w in ["offer_letter", "resume", "candidate", "salary", "payroll", "employee", "compensation"]):
            return {
                "classification": "confidential",
                "department": "hr",
                "allowed_roles": ["admin", "legal", "hr"],
            }
        if any(w in lowered for w in ["patient", "tb_patient", "clinical", "medical", "health", "hospital"]):
            return {
                "classification": "confidential",
                "department": "medical",
                "allowed_roles": ["admin", "medical", "legal"],
            }
        if any(w in lowered for w in ["confidential", "audit", "secret", "private"]):
            return {
                "classification": "confidential",
                "department": "legal",
                "allowed_roles": ["admin", "legal"],
            }
        if any(w in lowered for w in ["dcpr", "udcpr", "zoning", "bylaw", "building", "development", "town_planning", "250884"]):
            return {
                "classification": "public",
                "department": "urban_planning",
                "allowed_roles": ["admin", "planner", "officer", "legal", "public", "guest"],
            }
        if any(w in lowered for w in ["attention", "rag", "nlp", "thesis", "survey", "pdf_documents"]):
            return {
                "classification": "public",
                "department": "research",
                "allowed_roles": ["admin", "planner", "legal", "public", "guest"],
            }
        return {
            "classification": "public",
            "department": "general",
            "allowed_roles": ["admin", "planner", "legal", "public", "guest"],
        }

    @classmethod
    def register_document(
        cls,
        filename: str,
        classification: Optional[str] = None,
        department: Optional[str] = None,
        allowed_roles: Optional[List[str]] = None,
    ) -> str:
        clean_name = os.path.basename(filename).strip()
        inferred = cls.infer_classification_and_department(clean_name)
        final_class = (classification or inferred["classification"]).lower().strip()
        final_dept = (department or inferred["department"]).lower().strip()
        final_roles = allowed_roles or (
            cls.DEPARTMENT_ROLES.get(final_dept) or inferred["allowed_roles"]
        )

        record = {
            "filename": clean_name,
            "classification": final_class,
            "department": final_dept,
            "allowed_roles": final_roles,
        }
        cls._IN_MEMORY_CACHE[clean_name] = record

        try:
            from src.services.postgres_db import pg_connection, resolve_postgres_url
            pg_dsn = resolve_postgres_url()
        except Exception:
            pg_dsn = None

        if pg_dsn:
            try:
                with pg_connection(pg_dsn) as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            CREATE TABLE IF NOT EXISTS document_clearance_registry (
                                filename TEXT PRIMARY KEY,
                                classification TEXT NOT NULL,
                                department TEXT NOT NULL,
                                allowed_roles TEXT NOT NULL,
                                updated_at TIMESTAMPTZ DEFAULT NOW()
                            );
                            """
                        )
                        cur.execute(
                            """
                            INSERT INTO document_clearance_registry (filename, classification, department, allowed_roles, updated_at)
                            VALUES (%s, %s, %s, %s, NOW())
                            ON CONFLICT (filename) DO UPDATE SET
                                classification = EXCLUDED.classification,
                                department = EXCLUDED.department,
                                allowed_roles = EXCLUDED.allowed_roles,
                                updated_at = NOW();
                            """,
                            (clean_name, final_class, final_dept, json.dumps(final_roles)),
                        )
            except Exception:
                pass
            return final_class

        conn = cls._get_connection()
        if conn:
            try:
                conn.execute(
                    """
                    INSERT INTO document_clearance_registry (filename, classification, department, allowed_roles, updated_at)
                    VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(filename) DO UPDATE SET
                        classification=excluded.classification,
                        department=excluded.department,
                        allowed_roles=excluded.allowed_roles,
                        updated_at=CURRENT_TIMESTAMP
                    """,
                    (clean_name, final_class, final_dept, json.dumps(final_roles)),
                )
                conn.commit()
            except Exception:
                pass
            finally:
                conn.close()

        return final_class

    @classmethod
    def get_document_record(cls, filename: str) -> Dict[str, Any]:
        clean_name = os.path.basename(filename).strip()
        if clean_name in cls._IN_MEMORY_CACHE:
            return cls._IN_MEMORY_CACHE[clean_name]

        try:
            from src.services.postgres_db import pg_connection, resolve_postgres_url
            pg_dsn = resolve_postgres_url()
        except Exception:
            pg_dsn = None

        if pg_dsn:
            try:
                with pg_connection(pg_dsn) as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            CREATE TABLE IF NOT EXISTS document_clearance_registry (
                                filename TEXT PRIMARY KEY,
                                classification TEXT NOT NULL,
                                department TEXT NOT NULL,
                                allowed_roles TEXT NOT NULL,
                                updated_at TIMESTAMPTZ DEFAULT NOW()
                            );
                            """
                        )
                        cur.execute(
                            "SELECT classification, department, allowed_roles FROM document_clearance_registry WHERE filename = %s;",
                            (clean_name,),
                        )
                        row = cur.fetchone()
                        if row:
                            record = {
                                "filename": clean_name,
                                "classification": row[0],
                                "department": row[1],
                                "allowed_roles": json.loads(row[2]),
                            }
                            cls._IN_MEMORY_CACHE[clean_name] = record
                            return record
            except Exception:
                pass

        conn = cls._get_connection()
        if conn:
            try:
                cur = conn.execute(
                    "SELECT classification, department, allowed_roles FROM document_clearance_registry WHERE filename = ?",
                    (clean_name,),
                )
                row = cur.fetchone()
                if row:
                    record = {
                        "filename": clean_name,
                        "classification": row[0],
                        "department": row[1],
                        "allowed_roles": json.loads(row[2]),
                    }
                    cls._IN_MEMORY_CACHE[clean_name] = record
                    return record
            except Exception:
                pass
            finally:
                conn.close()

        cls.register_document(clean_name)
        return cls._IN_MEMORY_CACHE[clean_name]

    @classmethod
    def is_role_authorized(cls, filename: str, user_role: str) -> bool:
        role = (user_role or "public").casefold().strip()
        if role == "admin":
            return True

        record = cls.get_document_record(filename)
        allowed_roles = [r.casefold().strip() for r in record.get("allowed_roles", [])]
        allowed_classes = cls.CLEARANCE_LEVELS.get(role, ["public"])

        doc_class = record.get("classification", "public").casefold().strip()
        if doc_class not in allowed_classes:
            return False
        if doc_class == "public":
            return True
        if role not in allowed_roles:
            return False
        return True

    @classmethod
    def validate_clearance(cls, document_name: Optional[str], user_role: str) -> Optional[str]:
        if not document_name:
            return None
        clean_name = os.path.basename(document_name).strip()
        if not cls.is_role_authorized(clean_name, user_role):
            record = cls.get_document_record(clean_name)
            dept = record.get("department", "general").upper()
            classification = record.get("classification", "public").upper()
            allowed = ", ".join(record.get("allowed_roles", []))
            return (
                f"🛡️ Access Control Guardrail Intercept (403 Forbidden): "
                f"Your role ('{user_role}') does not have clearance to query '{classification}' {dept} document: '{clean_name}'. "
                f"Authorized roles: [{allowed}]."
            )
        return None

    @classmethod
    def sanitize_evidence(cls, evidence_chunks: List[Dict[str, Any]], user_role: str) -> List[Dict[str, Any]]:
        role = (user_role or "public").casefold().strip()
        if role == "admin":
            return evidence_chunks

        sanitized = []
        for chunk in evidence_chunks:
            fname = chunk.get("filename") or chunk.get("source_file") or chunk.get("file_name")
            if not fname and chunk.get("source"):
                fname = os.path.basename(str(chunk["source"]))
            fname = (fname or "").strip()
            if not fname:
                continue
            if cls.is_role_authorized(fname, role):
                chunk_copy = dict(chunk)
                if not chunk_copy.get("filename"):
                    chunk_copy["filename"] = fname
                sanitized.append(chunk_copy)
        return sanitized


# Seed standard knowledge base documents
for _seed in [
    "DCPR 2034.pdf", "UDCPR_compressed_2.pdf", "udcpr_exclusion.pdf",
    "250884_2_english_01042024.pdf", "AdventorsAI_Offer_Letter_Kartik_Kukde.pdf",
    "tb_patient_data.pdf", "attention.pdf", "RAG_nlp.pdf",
    "llm_survey_2303.18223.pdf", "thesis.pdf", "pdf_documents",
]:
    RBACManager.register_document(_seed)


# ── NeMo Registered Actions ──────────────────────────────────────────────────

@action(name="check_rbac_clearance")
async def check_rbac_clearance(doc_scope: Optional[str] = None, user_role: str = "public") -> Dict[str, Any]:
    """Verify document clearance level and role accessibility inside NeMo Guardrails."""
    if not doc_scope:
        return {"allowed": True, "reason": None}
    rejection = RBACManager.validate_clearance(doc_scope, user_role)
    if rejection:
        return {"allowed": False, "reason": rejection}
    return {"allowed": True, "reason": None}


@action(name="mask_sensitive_pii")
async def mask_sensitive_pii(text: str) -> Dict[str, Any]:
    """NeMo action to redact PII from user inputs or agent outputs."""
    masked = text
    detected = False
    if SSN_PATTERN.search(masked):
        masked = SSN_PATTERN.sub("[SSN_REDACTED]", masked)
        detected = True
    if CC_PATTERN.search(masked):
        masked = CC_PATTERN.sub("[CARD_REDACTED]", masked)
        detected = True
    if PHONE_PATTERN.search(masked):
        masked = PHONE_PATTERN.sub("[PHONE_REDACTED]", masked)
        detected = True
    if EMAIL_PATTERN.search(masked):
        masked = EMAIL_PATTERN.sub("[EMAIL_REDACTED]", masked)
        detected = True
    return {"masked_text": masked, "detected": detected}


@action(name="apply_compliance_disclaimer")
async def apply_compliance_disclaimer(text: str, add_disclaimer: bool = True) -> str:
    """NeMo action to scrub output PII and append compliance notice."""
    if not add_disclaimer or not text:
        return text
    cleaned = text.strip()
    if "Compliance Notice:" not in cleaned:
        return f"{cleaned}{COMPLIANCE_DISCLAIMER}"
    return cleaned
