"""Claim-level citation verification for v3 answers.

The verifier has two layers:
* citation validity (the quote must occur verbatim in the cited evidence);
* claim support (each atomic claim must be backed by at least one valid
  citation, and its years/numbers must occur in the cited text).

The second layer is deliberately conservative and lexical.  It is not an NLI
model; it exists to stop an answer from citing a real passage while asserting
a different entity, date, or direction that the passage does not contain.
"""
from __future__ import annotations

import re

from .stopwords import STOPWORDS

from .ids import normalize_surface
from .schema import (
    AnswerVerification,
    ClaimVerification,
    Citation,
    RelationAssertion,
    RetrievedEvidence,
)

_SUPPORT_THRESHOLD = 0.34
_NUM_RE = re.compile(r"[0-9][0-9,]*(?:\.[0-9]+)?")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_CLAIM_DISCOURSE = {
    "both", "same", "share", "shared", "so", "therefore", "thus", "also",
    "respectively", "than", "while", "whereas", "nationality", "country",
    "answer", "question", "evidence",
}


def _terms(text: str) -> set[str]:
    latin = re.findall(r"[A-Za-z0-9]+", text.lower())
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    return {item for item in latin + cjk if item not in STOPWORDS}


def _claim_terms(text: str) -> set[str]:
    return _terms(text) - _CLAIM_DISCOURSE


def _numeric_tokens(text: str) -> list[str]:
    values = []
    for match in _NUM_RE.findall(text):
        token = match.replace(",", "")
        digits = token.replace(".", "")
        if len(digits) >= 3 or "." in token:
            values.append(token)
    return values


def _comparison_row(answer: dict, rows: list[dict]) -> dict | None:
    comparison = answer.get("comparison")
    if not isinstance(comparison, dict):
        return None
    left_id = comparison.get("left_claim_id")
    right_id = comparison.get("right_claim_id")
    if not isinstance(left_id, str) or not isinstance(right_id, str):
        return None
    row_by_id = {row["claim_id"]: row for row in rows}
    left = row_by_id.get(left_id)
    right = row_by_id.get(right_id)
    if left is None or right is None:
        return None
    evidence_ids = list(dict.fromkeys([
        *left.get("evidence_ids", []),
        *right.get("evidence_ids", []),
    ]))
    return {
        "claim_id": "comparison",
        "text": (
            f"{comparison.get('left_value', '')} vs "
            f"{comparison.get('right_value', '')} "
            f"({comparison.get('result', '')})"
        ),
        "evidence_ids": evidence_ids,
        "importance": "critical",
        "derived": True,
        "comparison": comparison,
    }


def _verify_derived_comparison(comparison: dict,
                               rows_by_id: dict[str, dict],
                               quote_by_evidence: dict[str, str],
                               evidence_by_id: dict[str, RetrievedEvidence]
                               ) -> tuple[bool, list[str], list[str]]:
    """Verify a same-country comparison from its two atomic side claims.

    The verifier intentionally does not check a collective "Both are X"
    sentence lexically.  It checks that each side claim is cited, that each
    declared label occurs in its own side text/evidence, and that the result
    follows from exact normalized label equality.  There is no country alias
    table, so different labels are not silently expanded.
    """
    issues: list[str] = []
    left_id = comparison.get("left_claim_id")
    right_id = comparison.get("right_claim_id")
    left_value = comparison.get("left_value")
    right_value = comparison.get("right_value")
    operator = str(comparison.get("operator") or "same").lower()
    declared = str(comparison.get("result") or "").lower()
    if operator != "same":
        issues.append("comparison_operator_not_same")
    side_ids: list[str] = []
    for side_id, side_value in (
            (left_id, left_value), (right_id, right_value)):
        if not isinstance(side_id, str) or not isinstance(side_value, str):
            issues.append("comparison_side_invalid")
            continue
        side_row = rows_by_id.get(side_id)
        if side_row is None:
            issues.append(f"comparison_side_missing:{side_id}")
            continue
        claimed_ids = [
            evidence_id for evidence_id in side_row.get("evidence_ids", [])
            if evidence_id in quote_by_evidence
        ]
        if not claimed_ids:
            issues.append(f"comparison_side_uncited:{side_id}")
            continue
        side_ids.extend(claimed_ids)
        side_text = normalize_surface(
            " ".join([
                str(side_row.get("text") or ""),
                *[
                    evidence_by_id[evidence_id].text
                    for evidence_id in claimed_ids
                    if evidence_id in evidence_by_id
                ],
            ])
        )
        if normalize_surface(side_value) not in side_text:
            issues.append(f"comparison_label_not_in_side:{side_id}")
    if not issues:
        left_norm = normalize_surface(str(left_value))
        right_norm = normalize_surface(str(right_value))
        # Exact equal labels prove yes without an alias table.  When labels
        # differ we deliberately cannot prove either yes or no (for example
        # "Argentine-American" vs "American"), so the reader's grounded
        # yes/no is accepted rather than coerced by a hidden country map.
        if left_norm and left_norm == right_norm and declared != "yes":
            issues.append("comparison_result_mismatch")
    return (not issues), issues, list(dict.fromkeys(side_ids))


def _claim_rows(answer: dict) -> list[dict]:
    raw_claims = answer.get("claims")
    rows: list[dict] = []
    if isinstance(raw_claims, list):
        for index, item in enumerate(raw_claims, start=1):
            if isinstance(item, str):
                text = item.strip()
                ids: list[str] = []
            elif isinstance(item, dict):
                text = item.get("text")
                text = text.strip() if isinstance(text, str) else ""
                raw_ids = item.get("evidence_ids")
                ids = [value for value in raw_ids if isinstance(value, str)] \
                    if isinstance(raw_ids, list) else []
            else:
                continue
            if text:
                claim_id = item.get("claim_id") if isinstance(item, dict) else None
                importance = item.get("importance") if isinstance(item, dict) else None
                if importance not in {"critical", "supporting"}:
                    importance = "critical"
                rows.append({
                    "claim_id": claim_id if isinstance(claim_id, str) else f"c{index}",
                    "text": text,
                    "evidence_ids": ids,
                    "importance": importance,
                })
    if rows:
        return rows
    text = str(answer.get("answer") or "").strip()
    if not text:
        return []
    pieces = [piece.strip() for piece in _SENTENCE_RE.split(text)
              if piece.strip()]
    return [{"claim_id": f"c{index}", "text": piece, "evidence_ids": [],
             "importance": "critical"}
            for index, piece in enumerate(pieces or [text], start=1)]


class CitationVerifier:
    def verify(self, answer: dict, evidence: list[RetrievedEvidence],
               relations: list[RelationAssertion],
               typed_hints: list[dict] | None = None) -> tuple[AnswerVerification,
                                                               list[Citation]]:
        issues: list[str] = []
        evidence_by_id = {item.evidence_id: item for item in evidence}
        relation_by_id = {item.id: item for item in relations}
        status = answer.get("status")
        text = str(answer.get("answer") or "").strip()
        raw_citations = answer.get("citations") or []
        raw_used = answer.get("used_relation_ids") or []

        if not text:
            issues.append("empty_answer")
        is_insufficient = status == "insufficient"
        if status != "answered" and not is_insufficient:
            issues.append("invalid_status")
        if not raw_citations and not is_insufficient:
            issues.append("missing_citations")

        citations: list[Citation] = []
        quote_by_evidence: dict[str, str] = {}
        for index, item in enumerate(raw_citations):
            if not isinstance(item, dict):
                issues.append(f"citation_{index}_not_object")
                continue
            evidence_id = item.get("evidence_id")
            quote = item.get("quote")
            if not isinstance(evidence_id, str) or not isinstance(quote, str):
                issues.append(f"citation_{index}_invalid_fields")
                continue
            cited_evidence = evidence_by_id.get(evidence_id)
            if cited_evidence is None:
                issues.append(f"citation_{index}_unknown_evidence:{evidence_id}")
                continue
            if not quote.strip():
                issues.append(f"citation_{index}_empty_quote")
                continue
            if quote not in cited_evidence.text:
                issues.append(f"citation_{index}_quote_not_in_evidence")
                continue
            quote_by_evidence[evidence_id] = quote
            citations.append(Citation(
                evidence_id=evidence_id,
                document_id=cited_evidence.document_id,
                chunk_id=cited_evidence.chunk_id,
                quote=quote,
            ))

        used_relation_ids = [item for item in raw_used if isinstance(item, str)]
        cited_chunk_ids = {
            evidence_by_id[item.evidence_id].chunk_id
            for item in citations
            if item.evidence_id in evidence_by_id
        }
        for relation_id in used_relation_ids:
            relation = relation_by_id.get(relation_id)
            if relation is None:
                continue
            if relation.evidence.chunk_id not in cited_chunk_ids:
                issues.append(f"used_relation_uncited:{relation_id}")

        if not citations and status == "answered":
            issues.append("no_valid_citations")

        if status == "answered" and typed_hints:
            answer_norm = normalize_surface(text)
            for hint in typed_hints:
                if not isinstance(hint, dict):
                    continue
                confidence = hint.get("confidence", 0.0)
                hint_answer = hint.get("answer")
                if not isinstance(confidence, (int, float)) or confidence < 0.8:
                    continue
                if not isinstance(hint_answer, str) or not hint_answer.strip():
                    continue
                hint_norm = normalize_surface(hint_answer)
                if hint_norm not in answer_norm and answer_norm not in hint_norm:
                    issues.append(f"typed_{hint.get('kind', 'result')}_mismatch")

        claim_verifications: list[ClaimVerification] = []
        rows = _claim_rows(answer)
        comparison_row = _comparison_row(answer, rows)
        if comparison_row is not None:
            rows.append(comparison_row)
        row_by_id = {row["claim_id"]: row for row in rows}
        row_ids = {row["claim_id"] for row in rows}
        raw_answer_claim_id = answer.get("answer_claim_id")
        answer_claim_id = raw_answer_claim_id \
            if isinstance(raw_answer_claim_id, str) \
            and raw_answer_claim_id in row_ids else None
        if comparison_row is not None:
            # The derived comparison is the answer claim; the collective
            # "both are X" sentence, if present, becomes non-critical.
            answer_claim_id = "comparison"
        declared_critical = {
            row["claim_id"] for row in rows
            if row["importance"] == "critical"
        }
        if answer_claim_id:
            critical_ids = {answer_claim_id}
        elif declared_critical:
            critical_ids = declared_critical
        else:
            # Legacy readers did not emit importance/answer_claim_id.  In that
            # case every claim remains answer-critical, preserving old risk.
            critical_ids = row_ids

        all_cited_ids = list(quote_by_evidence)
        for row in rows:
            claimed_ids = [value for value in row["evidence_ids"]
                           if value in quote_by_evidence]
            if not claimed_ids:
                claimed_ids = all_cited_ids
            if row.get("derived"):
                ok, derived_issues, derived_ids = _verify_derived_comparison(
                    row["comparison"], row_by_id,
                    quote_by_evidence, evidence_by_id,
                )
                claim_issues = list(derived_issues)
                support_score = 1.0 if ok else 0.0
                claimed_ids = derived_ids or claimed_ids
            else:
                claim_terms = _claim_terms(row["text"])
                evidence_texts = [
                    evidence_by_id[evidence_id].text
                    for evidence_id in claimed_ids
                    if evidence_id in evidence_by_id
                ]
                evidence_terms: set[str] = set()
                for evidence_text in evidence_texts:
                    evidence_terms |= _terms(evidence_text)
                coverage = (len(claim_terms & evidence_terms) / len(claim_terms)
                            if claim_terms else 1.0)
                support_score = min(1.0, coverage)
                claim_issues = []
                if not claimed_ids and status == "answered":
                    claim_issues.append("no_citation")
                numeric_ok = True
                for token in _numeric_tokens(row["text"]):
                    if not any(token in evidence_text or
                               f"{float(token):g}" in evidence_text
                               for evidence_text in evidence_texts):
                        numeric_ok = False
                        claim_issues.append(f"number_not_in_evidence:{token}")
                        break
                if status == "answered" and claim_terms \
                        and coverage < _SUPPORT_THRESHOLD:
                    claim_issues.append("lexical_support_below_threshold")
                if status == "answered" and not numeric_ok:
                    claim_issues.append("numeric_value_mismatch")
            if status == "answered" and claim_issues:
                claim_status = "unsupported"
                if row["claim_id"] in critical_ids:
                    issues.append(f"claim_{row['claim_id']}_unsupported")
            elif status == "answered":
                claim_status = "supported"
            else:
                claim_status = "insufficient"
            claim_verifications.append(ClaimVerification(
                claim_id=row["claim_id"],
                text=row["text"],
                status=claim_status,
                evidence_ids=claimed_ids,
                issues=claim_issues,
                support_score=support_score,
                importance=row["importance"],
            ))

        passed = not issues
        return AnswerVerification(
            passed=passed,
            issues=list(dict.fromkeys(issues)),
            claims=claim_verifications,
            answer_claim_id=answer_claim_id,
        ), citations
