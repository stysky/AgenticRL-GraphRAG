"""Generic typed-value and relation execution for v3 evidence cards.

The important boundary is that this module knows about *types* (date, number,
parent, spouse), never about a dataset, question template, or entity name.
Extraction may attach a raw date to a relation; this module normalizes it into a
precision-aware interval and performs comparisons only when the intervals are
disjoint.
"""
from __future__ import annotations

import calendar
import re
from datetime import date
from typing import Literal

from .ids import normalize_surface
from .schema import NormalizedValue, ValueType

ComparisonResult = Literal["yes", "no", "unknown"]

_MONTHS = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

_BOUND_RE = re.compile(
    r"^(before|after|by|until|since|from|circa|ca\.?|c\.?|about|approx\.?)\s+(.+)$",
    re.I,
)
_RANGE_SEP_RE = re.compile(r"\s*[–—]\s*")
_YEAR_RANGE_RE = re.compile(r"^(\d{3,4})\s*[-–—]\s*(\d{3,4})$")
_ISO_DAY_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_ISO_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")
_YEAR_RE = re.compile(r"^(\d{1,4})$")
_DAY_MONTH_YEAR_RE = re.compile(
    r"^(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{3,4})$"
)
_MONTH_DAY_YEAR_RE = re.compile(
    r"^([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(\d{3,4})$"
)
_MONTH_YEAR_RE = re.compile(r"^([A-Za-z]{3,9})\s+(\d{3,4})$")

# Relation extraction sometimes attaches a role/name to the value, e.g.
# "born Shubraveshti ..., 1 December 1933".  The whole string is not a date,
# but the date token inside it is.  Keep this as a fallback only after the
# strict full-string parser fails, so ordinary values keep their exact span.
_EMBEDDED_DATE_RE = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,2}\s+[A-Za-z]{3,9}\s+\d{3,4}\b"),
    re.compile(r"\b[A-Za-z]{3,9}\s+\d{1,2},\s*\d{3,4}\b"),
    re.compile(r"\b[A-Za-z]{3,9}\s+\d{3,4}\b"),
    re.compile(r"\b\d{3,4}\b"),
)

_OPERATOR_ALIASES = {
    "earlier": "earlier", "before": "earlier", "older": "earlier",
    "precedes": "earlier", "prior": "earlier",
    "later": "later", "after": "later", "younger": "later",
    "follows": "later",
    "less": "less", "smaller": "less", "lower": "less", "<": "less",
    "greater": "greater", "more": "greater", "higher": "greater", ">": "greater",
    "same": "same", "equal": "same", "equals": "same", "==": "same",
}

_PREDICATE_ALIASES = {
    "father": "parent", "mother": "parent", "parent": "parent",
    "son": "child", "daughter": "child", "child": "child",
    "husband": "spouse", "wife": "spouse", "spouse": "spouse",
    "father_of": "parent", "mother_of": "parent", "parent_of": "parent",
    "son_of": "child", "daughter_of": "child", "child_of": "child",
    "married_to": "spouse", "spouse_of": "spouse",
}
_INVERSE = {
    "parent": "child", "child": "parent", "spouse": "spouse",
    "parent_in_law": "child_in_law", "child_in_law": "parent_in_law",
}
_COMPOSITIONS = {
    ("parent", "spouse"): "child_in_law",
    ("spouse", "child"): "parent_in_law",
}


def normalize_operator(operator: str) -> str:
    return _OPERATOR_ALIASES.get(operator.strip().lower(), operator.strip().lower())


def _mk_value(raw: str, earliest: date | None, latest: date | None,
              precision: str) -> NormalizedValue:
    return NormalizedValue(
        raw=raw,
        value_type="date",
        earliest=earliest.isoformat() if earliest else None,
        latest=latest.isoformat() if latest else None,
        precision=precision,  # type: ignore[arg-type]
    )


def _year_interval(raw: str, year: int) -> NormalizedValue | None:
    try:
        return _mk_value(raw, date(year, 1, 1), date(year, 12, 31), "year")
    except ValueError:
        return None


def _month_interval(raw: str, year: int, month: int) -> NormalizedValue | None:
    try:
        last = calendar.monthrange(year, month)[1]
        return _mk_value(raw, date(year, month, 1), date(year, month, last), "month")
    except ValueError:
        return None


def _day_interval(raw: str, year: int, month: int,
                  day: int) -> NormalizedValue | None:
    try:
        value = date(year, month, day)
    except ValueError:
        return None
    return _mk_value(raw, value, value, "day")


def _parse_single_date(text: str) -> NormalizedValue | None:
    match = _ISO_DAY_RE.fullmatch(text)
    if match:
        year, month, day = (int(part) for part in match.groups())
        return _day_interval(text, year, month, day)

    match = _ISO_MONTH_RE.fullmatch(text)
    if match:
        year, month = (int(part) for part in match.groups())
        return _month_interval(text, year, month)

    match = _YEAR_RE.fullmatch(text)
    if match:
        return _year_interval(text, int(match.group(1)))

    match = _DAY_MONTH_YEAR_RE.fullmatch(text)
    if match:
        day, month_name, year = match.groups()
        month = _MONTHS.get(month_name.lower().rstrip("."))
        if month:
            return _day_interval(text, int(year), month, int(day))

    match = _MONTH_DAY_YEAR_RE.fullmatch(text)
    if match:
        month_name, day, year = match.groups()
        month = _MONTHS.get(month_name.lower().rstrip("."))
        if month:
            return _day_interval(text, int(year), month, int(day))

    match = _MONTH_YEAR_RE.fullmatch(text)
    if match:
        month_name, year = match.groups()
        month = _MONTHS.get(month_name.lower().rstrip("."))
        if month:
            return _month_interval(text, int(year), month)
    return None


def _parse_embedded_date(text: str) -> NormalizedValue | None:
    """Extract the first explicit date token from a noisy relation value."""
    candidates: list[tuple[int, int, str]] = []
    for pattern in _EMBEDDED_DATE_RE:
        for match in pattern.finditer(text):
            candidates.append((match.start(), match.end(), match.group(0)))
    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    for _start, _end, token in candidates:
        parsed = _parse_single_date(token.strip())
        if parsed is not None:
            return parsed
    return None


def _parse_date(text: str) -> NormalizedValue | None:
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return None

    # Relation extraction often attaches a place to a date, e.g.
    # "24 July 1955, in San Francisco, California".  Parse the date prefix and
    # keep the location out of the temporal interval.
    without_place = re.sub(r",?\s+in\s+.*$", "", text, flags=re.I).strip()
    if without_place != text:
        parsed = _parse_date(without_place)
        if parsed is not None:
            return parsed

    bound = _BOUND_RE.match(text)
    if bound:
        cue, body = bound.group(1).lower(), bound.group(2).strip()
        value = _parse_single_date(body)
        if value is None:
            return None
        if cue in {"circa", "ca.", "ca", "c.", "c", "about", "approx.", "approx"}:
            # Approximate values deliberately overlap the neighbouring year.
            if value.earliest and value.latest:
                earliest = date.fromisoformat(value.earliest)
                latest = date.fromisoformat(value.latest)
                return _mk_value(
                    text,
                    date(earliest.year - 1, 1, 1),
                    date(latest.year + 1, 12, 31),
                    "range",
                )
        if cue in {"before", "by", "until"}:
            return _mk_value(text, None,
                             date.fromisoformat(value.latest), "range")
        if cue in {"after", "since", "from"}:
            return _mk_value(text, date.fromisoformat(value.earliest),
                             None, "range")
        return value

    year_range = _YEAR_RANGE_RE.fullmatch(text)
    if year_range:
        start, end = (int(part) for part in year_range.groups())
        return _mk_value(text, date(start, 1, 1), date(end, 12, 31), "range")

    range_match = _RANGE_SEP_RE.search(text)
    if range_match:
        left = _parse_single_date(text[:range_match.start()].strip())
        right = _parse_single_date(text[range_match.end():].strip())
        if left and right:
            return _mk_value(
                text,
                date.fromisoformat(left.earliest) if left.earliest else None,
                date.fromisoformat(right.latest) if right.latest else None,
                "range",
            )

    if " to " in text.lower():
        left_text, right_text = re.split(r"\s+to\s+", text, maxsplit=1,
                                        flags=re.I)
        left = _parse_single_date(left_text.strip())
        right = _parse_single_date(right_text.strip())
        if left and right:
            return _mk_value(
                text,
                date.fromisoformat(left.earliest) if left.earliest else None,
                date.fromisoformat(right.latest) if right.latest else None,
                "range",
            )

    parsed = _parse_single_date(text)
    if parsed is not None:
        return parsed
    return _parse_embedded_date(text)


def parse_number_value(raw: str) -> NormalizedValue | None:
    cleaned = raw.replace(",", "").strip()
    match = re.fullmatch(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if not match:
        return None
    return NormalizedValue(raw=raw, value_type="number",
                           numeric=float(cleaned), precision="unknown")


def normalize_value(value_type: ValueType | None,
                    raw: str | None) -> NormalizedValue | None:
    if raw is None or not raw.strip():
        return None
    if value_type == "date":
        return _parse_date(raw)
    if value_type == "number":
        return parse_number_value(raw)
    if value_type in {"text", "country"}:
        return NormalizedValue(raw=raw, value_type=value_type,
                               precision="unknown")
    return None


def _compare_dates(left: NormalizedValue, right: NormalizedValue,
                   operator: str) -> ComparisonResult:
    if not left.earliest and not left.latest:
        return "unknown"
    if not right.earliest and not right.latest:
        return "unknown"
    left_early = date.fromisoformat(left.earliest) if left.earliest else None
    left_late = date.fromisoformat(left.latest) if left.latest else None
    right_early = date.fromisoformat(right.earliest) if right.earliest else None
    right_late = date.fromisoformat(right.latest) if right.latest else None

    if operator == "same":
        if (left_early and left_late and right_early and right_late
                and left_early == left_late == right_early == right_late):
            return "yes"
        return "unknown"
    if operator in {"earlier", "less"}:
        if left_late and right_early and left_late < right_early:
            return "yes"
        if left_early and right_late and left_early > right_late:
            return "no"
        return "unknown"
    if operator in {"later", "greater"}:
        if left_early and right_late and left_early > right_late:
            return "yes"
        if left_late and right_early and left_late < right_early:
            return "no"
        return "unknown"
    return "unknown"


def _compare_numbers(left: NormalizedValue, right: NormalizedValue,
                     operator: str) -> ComparisonResult:
    if left.numeric is None or right.numeric is None:
        return "unknown"
    if operator in {"earlier", "less"}:
        return "yes" if left.numeric < right.numeric else "no"
    if operator in {"later", "greater"}:
        return "yes" if left.numeric > right.numeric else "no"
    if operator == "same":
        return "yes" if left.numeric == right.numeric else "no"
    return "unknown"


def _compare_scalars(left: NormalizedValue, right: NormalizedValue,
                     operator: str) -> ComparisonResult:
    """Compare short labels without an alias/ontology table.

    Equality is allowed only when the normalized surface forms are identical.
    Different labels stay ``unknown`` rather than being coerced into "no":
    the system deliberately has no country-alias table, so "American" and
    "United States" must not be guessed to be equal or different.
    """
    if operator != "same":
        return "unknown"
    left_text = normalize_surface(left.raw)
    right_text = normalize_surface(right.raw)
    if not left_text or not right_text:
        return "unknown"
    return "yes" if left_text == right_text else "unknown"


def compare_values(left: NormalizedValue | None, right: NormalizedValue | None,
                   operator: str) -> ComparisonResult:
    """Compare two typed values. Ambiguous intervals return ``unknown``."""
    if left is None or right is None:
        return "unknown"
    if left.value_type != right.value_type:
        return "unknown"
    operator = normalize_operator(operator)
    if left.value_type == "date":
        return _compare_dates(left, right, operator)
    if left.value_type == "number":
        return _compare_numbers(left, right, operator)
    if left.value_type in {"text", "country"}:
        return _compare_scalars(left, right, operator)
    return "unknown"


def inverse_predicate(predicate: str | None) -> str | None:
    if not predicate:
        return None
    normalized = _PREDICATE_ALIASES.get(predicate.strip().lower(),
                                        predicate.strip().lower())
    return _INVERSE.get(normalized)


def normalize_predicate(predicate: str | None) -> str:
    """Map a raw predicate phrase to a small semantic key when recognizable."""
    if not predicate:
        return ""
    text = predicate.strip().lower()
    direct = _PREDICATE_ALIASES.get(text)
    if direct:
        return direct
    # "born to X" / "parents were X" is a parent edge, not a birth-date edge.
    # "born to X" means the subject is a child of X; "father of X" is the
    # opposite direction.
    if "born to" in text or "parents were" in text or "parent was" in text:
        return "child"
    if "father-in-law" in text or "father in law" in text or \
            "mother-in-law" in text or "mother in law" in text:
        return "parent_in_law"
    if "child-in-law" in text or "child in law" in text or \
            "son-in-law" in text or "son in law" in text or \
            "daughter-in-law" in text or "daughter in law" in text:
        return "child_in_law"
    if "daughter of" in text or "son of" in text or "child of" in text:
        return "child"
    if "father of" in text or "mother of" in text or "parent of" in text:
        return "parent"
    if "grandfather" in text or "grandmother" in text or "grandparent" in text:
        return "grandparent"
    if "grandson" in text or "granddaughter" in text or "grandchild" in text:
        return "grandchild"
    if "born" in text or "birth" in text:
        return "birth"
    if "died" in text or "death" in text:
        return "death"
    if "director of photography" in text or \
            "director of cinematography" in text:
        return "cinematographer"
    if "direct" in text:
        return "director"
    if "married" in text or "marriage" in text or "husband" in text or "wife" in text or "spouse" in text:
        return "spouse"
    if "father" in text or "mother" in text or "parent" in text:
        return "parent"
    if "son" in text or "daughter" in text or "child" in text:
        return "child"
    return text


def predicate_kind(predicate: str | None) -> str:
    key = normalize_predicate(predicate)
    if key in {"birth", "death", "director", "spouse", "parent", "child"}:
        return key
    return "other"


def compose_predicates(first: str | None, second: str | None) -> str | None:
    """Compose two guaranteed relation directions; never invent a third hop."""
    if not first or not second:
        return None
    left = _PREDICATE_ALIASES.get(first.strip().lower(), first.strip().lower())
    right = _PREDICATE_ALIASES.get(second.strip().lower(), second.strip().lower())
    return _COMPOSITIONS.get((left, right))
