"""Deterministic value normalization for typed claims."""
from __future__ import annotations

import datetime as dt
import re
import unicodedata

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


def _clean(value: object) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value or "")).strip())


def normalize_date(raw: object) -> str:
    text = _clean(raw)
    if not text:
        return ""
    # Do not guess a single date from a range such as "1879–1961".
    if re.search(r"\b\d{4}\s*[-–—]\s*\d{4}\b", text):
        return text
    iso = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", text)
    if iso:
        year, month, day = map(int, iso.groups())
        try:
            return dt.date(year, month, day).isoformat()
        except ValueError:
            return text
    year_only = re.fullmatch(r"(\d{4})", text)
    if year_only:
        return year_only.group(1)
    month_first = re.fullmatch(
        r"([A-Za-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})", text, flags=re.IGNORECASE
    )
    if month_first:
        month_name, day, year = month_first.groups()
        month = _MONTHS.get(month_name.lower().rstrip("."))
        if month:
            try:
                return dt.date(int(year), month, int(day)).isoformat()
            except ValueError:
                return text
    day_first = re.fullmatch(
        r"(\d{1,2})\s+([A-Za-z]+)\.?,?\s+(\d{4})", text, flags=re.IGNORECASE
    )
    if day_first:
        day, month_name, year = day_first.groups()
        month = _MONTHS.get(month_name.lower().rstrip("."))
        if month:
            try:
                return dt.date(int(year), month, int(day)).isoformat()
            except ValueError:
                return text
    return text


def normalize_number(raw: object) -> str:
    text = _clean(raw).replace(",", "")
    try:
        value = float(text)
    except ValueError:
        return text
    return str(int(value)) if value.is_integer() else f"{value:g}"


def normalize_value(value_type: str, raw: object) -> str:
    if value_type == "date":
        return normalize_date(raw)
    if value_type == "number":
        return normalize_number(raw)
    if value_type == "country":
        return _clean(raw)
    return _clean(raw)


def comparable_key(value_type: str, value: str) -> str:
    text = normalize_value(value_type, value).casefold()
    return re.sub(r"\s+", " ", text).strip()
