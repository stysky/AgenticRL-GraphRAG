"""Dataset-agnostic relation matching for typed query plans.

The planner does not use a closed predicate schema.  It reads the open relation
catalog that was extracted from the corpus, scores predicates against the
question's content terms, and follows entity endpoints one bounded hop at a
time.  That lets the same planner work on a new corpus without a hand-written
list of dataset-specific relations.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Iterable

from .stopwords import STOPWORDS

from .ids import normalize_surface
from .schema import RelationAssertion

_TITLE_SUFFIX_RE = re.compile(r"\s*\([^)]*\)\s*$")
_TITLE_PUNCT_RE = re.compile(r"[\s?!.,;:]+$")
_INITIAL_RE = re.compile(r"\b[A-Z]\.\s*")
_HONORIFIC_RE = re.compile(
    r"^(?:president|prime\s+minister|dr|mr|mrs|ms|sir|dame|king|queen|"
    r"prince|princess|general|senator|governor)\.?\s+",
    re.I,
)
_PERSON_TITLE_TOKENS = {
    "duke", "duchess", "count", "countess", "king", "queen", "prince",
    "princess", "emperor", "empress", "landgrave", "margrave", "elector",
    "archduke", "archduchess", "baron", "baroness", "lord", "lady",
    "sir", "dame", "of", "the", "von", "van", "de",
}
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]")
_QUESTION_WORDS = {
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "name", "tell", "give", "list", "many", "much", "same", "both",
}
_ORDINAL_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "last": -1, "final": -1,
}
_SYNONYMS = {
    "namesake": "name",
    "named": "name",
    "name": "name",
    "wife": "spouse",
    "husband": "spouse",
    "married": "spouse",
    "marriage": "spouse",
    "marry": "spouse",
    "spouse": "spouse",
    "consort": "spouse",
    "daughter": "child",
    "son": "child",
    "child": "child",
    "children": "child",
    "kid": "child",
    "kids": "child",
    "mother": "parent",
    "father": "parent",
    "parent": "parent",
    "nationality": "country",
    "citizen": "country",
    "citizenship": "country",
    "born": "birth",
    "birth": "birth",
    "died": "death",
    "death": "death",
    "directed": "director",
    "director": "director",
    "direct": "director",
    "study": "study",
    "studied": "study",
    "studies": "study",
    "studying": "study",
    "education": "study",
    "educated": "study",
    "doctorate": "study",
    "phd": "study",
    "composed": "composer",
    "composer": "composer",
    "serve": "serve",
    "served": "serve",
    "serving": "serve",
    "appoint": "appoint",
    "appointed": "appoint",
    "govern": "govern",
    "governor": "govern",
    "located": "locate",
    "location": "locate",
}
_GENERIC_PREDICATES = {
    "is", "was", "are", "were", "be", "been", "being", "has", "have", "had",
    "of", "by", "for", "from", "in", "on", "at", "to", "with", "as", "a", "an",
    "the", "and", "or", "also", "known", "refer", "refers", "called", "name",
}


def surface_keys(value: str | None) -> set[str]:
    if not value:
        return set()
    keys: set[str] = set()
    variants = [value, _TITLE_SUFFIX_RE.sub("", value)]
    stripped = _HONORIFIC_RE.sub("", value)
    if stripped and stripped != value and len(stripped) >= 2:
        variants.append(stripped)
    without_initials = _INITIAL_RE.sub("", stripped or value).strip()
    if without_initials and without_initials != value:
        variants.append(without_initials)
    for variant in variants:
        for key in (
            normalize_surface(variant),
            normalize_surface(_TITLE_PUNCT_RE.sub("", variant)),
        ):
            if key:
                keys.add(key)
    return keys


def _tokens(text: str | None) -> list[str]:
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def _stem(token: str) -> str:
    token = token.lower()
    if token.endswith("'s"):
        token = token[:-2]
    elif token.endswith("’s"):
        token = token[:-2]
    if token in _SYNONYMS:
        return _SYNONYMS[token]
    if token.endswith("ies") and len(token) > 4:
        token = token[:-3] + "y"
    elif token.endswith("es") and len(token) > 4 and token[-3] in "sxz":
        token = token[:-2]
    elif token.endswith("s") and len(token) > 4 and not token.endswith("ss"):
        token = token[:-1]
    if token.endswith("ing") and len(token) > 5:
        token = token[:-3]
    elif token.endswith("ed") and len(token) > 4:
        token = token[:-2]
    return _SYNONYMS.get(token, token)


def content_terms(text: str | None) -> set[str]:
    terms = {
        _stem(token)
        for token in _tokens(text)
        if token not in STOPWORDS and token not in _QUESTION_WORDS
        and len(token) > 1
    }
    return terms


def ordinal_position(text: str | None) -> int | None:
    """Return the ordinal cue in text, using -1 for last/final."""
    if not text:
        return None
    for word, value in _ORDINAL_WORDS.items():
        if re.search(rf"\b{word}\b", text, re.I):
            return value
    return None


def _person_terms(value: str | None) -> set[str]:
    """Content tokens of a person name with generic titles removed.

    This makes ``John Ernest, Duke of Saxe-Eisenach`` and ``Johann Ernst``
    comparable as names rather than as unrelated title strings.
    """
    if not value:
        return set()
    clean = _TITLE_SUFFIX_RE.sub("", value)
    return {
        token for token in _tokens(clean)
        if len(token) > 1 and token not in _PERSON_TITLE_TOKENS
        and token not in STOPWORDS
    }


def _token_close(left: str, right: str) -> bool:
    if left == right:
        return True
    if len(left) < 3 or len(right) < 3:
        return False
    if abs(len(left) - len(right)) > 2:
        return False
    return SequenceMatcher(None, left, right).ratio() >= 0.8


def _person_name_match(left: str | None, right: str | None) -> bool:
    """Match person names across spelling/title variants without an alias table.

    Two structural cases are accepted:
    * a distinctive name is contained in a longer titled form
      (``Beatrice I`` / ``Beatrice I, Countess of Burgundy``);
    * a short multi-token name has a tolerant token-for-token spelling match
      (``John Ernest`` / ``Johann Ernst``).

    A bare short given name is deliberately not enough; the caller's existing
    surface-key and overlap checks still handle exact aliases.
    """
    left_terms = _person_terms(left)
    right_terms = _person_terms(right)
    if not left_terms or not right_terms:
        return False
    short, long = ((left_terms, right_terms)
                   if len(left_terms) <= len(right_terms)
                   else (right_terms, left_terms))
    if len(short) > 1 and short <= long:
        return True
    if len(short) == 1:
        token = next(iter(short))
        return len(token) >= 6 and token in long
    if len(short) <= 3:
        unmatched = set(long)
        matched = 0
        for token in short:
            close = next(
                (candidate for candidate in unmatched
                 if _token_close(token, candidate)), None,
            )
            if close is not None:
                matched += 1
                unmatched.discard(close)
        return matched == len(short)
    return False


def name_matches(left: str | None, right: str | None) -> bool:
    if not left or not right:
        return False
    left_keys = surface_keys(left)
    right_keys = surface_keys(right)
    if left_keys & right_keys:
        return True
    if _person_name_match(left, right):
        return True
    left_terms = content_terms(left)
    right_terms = content_terms(right)
    if not left_terms or not right_terms:
        return False
    overlap = len(left_terms & right_terms)
    return overlap >= max(2, min(len(left_terms), len(right_terms)))


def predicate_match_score(predicate: str | None, intent: str | None) -> float:
    """Score a raw predicate against a natural-language relation phrase."""
    predicate_terms = content_terms(predicate)
    intent_terms = content_terms(intent)
    if not predicate_terms or not intent_terms:
        return 0.0
    if predicate_terms <= _GENERIC_PREDICATES:
        return 0.0
    overlap = len(predicate_terms & intent_terms)
    if not overlap:
        return 0.0
    return overlap / max(1, min(len(predicate_terms), len(intent_terms)))


def _endpoint_name(relation: RelationAssertion, side: str) -> str | None:
    ref = relation.subject_ref if side == "subject" else relation.object_ref
    if ref.kind == "value":
        return None
    return ref.name or ref.id


def _endpoint_value(relation: RelationAssertion) -> tuple[str | None, str | None]:
    ref = relation.object_ref
    if ref.kind == "value":
        return ref.value, ref.value_type
    return None, None


@dataclass(frozen=True)
class RelationHop:
    relation: RelationAssertion
    from_name: str
    to_name: str | None
    to_value: str | None
    to_value_type: str | None
    predicate: str
    direction: str
    score: float

    def as_payload(self) -> dict[str, Any]:
        return {
            "relation_id": self.relation.id,
            "from": self.from_name,
            "to": self.to_name or self.to_value,
            "predicate": self.predicate,
            "direction": self.direction,
            "score": round(self.score, 4),
            "value_type": self.to_value_type,
        }


class RelationIndex:
    """Bounded, alias-aware index over the open relation catalog."""

    def __init__(self, relations: Iterable[RelationAssertion],
                 aliases: dict[str, str] | None = None):
        self.relations = list(relations)
        self.aliases = {
            normalize_surface(key): value
            for key, value in (aliases or {}).items()
            if normalize_surface(key)
        }
        self.by_key: dict[str, list[RelationAssertion]] = defaultdict(list)
        self.predicate_df: dict[str, int] = defaultdict(int)
        for relation in self.relations:
            predicate = relation.predicate_norm or relation.predicate_raw
            self.predicate_df[normalize_surface(predicate)] += 1
            for key in self.keys_for(_endpoint_name(relation, "subject")):
                if relation not in self.by_key[key]:
                    self.by_key[key].append(relation)
            for key in self.keys_for(_endpoint_name(relation, "object")):
                if relation not in self.by_key[key]:
                    self.by_key[key].append(relation)

    def keys_for(self, name: str | None) -> set[str]:
        keys = surface_keys(name)
        for key in list(keys):
            canonical = self.aliases.get(key)
            if canonical:
                keys |= surface_keys(canonical)
        return keys

    def relations_for(self, name: str | None) -> list[RelationAssertion]:
        rows: list[RelationAssertion] = []
        seen: set[str] = set()
        for key in self.keys_for(name):
            for relation in self.by_key.get(key, []):
                if relation.id not in seen:
                    seen.add(relation.id)
                    rows.append(relation)
        if not rows and name:
            # Tolerate title prefixes ("President Hamid Karzai") and spelling
            # variants without turning this into global vector ER.
            for relation in self.relations:
                subject = _endpoint_name(relation, "subject")
                obj = _endpoint_name(relation, "object")
                if name_matches(name, subject) or name_matches(name, obj):
                    rows.append(relation)
        rows.sort(key=lambda relation: (-relation.confidence, relation.id))
        return rows

    def search_relations(self, question: str, limit: int = 8,
                         min_overlap: int = 2,
                         anchors: list[str] | None = None
                         ) -> list[tuple[float, RelationAssertion]]:
        """Find relation assertions whose own text overlaps the question.

        This is a bounded lexical seed search, not a global entity resolver.
        It lets a plan start from a relation that mentions an address, a role
        phrase, or a title even when the question does not contain a clean
        entity surface.  Known anchors and capitalized question terms get
        extra weight so a generic role word such as ``governor`` cannot hijack
        the seed set.
        """
        query_terms = content_terms(question)
        if not query_terms:
            return []
        anchor_terms = content_terms(" ".join(anchors or []))
        proper_terms = {
            _stem(token)
            for token in _TOKEN_RE.findall(question)
            if token[:1].isupper() and token.lower() not in STOPWORDS
            and token.lower() not in _QUESTION_WORDS
        }
        scored: list[tuple[float, RelationAssertion]] = []
        for relation in self.relations:
            subject = _endpoint_name(relation, "subject") or ""
            obj = _endpoint_name(relation, "object") or ""
            value, _value_type = _endpoint_value(relation)
            predicate = relation.predicate_norm or relation.predicate_raw
            fields = " ".join(part for part in (subject, predicate, obj, value)
                              if part)
            field_terms = content_terms(fields)
            overlap = query_terms & field_terms
            if len(overlap) < min_overlap:
                continue
            anchor_overlap = anchor_terms & field_terms
            proper_overlap = proper_terms & field_terms
            if not anchor_overlap and not proper_overlap:
                continue
            predicate_overlap = predicate_match_score(predicate, question)
            score = min(
                1.0,
                0.055 * len(overlap)
                + 0.08 * len(anchor_overlap)
                + 0.08 * len(proper_overlap)
                + 0.12 * predicate_overlap,
            )
            scored.append((score, relation))
        scored.sort(key=lambda pair: (-pair[0], pair[1].id))
        return scored[:limit]


    def _predicate_weight(self, predicate: str | None) -> float:
        key = normalize_surface(predicate)
        df = self.predicate_df.get(key, 0)
        # Rare predicates are more informative; generic ones stay near zero.
        return 1.0 / (1.0 + math.log(1.0 + df))

    def hops(self, name: str | None, intent: str | None,
             question_terms: set[str] | None = None,
             used_relation_ids: set[str] | None = None,
             limit: int = 6) -> list[RelationHop]:
        if not name:
            return []
        used = used_relation_ids or set()
        question_terms = question_terms or set()
        rows: list[RelationHop] = []
        for relation in self.relations_for(name):
            if relation.id in used:
                continue
            predicate = relation.predicate_norm or relation.predicate_raw
            match = predicate_match_score(predicate, intent)
            if match < 0.25:
                continue
            subject = _endpoint_name(relation, "subject")
            obj_name = _endpoint_name(relation, "object")
            value, value_type = _endpoint_value(relation)
            if name_matches(name, subject):
                to_name, direction = obj_name, "forward"
            elif obj_name and name_matches(name, obj_name):
                to_name, direction = subject, "reverse"
            else:
                continue
            if not to_name and not value:
                continue
            endpoint_bonus = 0.0
            if to_name and content_terms(to_name) & question_terms:
                endpoint_bonus = 0.12
            score = min(
                1.0,
                match * 0.78
                + self._predicate_weight(predicate) * 0.16
                + endpoint_bonus,
            )
            rows.append(RelationHop(
                relation=relation,
                from_name=name,
                to_name=to_name,
                to_value=value,
                to_value_type=value_type,
                predicate=relation.predicate_raw,
                direction=direction,
                score=score,
            ))
        rows.sort(key=lambda hop: (-hop.score, hop.relation.id))
        return rows[:limit]

    def value_hops(self, name: str | None, value_type: str,
                   limit: int = 4) -> list[RelationHop]:
        """Typed value edges for nationality/date/count lookups.

        Copula predicates such as ``was a`` carry no lexical relation signal,
        but their object is typed as ``country``.  A typed lookup can use that
        endpoint type without adding a dataset-specific predicate table.
        """
        if not name or not value_type:
            return []
        wanted = value_type.lower()
        rows: list[RelationHop] = []
        for relation in self.relations_for(name):
            subject = _endpoint_name(relation, "subject")
            obj_name = _endpoint_name(relation, "object")
            value, endpoint_type = _endpoint_value(relation)
            if not value or (endpoint_type or "").lower() != wanted:
                continue
            if not name_matches(name, subject):
                continue
            rows.append(RelationHop(
                relation=relation,
                from_name=name,
                to_name=None,
                to_value=value,
                to_value_type=endpoint_type,
                predicate=relation.predicate_raw,
                direction="forward",
                score=0.9,
            ))
        rows.sort(key=lambda hop: (-hop.score, hop.relation.id))
        return rows[:limit]

    def kinship_hops(self, name: str | None, kind: str,
                     limit: int = 2) -> list[RelationHop]:
        """Direction-aware parent/spouse lookup for explicit kinship questions.

        Open IE predicates encode direction in the endpoint order: ``son of``
        goes child -> parent, while ``father of`` goes parent -> child.  A plain
        lexical hop can therefore return the wrong generation.  This method
        checks the predicate pattern and the anchor's endpoint before choosing
        the other endpoint.
        """
        if not name:
            return []
        rows: list[RelationHop] = []
        spouse_re = re.compile(
            r"\b(?:wife|husband|spouse|consort|married|marriage|wed|wedding)\b",
            re.I,
        )
        child_to_parent_re = re.compile(
            r"\b(?:son|daughter|child|born\s+to)\b", re.I
        )
        parent_to_child_re = re.compile(
            r"\b(?:father|mother|parent)\b", re.I
        )
        for relation in self.relations_for(name):
            predicate = relation.predicate_raw or relation.predicate_norm or ""
            subject = _endpoint_name(relation, "subject")
            obj_name = _endpoint_name(relation, "object")
            if kind == "spouse":
                if not spouse_re.search(predicate):
                    continue
                if _kinship_name_matches(name, subject) and obj_name:
                    to_name, direction = obj_name, "forward"
                elif obj_name and _kinship_name_matches(name, obj_name):
                    to_name, direction = subject, "reverse"
                else:
                    continue
            elif kind == "parent":
                if child_to_parent_re.search(predicate) \
                        and _kinship_name_matches(name, subject) and obj_name:
                    to_name, direction = obj_name, "forward"
                elif parent_to_child_re.search(predicate) \
                        and obj_name and _kinship_name_matches(name, obj_name):
                    to_name, direction = subject, "reverse"
                else:
                    continue
            elif kind == "child":
                if parent_to_child_re.search(predicate) \
                        and _kinship_name_matches(name, subject) and obj_name:
                    to_name, direction = obj_name, "forward"
                elif child_to_parent_re.search(predicate) \
                        and obj_name and _kinship_name_matches(name, obj_name):
                    to_name, direction = subject, "reverse"
                else:
                    continue
            else:
                continue
            rows.append(RelationHop(
                relation=relation,
                from_name=name,
                to_name=to_name,
                to_value=None,
                to_value_type=None,
                predicate=predicate,
                direction=direction,
                score=0.85,
            ))
        rows.sort(key=lambda hop: (-hop.score, hop.relation.id))
        return rows[:limit]


@dataclass
class PlanPath:
    """One bounded chain discovered by the relation planner."""

    start: str
    hops: list[RelationHop]
    score: float
    terminal_value: str | None = None
    terminal_type: str | None = None

    def as_payload(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "score": round(self.score, 4),
            "hops": [hop.as_payload() for hop in self.hops],
            "terminal_value": self.terminal_value,
            "terminal_type": self.terminal_type,
        }


def _kinship_name_matches(name: str | None, endpoint: str | None) -> bool:
    if not name or not endpoint:
        return False
    if name_matches(name, endpoint):
        return True
    left = content_terms(name)
    right = content_terms(endpoint)
    if not left or not right:
        return False
    short, long = (left, right) if len(left) <= len(right) else (right, left)
    if len(short) == 1:
        token = next(iter(short))
        return len(token) >= 5 and token in long
    return short <= long


def _terminal_type_conflict(answer_type: str | None, hop: RelationHop) -> bool:
    """Structural guard at the terminal edge only.

    A date value cannot answer a place/organization/country question, and a
    place value cannot answer a date question.  Keeping this at the last hop
    preserves intermediate date hops that are legitimately used as qualifiers.
    """
    if not answer_type:
        return False
    value_type = (hop.to_value_type or "").lower()
    if not value_type:
        return False
    if answer_type in {"place", "organization", "country", "number", "count"}:
        return value_type in {"date", "number"} if answer_type != "number" \
            else value_type in {"date", "place", "country"}
    if answer_type == "date":
        return value_type in {"place", "country"}
    return False


def _type_fit(answer_type: str | None, hop: RelationHop) -> float:
    """Reward a terminal edge whose value type matches the requested answer.

    This is a soft ranking feature, not a hard schema: open IE has no place
    type, so a ``born in`` edge (entity endpoint) must still be able to satisfy
    a place question, while a ``born on`` edge (date value) should not win it.
    """
    if not answer_type or hop is None:
        return 0.0
    predicate = (hop.predicate or "").lower()
    value_type = (hop.to_value_type or "").lower()
    if answer_type == "place":
        if value_type == "date":
            return -0.45
        if re.search(
            r"\b(?:born|died|live|lived|resid|base|locat|work|stud|educat|"
            r"raise|grow)\w*\s+(?:in|at|near|from)\b",
            predicate,
        ):
            return 0.25
        if value_type in {"country", "text"}:
            return 0.12
        if value_type == "number":
            return -0.25
        return 0.0
    if answer_type == "date":
        if value_type == "date":
            return 0.30
        if re.search(r"\bon\b", predicate):
            return 0.08
        if re.search(r"\bin\b", predicate) and value_type != "date":
            return -0.15
        return 0.0
    if answer_type == "organization":
        if re.search(
            r"\b(stud|educat|work|employ|affiliat|member|serve|direct)\w*",
            predicate,
        ):
            return 0.25
        if value_type in {"country", "place", "date", "number"}:
            return -0.20
        return 0.0
    if answer_type == "country":
        if value_type == "country":
            return 0.35
        if re.search(r"\b(from|citizen|nationality|country|was a|is a)\b",
                     predicate):
            return 0.10
        if value_type == "date":
            return -0.30
        return 0.0
    return 0.0


def find_paths(index: RelationIndex, starts: list[str], question: str,
               max_depth: int = 3, beam: int = 3,
               max_paths: int = 3,
               answer_terms: set[str] | None = None,
               entity_text: dict[str, str] | None = None,
               answer_type: str | None = None) -> list[PlanPath]:
    """Beam-search bounded relation paths from known entity surfaces.

    A path is scored by predicate/question overlap and by how many question
    concepts its endpoints cover.  The search never invents edges and never
    traverses more than ``max_depth`` hops.  Optional ``entity_text`` lets the
    planner reward a terminal entity whose evidence chunk contains the
    requested attribute (for example a spouse's name mentioned only in prose).
    """
    question_terms = content_terms(question)
    answer_terms = answer_terms or set()
    entity_text = entity_text or {}
    states: list[PlanPath] = [
        PlanPath(start=start, hops=[], score=0.0) for start in starts if start
    ]
    finished: list[PlanPath] = []
    for _depth in range(max_depth):
        next_states: list[PlanPath] = []
        for state in states:
            current = state.hops[-1].to_name if state.hops else state.start
            if state.hops and state.hops[-1].to_value is not None:
                finished.append(state)
                continue
            used = {hop.relation.id for hop in state.hops}
            visited = {hop.from_name for hop in state.hops}
            if state.hops and state.hops[-1].to_name:
                visited.add(state.hops[-1].to_name)
            hops = index.hops(current, question, question_terms=question_terms,
                              used_relation_ids=used, limit=6)
            for hop in hops:
                if hop.score < 0.3:
                    continue
                if hop.to_name and any(name_matches(hop.to_name, seen)
                                       for seen in visited):
                    continue
                path = PlanPath(
                    start=state.start,
                    hops=[*state.hops, hop],
                    score=state.score + hop.score,
                    terminal_value=hop.to_value,
                    terminal_type=hop.to_value_type,
                )
                if hop.to_value is not None:
                    finished.append(path)
                else:
                    next_states.append(path)
        if not next_states:
            break
        next_states.sort(key=lambda path: (-path.score, len(path.hops)))
        states = next_states[:beam]
    for state in states:
        if state.hops:
            finished.append(state)
    finished = [
        path for path in finished
        if path.hops and not _terminal_type_conflict(
            answer_type, path.hops[-1]
        )
    ]
    for path in finished:
        if not path.hops:
            continue
        terminal_text = ""
        last = path.hops[-1]
        if last.to_name:
            terminal_text = entity_text.get(last.to_name, "")
        elif last.to_value:
            terminal_text = last.to_value
        terminal_terms = content_terms(terminal_text)
        path.score += 0.35 * len(answer_terms & terminal_terms)
        path.score += _type_fit(answer_type, last)
        path.score -= 0.12 * len(path.hops)
    finished.sort(key=lambda path: (-path.score, -len(path.hops)))
    return finished[:max_paths]
