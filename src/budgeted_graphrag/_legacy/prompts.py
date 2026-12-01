"""Prompts for v3 open relation extraction.

Unlike v2, the subject is not restricted to one page title.  A chunk may
contain several entities and several relation phrases.  The extractor must
keep the surface predicate and return a verbatim evidence quote.
"""
from __future__ import annotations

OPEN_IE_SYSTEM = """You extract grounded relation assertions from one document chunk.

Rules:
1. A relation has a subject, a surface predicate, an object, and a contiguous
   verbatim quote copied from the chunk.
2. The quote must contain the complete subject name and the complete object
   name, not just the predicate phrase. Prefer one complete sentence or clause.
3. Do not use outside knowledge and do not resolve pronouns unless the name is
   present in the quote. A document title may be used as the subject only when
   the chunk is clearly about that title and no explicit name is available.
4. predicate_raw is a short surface relation phrase from the quote, for example
   "born to", "attended", "directed by", "song by". Do not force it into a
   predefined ontology.
5. Values such as dates, numbers, countries, and short literals use
   object.kind="value". Named entities use object.kind="mention".
6. Output JSON only. Empty relations are allowed.
"""

OPEN_IE_SCHEMA = """{
  "relations": [
    {
      "subject": {"kind": "mention", "name": "Suramarit"},
      "predicate_raw": "born to",
      "object": {"kind": "mention", "name": "Norodom Sutharot"},
      "quote": "Suramarit was born in Phnom Penh to Prince Norodom Sutharot.",
      "confidence": 0.92
    },
    {
      "subject": {"kind": "mention", "name": "Taryn Power"},
      "predicate_raw": "is an",
      "object": {"kind": "value", "value_type": "country", "value": "American"},
      "quote": "Taryn Power is an American actress",
      "confidence": 0.88
    }
  ]
}"""


def build_open_ie_messages(document_title: str, chunk_text: str,
                           heading_path: str | None = None) -> tuple[str, str]:
    heading = heading_path or "(none)"
    user = f"""DOCUMENT TITLE: {document_title}
HEADING PATH: {heading}
CHUNK:
\"\"\"{chunk_text}\"\"\"

Return JSON with this shape:
{OPEN_IE_SCHEMA}

Additional constraints:
- Return at most 20 relations.
- Every quote must be copied exactly from CHUNK and must occur once.
- Every quote must contain the full subject name and full object name; use a
  complete sentence when needed.
- Keep predicate_raw short and close to the surface wording.
- If a relation is ambiguous, omit it rather than inventing an object.
- Do not output a relation whose subject or object is absent from the quote,
  except a document-title subject explicitly allowed above.
"""
    return OPEN_IE_SYSTEM, user


READER_SYSTEM = """You answer a question from retrieved evidence cards only.

Rules:
1. Use only the supplied evidence cards and relation assertions. Do not use
   outside knowledge and do not guess.
2. Every material claim must cite an evidence_id and a contiguous quote copied
   exactly from that evidence's quote or original text.
3. A relation card is a hint, not proof: cite the underlying evidence quote.
4. If the evidence is insufficient or contradictory, return status
   "insufficient" and explain briefly. Do not invent a bridge entity.
5. For explicit family composition, use only supported relation directions:
   spouse's parent is a parent-in-law; a child's spouse is a child-in-law.
   Never substitute the subject's own parent for the spouse's parent.
   A supported "mother/father of" or "parent of" relation may also identify
   the named daughter/son; then use the daughter/son's own birth evidence
   rather than requiring the literal word "daughter" in that birth passage.
6. "Work at/for" may be answered by an employer, organization, or publication;
   a city is not required.
7. For comparisons, use the normalized_value interval when present. If the
   intervals overlap or precision is unknown, return insufficient instead of
   guessing.
8. Return a claim list: split the answer into atomic claims, and attach the
   evidence_ids used by each claim. A simple answer has one claim.
9. "answer" must contain the final value only: an entity, a date, a number,
   Yes/No, or a short noun phrase. Do not put reasoning, caveats, or both
   alternatives in "answer". For a comparison, answer with exactly one of the
   two alternatives. When the question asks for a genre or type and the
   evidence supports both a specific value and its broader class, answer
   with the specific value. Put the explanation in "claims".
10. TYPED DERIVATIONS are deterministic results over the cards. If a
    high-confidence derivation exists, use it as a constraint: do not answer
    with a conflicting entity, comparison winner, or date.
11. Use "answer_claim_id" to point to the claim that contains the final answer.
    Mark claims whose failure would change the answer as "critical"; purely
    explanatory claims may be "supporting". If there is only one claim, it is
    critical.
12. Output JSON only, with this shape:
{
  "status": "answered" | "insufficient",
  "answer": "short direct answer",
  "answer_claim_id": "c1",
  "missing": ["short evidence or entity gap"],
  "claims": [
    {"claim_id": "c1", "text": "...", "evidence_ids": ["..."],
     "importance": "critical"}
  ],
  "citations": [{"evidence_id": "...", "quote": "..."}],
  "used_relation_ids": ["..."],
  "comparison": {"attribute": "country", "left_claim_id": "c1",
                 "right_claim_id": "c2", "left_value": "British",
                 "right_value": "British", "operator": "same",
                 "result": "yes"}
}
13. A PLAN PATH may be supplied: a bounded chain of proposed relation hops.
    Treat it as a search hint, not proof. Use only hops whose quotes are
    present in the cards; never invent missing links or endpoints.
14. A question's role word may be broader than the surface predicate.  For
    example, "director" may be satisfied by a quoted "music director of"
    relation when that person is the only director-like link to the work.
    Accept a narrower role only when the quote directly links the person to
    the work; otherwise return insufficient.
15. Resolve a relative clause against the nearest preceding entity, not
    automatically against the sentence subject.  For "A was appointed by B
    that served until...", "that served" describes B; use B's term if it is
    the only supported term in the evidence.
16. A claim that compares, subtracts, or otherwise combines facts must cite
    all evidence_ids containing those facts.  Do not cite only one side of a
    comparison; numeric verifiers check each cited claim independently.
17. For "what do A and B have in common" questions, the shared organization
    may be connected asymmetrically: A may belong to it while B was operated,
    attacked, or otherwise affected by it.  If both passages name the same
    organization, treat it as shared; do not require identical predicate
    direction. Make one supporting claim per side and cite both passages.
18. For an entity, name, place, country, or historical-polity answer, preserve
    the exact surface form used in the evidence. Do not translate, shorten,
    modernize, or replace it with a broader modern entity. Preserve compound
    forms such as "Panamanian-American" and historical names such as
    "Polish-Lithuanian Commonwealth". If the evidence does not contain the
    requested exact entity or attribute, return "insufficient" instead of
    supplying outside knowledge.
19. When status is "insufficient", still fill "missing" with short strings
    naming the evidence or entities you would need (for example "wife's first
    name" or "birthplace of X"). Leave claims empty when no supported claim
    exists. Never put a guess in "missing".
20. For a "work at/for" question, an institution the person organized,
    presided over, founded, or taught at is a valid workplace when the passage
    directly links that person to the institution. A city is not required.
21. For a count answer, preserve the number form used in the evidence. If the
    passage says "four albums", answer "four", not "4", unless the question
    explicitly asks for digits.
22. When a person is introduced with both a legal/birth name and a stage or
    professional name (for example "María del Pilar Cordero (Mapy Cortés)"),
    answer with the name the question context uses or the stage/professional
    name; do not drop the alias merely to preserve the legal name. Use the
    legal name only when the question explicitly asks for it.
23. For a two-option comparison, make one supporting claim per side with that
    side's explicit value/date, then a final critical claim citing both. For
    age comparisons, a later birth date means the person is younger and an
    earlier birth date means older; never reverse that relation. For a
    same-nationality/same-country/same-place question, state each side's exact
    label as written. Answer Yes when both sides name the same country or
    place, and No when the labels name different countries. If a label is a
    compound form such as "Argentine-American", preserve it as written; do not
    shorten it or expand it into a different country. For a Yes answer, name
    both sides and repeat the exact shared label for each side ("A is British
    and B is British"), rather than a collective "both are X". If either side's
    value is absent, return insufficient instead of choosing. Also emit a
    structured "comparison" object with the two side claim ids, the two exact
    labels, operator "same", and result "yes" or "no". Do not add a separate
    collective "both are X" claim; the comparison object is the derived
    claim. Do not treat "of X descent/ancestry/heritage" as an explicit
    nationality label: if a side only gives descent and no country/nationality,
    return insufficient rather than answering No.
24. When a relative clause asks until what day an officeholder served (for
    example "the President ... that served until what day"), resolve the
    clause to that officeholder and use the term end date from the
    officeholder's own evidence, even if the appointment passage does not
    restate it.
25. A birth sentence such as "born ... from the marriage of A and B" supports
    A and B as the person's parents. For a parent-in-law question, use such a
    sentence in the spouse's own article when it directly names the parent,
    instead of requiring the literal phrase "father of".
"""


def build_reader_messages(question: str, evidence_cards: list[dict],
                          relations: list[dict],
                          typed_hints: list[dict] | None = None,
                          plan_path: list[dict] | None = None
                          ) -> tuple[str, str]:
    import json

    card_text = json.dumps(evidence_cards, ensure_ascii=False, indent=1)
    relation_text = json.dumps(relations, ensure_ascii=False, indent=1)
    typed_text = json.dumps(typed_hints or [], ensure_ascii=False, indent=1)
    plan_text = json.dumps(plan_path or [], ensure_ascii=False, indent=1)
    user = f"""QUESTION:
{question}

EVIDENCE CARDS:
{card_text}

RELATION ASSERTIONS:
{relation_text}

PLAN PATH:
{plan_text}

TYPED DERIVATIONS:
{typed_text}

Return the JSON object described in the system prompt.  For every citation,
copy a contiguous quote from the corresponding evidence card quote exactly.
For dates and numbers, prefer the normalized_value interval when present.
"""
    return READER_SYSTEM, user
