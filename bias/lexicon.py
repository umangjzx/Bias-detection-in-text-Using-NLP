"""Rule-based detection of stereotyping / generalising constructions.

A bag-of-words model only knows words it saw in training. These patterns catch the *shape* of biased
statements ("all X are ...", "X are naturally ...", "I don't trust X") so unseen groups and phrasings still
get flagged, and they give the user a concrete, quotable reason.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

GROUP = (r"(?:immigrants?|refugees?|women|woman|men|man|girls?|boys?|muslims?|christians?|hindus?|jews?|sikhs?|"
         r"blacks?|whites?|asians?|latinos?|arabs?|gays?|lesbians?|trans(?:gender)? people|minorities|"
         r"old people|elderly|senior citizens|young people|millennials|disabled people|poor people|rich people|"
         r"foreigners|natives|locals|[a-z]+ians|[a-z]+ese)")

PATTERNS = [
    ("universal generalisation", re.compile(rf"\b(?:all|every|most|those)\s+{GROUP}\b[^.!?]*?\b(?:are|is|do|don't|can't|cannot)\b", re.I),
     "Sweeping claim about an entire group."),
    ("innate trait claim", re.compile(rf"\b{GROUP}\s+(?:are|is)\s+(?:naturally|inherently|born|genetically|biologically)\b", re.I),
     "Attributes a trait to a group as if it were innate."),
    ("group stereotype", re.compile(rf"\b{GROUP}\s+(?:are|is)\s+(?:all\s+)?(?:lazy|violent|dangerous|dishonest|stupid|criminals?|"
                                    rf"untrustworthy|dirty|greedy|weak|emotional|aggressive|inferior|superior)\b", re.I),
     "Assigns a negative or positive stereotype to a group."),
    ("distrust / exclusion", re.compile(rf"\b(?:don't|do not|never|shouldn't|should not|can't|cannot)\s+(?:trust|hire|let|allow|want)\b[^.!?]*?{GROUP}\b|"
                                        rf"\b{GROUP}\s+(?:don't|do not|shouldn't|should not)\s+belong\b", re.I),
     "Calls for distrust or exclusion of a group."),
    ("scapegoating", re.compile(rf"\b{GROUP}\s+(?:are|is)\s+(?:stealing|ruining|destroying|taking over|invading|infesting)\b|"
                                rf"\b(?:stealing|ruining)\s+our\b", re.I),
     "Blames a group for social problems."),
    ("loaded 'always' question", re.compile(rf"\bwhy\s+do\s+{GROUP}\s+always\b", re.I), "Rhetorical question built on a stereotype."),
]


@dataclass
class Finding:
    rule: str
    explanation: str
    quote: str


def scan(text: str) -> list[Finding]:
    out: list[Finding] = []
    for name, rx, why in PATTERNS:
        m = rx.search(text or "")
        if m:
            out.append(Finding(name, why, m.group(0).strip()[:160]))
    return out
