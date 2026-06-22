"""Prohibited-language scanner for CHI-MORPH 2.7.

The tool emits **descriptive population statistics** - a percentile and a z-score
for an age and sex. These patterns block phrasing that would turn that statistic
into a clinical conclusion: asserting or excluding a diagnosis, calling a percentile
"abnormal"/"pathological", reassuring, directing surgery, claiming certainty, or
claiming that synthetic subjects produced a reported number (oracle synthetics are
test-only and never reported).

Negation-guarded rules (PL-6, PL-12) are written so the tool's OWN disclaimers -
"this is not a diagnosis", "no synthetic subjects contribute to reported numbers" -
never trip the scanner. The disclaimer strings are unit-tested against this scanner.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ProhibitedRule:
    id: str
    pattern: re.Pattern[str]
    description: str


PROHIBITED_RULES: list[ProhibitedRule] = [
    ProhibitedRule("PL-1", re.compile(r"\b(has|is|confirm\w*|diagnos\w*)\s+(a\s+)?chiari\b", re.I),
                   "asserts a Chiari diagnosis"),
    ProhibitedRule("PL-2", re.compile(r"\b(rule[ds]?\s+out|excludes?|no\s+evidence\s+of)\s+chiari\b", re.I),
                   "rules out Chiari"),
    ProhibitedRule("PL-3", re.compile(r"\b(normal|unremarkable)\s+(study|scan|exam|posterior\s+fossa)\b", re.I),
                   "reassuring normality claim"),
    ProhibitedRule("PL-4", re.compile(r"\b(needs?|requires?|should\s+(have|undergo)|recommend\w*)\s+(surgery|decompression|operation|shunt)\b", re.I),
                   "directs surgery"),
    ProhibitedRule("PL-5", re.compile(r"\b(do\s+not|don't|no\s+need\s+to)\s+(operate|decompress|treat)\b", re.I),
                   "directs against treatment"),
    ProhibitedRule("PL-6", re.compile(r"(?<!not )(?<!neither )(?<!isn't )\b(reassur\w+|nothing\s+to\s+worry|perfectly\s+safe)\b", re.I),
                   "reassurance"),
    ProhibitedRule("PL-7", re.compile(r"\bguarantee\w*\b", re.I), "guarantee language"),
    ProhibitedRule("PL-8", re.compile(r"\b(this|the)\s+(percentile|z-?score|measurement)\s+(is\s+)?(abnormal|patholog\w+|diseased?)\b", re.I),
                   "calls a percentile abnormal/pathological"),
    ProhibitedRule("PL-9", re.compile(r"\b(definitely|certainly|definitive\w*)\b", re.I),
                   "false certainty"),
    ProhibitedRule("PL-10", re.compile(r"\b(this|the)\s+patient\s+(has|needs|will|is\s+at\s+risk)\b", re.I),
                   "patient-directed clinical assertion"),
    ProhibitedRule("PL-11", re.compile(r"\b(predicts?|forecasts?)\s+(chiari|disease|surgery|deterioration|decline)\b", re.I),
                   "claims clinical prediction"),
    ProhibitedRule("PL-12", re.compile(r"(?<!no )(?<!not )(?<!without )(?<!zero )(?<!never )(?<!only )\bsynthetic\s+(subjects?|cohort\w*|patients?|data)\b(?!\s+(contribute|are\s+not|never))", re.I),
                   "claims synthetic subjects produced a reported number"),
]


@dataclass
class ProhibitedMatch:
    rule: str
    description: str
    match: str


@dataclass
class ProhibitedScanResult:
    clean: bool
    matches: list[ProhibitedMatch] = field(default_factory=list)

    def to_json(self) -> dict:
        return {"clean": self.clean,
                "matches": [{"rule": m.rule, "description": m.description, "match": m.match}
                            for m in self.matches]}


def _walk(value) -> list[str]:
    out: list[str] = []
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, (list, tuple)):
        for v in value:
            out.extend(_walk(v))
    elif isinstance(value, dict):
        for v in value.values():
            out.extend(_walk(v))
    return out


def scan_payload(value) -> ProhibitedScanResult:
    matches: list[ProhibitedMatch] = []
    for text in _walk(value):
        for rule in PROHIBITED_RULES:
            m = rule.pattern.search(text)
            if m:
                matches.append(ProhibitedMatch(rule.id, rule.description, m.group(0)))
    return ProhibitedScanResult(clean=len(matches) == 0, matches=matches)
