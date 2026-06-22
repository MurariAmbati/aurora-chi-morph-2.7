"""Hash-chained audit log - tamper-evident record of every governed emission.

Each emission appends a record whose hash covers the previous record's hash plus
the canonicalised payload, so any retroactive edit breaks the chain. This is the
audit substrate the G9 gate checks for ("replayable").
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

GENESIS = "0" * 64


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _hash(prev: str, payload: dict) -> str:
    return hashlib.sha256((prev + _canon(payload)).encode("utf-8")).hexdigest()


@dataclass
class AuditRecord:
    seq: int
    prev_hash: str
    this_hash: str
    kind: str
    summary: dict

    def to_json(self) -> dict:
        return {"seq": self.seq, "prev_hash": self.prev_hash, "this_hash": self.this_hash,
                "kind": self.kind, "summary": self.summary}


@dataclass
class AuditLog:
    records: list[AuditRecord] = field(default_factory=list)

    @property
    def head(self) -> str:
        return self.records[-1].this_hash if self.records else GENESIS

    def append(self, kind: str, summary: dict) -> AuditRecord:
        prev = self.head
        payload = {"kind": kind, "summary": summary, "prev": prev}
        rec = AuditRecord(len(self.records), prev, _hash(prev, payload), kind, summary)
        self.records.append(rec)
        return rec

    def verify(self) -> bool:
        prev = GENESIS
        for rec in self.records:
            payload = {"kind": rec.kind, "summary": rec.summary, "prev": prev}
            if rec.prev_hash != prev or rec.this_hash != _hash(prev, payload):
                return False
            prev = rec.this_hash
        return True

    def to_json(self) -> dict:
        return {"head": self.head, "verified": self.verify(),
                "records": [r.to_json() for r in self.records]}
