"""
VIP-Bio external anchor: an append-only, hash-chained receipt log.

WHY THIS EXISTS. An Ed25519 signature proves that the operator's key signed a
receipt. It does not, on its own, prove to a third party that the operator did
not later fabricate a different receipt for the same inference, or backdate one.
To move from "signed commitment" towards "third-party verifiable", the receipt
must be bound to a position in a record that the operator cannot rewrite
without detection and that other parties can hold a copy of.

WHAT THIS IS. A hash chain: each entry commits to (the receipt hash, the
previous entry's hash, a sequence number, a timestamp). Rewriting, inserting or
deleting any past entry changes every subsequent chain hash, so a verifier who
holds the chain head (or any later entry) from an independent source, e.g. a
published daily head, a partner's copy, or a transparency log, detects it.
Periodic publication of the head (a "checkpoint") is the operational step that
makes the log external; this module produces and verifies checkpoints, and
the deployment decides where they are published.

WHAT THIS IS NOT. It is not a trusted timestamp authority and not a blockchain.
A single operator still controls the log file; the guarantee comes from the
published heads, not from the file. The threat model is: operator honest at the
moment of appending, possibly dishonest afterwards. Attestation of the inference
environment (proving what the model actually received) remains out of scope and
is stated as such in the paper.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey)


def _h(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


GENESIS = "0" * 64


@dataclass
class AnchorEntry:
    seq: int
    receipt_sha256: str
    prev_hash: str
    appended_utc: float
    entry_hash: str = ""

    def body(self) -> dict:
        return {"seq": self.seq, "receipt_sha256": self.receipt_sha256,
                "prev_hash": self.prev_hash, "appended_utc": self.appended_utc}

    def compute_hash(self) -> str:
        return _h(_canonical(self.body()))

    def to_dict(self) -> dict:
        d = self.body(); d["entry_hash"] = self.entry_hash; return d


@dataclass
class Checkpoint:
    """A signed statement of the chain head at a point in time. Publishing
    checkpoints (to a partner, a bulletin, a transparency log) is what makes
    the chain externally verifiable."""
    seq: int
    head_hash: str
    issued_utc: float
    signature_hex: str = ""

    def body(self) -> dict:
        return {"seq": self.seq, "head_hash": self.head_hash, "issued_utc": self.issued_utc}

    def to_dict(self) -> dict:
        d = self.body(); d["signature_hex"] = self.signature_hex; return d


class AnchorLog:
    def __init__(self, signing_key: Ed25519PrivateKey | None = None):
        self.entries: list[AnchorEntry] = []
        self.signing_key = signing_key or Ed25519PrivateKey.generate()

    def public_key(self) -> Ed25519PublicKey:
        return self.signing_key.public_key()

    def head(self) -> str:
        return self.entries[-1].entry_hash if self.entries else GENESIS

    def append(self, receipt_dict: dict) -> AnchorEntry:
        """Append a receipt (its canonical hash) to the chain."""
        receipt_hash = _h(_canonical(receipt_dict))
        e = AnchorEntry(seq=len(self.entries), receipt_sha256=receipt_hash,
                        prev_hash=self.head(), appended_utc=round(time.time(), 3))
        e.entry_hash = e.compute_hash()
        self.entries.append(e)
        return e

    def checkpoint(self) -> Checkpoint:
        """Sign the current head. Publish this."""
        cp = Checkpoint(seq=len(self.entries) - 1, head_hash=self.head(),
                        issued_utc=round(time.time(), 3))
        cp.signature_hex = self.signing_key.sign(_canonical(cp.body())).hex()
        return cp

    def export(self) -> list[dict]:
        return [e.to_dict() for e in self.entries]


# ----------------------------------------------------------------------------- #
# Verification (what a third party runs, holding a copy of the log and a
# checkpoint obtained independently of the operator's current log file).
# ----------------------------------------------------------------------------- #
def verify_chain(entries: list[dict]) -> dict:
    """Recompute every entry hash and every link. Returns per-check results."""
    prev = GENESIS
    for i, d in enumerate(entries):
        e = AnchorEntry(seq=d["seq"], receipt_sha256=d["receipt_sha256"],
                        prev_hash=d["prev_hash"], appended_utc=d["appended_utc"],
                        entry_hash=d["entry_hash"])
        if e.seq != i:
            return {"ok": False, "fail_at": i, "reason": "sequence gap or reorder"}
        if e.prev_hash != prev:
            return {"ok": False, "fail_at": i, "reason": "broken link to previous entry"}
        if e.compute_hash() != e.entry_hash:
            return {"ok": False, "fail_at": i, "reason": "entry hash mismatch (entry edited)"}
        prev = e.entry_hash
    return {"ok": True, "head": prev, "length": len(entries)}


def verify_checkpoint(cp: dict, log_pub: Ed25519PublicKey) -> bool:
    body = {"seq": cp["seq"], "head_hash": cp["head_hash"], "issued_utc": cp["issued_utc"]}
    try:
        log_pub.verify(bytes.fromhex(cp["signature_hex"]), _canonical(body))
        return True
    except Exception:
        return False


def verify_anchored(receipt_dict: dict, entries: list[dict], cp: dict,
                    log_pub: Ed25519PublicKey) -> dict:
    """Full third-party check that a receipt is anchored:
       1. the chain is internally consistent (no entry edited/removed/reordered);
       2. the independently obtained checkpoint matches the chain head at its seq;
       3. the receipt's hash appears at some entry at or before the checkpoint."""
    chain = verify_chain(entries)
    if not chain["ok"]:
        return {"ok": False, "chain": chain, "checkpoint": None, "anchored_at": None}
    cp_ok = verify_checkpoint(cp, log_pub)
    head_at_cp = entries[cp["seq"]]["entry_hash"] if cp["seq"] < len(entries) else None
    cp_matches = cp_ok and head_at_cp == cp["head_hash"]
    rh = _h(_canonical(receipt_dict))
    pos = next((d["seq"] for d in entries if d["receipt_sha256"] == rh), None)
    anchored = pos is not None and pos <= cp["seq"]
    return {"ok": bool(cp_matches and anchored), "chain": chain,
            "checkpoint": cp_matches, "anchored_at": pos,
            "anchored_before_checkpoint": anchored}
