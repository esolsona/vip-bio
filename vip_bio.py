"""
VIP-Bio core: verifiable inference provenance.

For each inference over a biomedical knowledge base, VIP-Bio captures a
*retrieval provenance record* and binds it into a signed inference receipt. The
receipt lets a third party verify, without trusting the operator, exactly which
source cards (and which versions of them) were placed in the model's context to
produce a given answer.

Scope (stated honestly, as in the paper):
  * VIP-Bio guarantees RETRIEVAL provenance: which sources entered the context,
    pinned by content hash and version, bound to the answer and model identity,
    under an operator signature that is tamper-evident.
  * VIP-Bio does NOT claim INFLUENCE provenance: that a retrieved source
    actually determined the answer. An LLM may ignore a retrieved chunk or draw
    on parametric knowledge. Influence attribution is out of scope / future work.

Cryptographic design reuses the BHDAM-R pattern: a canonical record + an Ed25519
signature over it, with an independent verifier that recomputes the bound hashes
rather than only checking the signature.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(obj) -> bytes:
    """Deterministic JSON serialisation for signing/verifying."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def card_sha256(doc_id: str, version: int, text: str) -> str:
    """Content hash of a source record: sha256(doc_id || 0 || version || 0 || text).
    This is the ONLY way a verifier obtains a record hash: by recomputing it from
    the record's text. It never accepts a precomputed hash from the caller."""
    h = hashlib.sha256()
    h.update(doc_id.encode()); h.update(b"\x00")
    h.update(str(version).encode()); h.update(b"\x00")
    h.update(text.encode())
    return h.hexdigest()


def corpus_snapshot_sha256(cards: list) -> str:
    """Hash over the ordered (doc_id, version, content-hash) of every record,
    with each content hash recomputed from the record text."""
    h = hashlib.sha256()
    for c in cards:
        h.update(c["doc_id"].encode()); h.update(b"\x00")
        h.update(str(c["version"]).encode()); h.update(b"\x00")
        h.update(card_sha256(c["doc_id"], c["version"], c["text"]).encode()); h.update(b"\x00")
    return h.hexdigest()


@dataclass
class SourceRef:
    """A single retrieved source pinned in the provenance record."""
    doc_id: str
    version: int
    sha256: str          # content hash of the exact card version used
    rank: int            # retrieval rank (1 = top)
    score: float         # retrieval score

    def to_dict(self) -> dict:
        return {"doc_id": self.doc_id, "version": self.version,
                "sha256": self.sha256, "rank": self.rank,
                "score": round(self.score, 6)}


@dataclass
class ProvenanceReceipt:
    """Signed, verifiable record binding an answer to its retrieval provenance."""
    query_sha256: str
    answer_sha256: str
    sources: list            # list[SourceRef.to_dict()]
    model_id: str
    model_version: str
    gen_params_sha256: str
    retriever_id: str
    corpus_snapshot_sha256: str   # hash over the corpus state at inference time
    issued_utc: float
    operator_id: str
    signature_hex: str = ""

    def signable(self) -> dict:
        """The exact object that is signed (excludes the signature itself)."""
        return {
            "query_sha256": self.query_sha256,
            "answer_sha256": self.answer_sha256,
            "sources": self.sources,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "gen_params_sha256": self.gen_params_sha256,
            "retriever_id": self.retriever_id,
            "corpus_snapshot_sha256": self.corpus_snapshot_sha256,
            "issued_utc": self.issued_utc,
            "operator_id": self.operator_id,
        }

    def to_dict(self) -> dict:
        d = self.signable()
        d["signature_hex"] = self.signature_hex
        return d


class ProvenanceSigner:
    """Operator-side: builds and signs inference receipts."""

    def __init__(self, operator_id: str, signing_key: Ed25519PrivateKey | None = None):
        self.operator_id = operator_id
        self.signing_key = signing_key or Ed25519PrivateKey.generate()

    def public_key(self) -> Ed25519PublicKey:
        return self.signing_key.public_key()

    def issue(self, *, query: str, answer: str, sources: list[SourceRef],
              model_id: str, model_version: str, gen_params: dict,
              retriever_id: str, corpus_snapshot_sha256: str) -> ProvenanceReceipt:
        receipt = ProvenanceReceipt(
            query_sha256=sha256_hex(query.encode()),
            answer_sha256=sha256_hex(answer.encode()),
            sources=[s.to_dict() for s in sources],
            model_id=model_id,
            model_version=model_version,
            gen_params_sha256=sha256_hex(_canonical(gen_params)),
            retriever_id=retriever_id,
            corpus_snapshot_sha256=corpus_snapshot_sha256,
            issued_utc=round(time.time(), 3),
            operator_id=self.operator_id,
        )
        sig = self.signing_key.sign(_canonical(receipt.signable()))
        receipt.signature_hex = sig.hex()
        return receipt


def verify_receipt(receipt: ProvenanceReceipt, operator_pub: Ed25519PublicKey,
                   *, query: str | None = None, answer: str | None = None,
                   records: list | None = None, corpus: list | None = None) -> dict:
    """Verification of an inference receipt that RECOMPUTES rather than trusts.

    Checks, each reported separately:
      signature      Ed25519 signature over the canonical receipt.
      query_match    sha256(query) recomputed from the supplied query text.
      answer_match   sha256(answer) recomputed from the supplied answer text.
      sources_intact every cited source is present among `records` (a list of
                     dicts with doc_id, version, text) at the cited version, and
                     its content hash RECOMPUTED FROM ITS TEXT equals the pinned
                     hash. A record whose text was edited after issuance, or
                     presented at a different version, fails here.
      snapshot_match the corpus snapshot hash recomputed from `corpus` (the full
                     list of records with text) equals the pinned snapshot.

    The verifier is never given a hash by the caller; it derives every hash from
    text it is handed. What this establishes is that the receipt, the answer and
    the cited records are unchanged since issuance and consistent with each
    other. What it does NOT establish on its own is that the operator was honest
    at issuance: the receipt is a signed, tamper-evident commitment by the
    operator, and binding that commitment to a time and to a log the operator
    does not control is the role of the external anchor (see anchor.py)."""
    result = {"signature": False, "query_match": None, "answer_match": None,
              "sources_intact": None, "snapshot_match": None, "ok": False}
    try:
        operator_pub.verify(bytes.fromhex(receipt.signature_hex),
                            _canonical(receipt.signable()))
        result["signature"] = True
    except Exception:
        return result
    if query is not None:
        result["query_match"] = (sha256_hex(query.encode()) == receipt.query_sha256)
    if answer is not None:
        result["answer_match"] = (sha256_hex(answer.encode()) == receipt.answer_sha256)
    if records is not None:
        by_key = {(r["doc_id"], r["version"]): r for r in records}
        intact = True
        for s in receipt.sources:
            rec = by_key.get((s["doc_id"], s["version"]))
            if rec is None or card_sha256(rec["doc_id"], rec["version"], rec["text"]) != s["sha256"]:
                intact = False
                break
        result["sources_intact"] = intact
    if corpus is not None:
        result["snapshot_match"] = (corpus_snapshot_sha256(corpus) == receipt.corpus_snapshot_sha256)
    checks = [v for v in (result["signature"], result["query_match"], result["answer_match"],
                          result["sources_intact"], result["snapshot_match"]) if v is not None]
    result["ok"] = all(checks)
    return result

    # 2) query / answer binding
    if query is not None:
        result["query_match"] = (sha256_hex(query.encode()) == receipt.query_sha256)
    if answer is not None:
        result["answer_match"] = (sha256_hex(answer.encode()) == receipt.answer_sha256)

    # 3) source integrity: each cited source still hashes to the pinned value
    if cards_by_key is not None:
        intact = True
        for s in receipt.sources:
            key = (s["doc_id"], s["version"])
            if key not in cards_by_key or cards_by_key[key] != s["sha256"]:
                intact = False
                break
        result["sources_intact"] = intact

    checks = [v for v in (result["signature"], result["query_match"],
                          result["answer_match"], result["sources_intact"])
              if v is not None]
    result["ok"] = all(checks)
    return result
