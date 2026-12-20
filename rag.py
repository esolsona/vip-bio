"""
VIP-Bio retrieval-augmented generation layer.

This module provides the RAG pipeline that VIP-Bio wraps with verifiable
provenance. It is deliberately model-agnostic:

  * Retrieval uses a deterministic TF-IDF vector space over the corpus. This is
    a real retriever (genuine ranking, reproducible byte-for-byte) and is
    sufficient to demonstrate and evaluate retrieval provenance, which is what
    VIP-Bio certifies. A production deployment would swap in dense embeddings
    (e.g. a biomedical sentence encoder) without changing the provenance layer.

  * Generation is pluggable. The default `ExtractiveGenerator` composes an answer
    from the retrieved cards (no external model, fully reproducible). A real
    sovereign deployment passes an `LLMGenerator` wrapping a local model such as
    BioMistral-7B; the provenance receipt is identical either way because it
    binds the *inputs* (query, retrieved sources, model identity, params) and
    the *output* (answer), not the model internals.

The corpus snapshot hash lets a receipt pin the exact corpus state used.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass


_TOKEN = re.compile(r"[A-Za-z0-9\-]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


@dataclass
class RetrievedCard:
    doc_id: str
    version: int
    sha256: str
    text: str
    rank: int
    score: float


class TfidfRetriever:
    """Deterministic TF-IDF retriever over the corpus cards."""

    def __init__(self, cards: list[dict]):
        self.cards = cards
        self.N = len(cards)
        self._docs = [tokenize(c["text"]) for c in cards]
        # document frequencies
        df = Counter()
        for toks in self._docs:
            for t in set(toks):
                df[t] += 1
        self.idf = {t: math.log((self.N + 1) / (df_t + 1)) + 1.0
                    for t, df_t in df.items()}
        # precompute tf-idf vectors (as dicts) and norms
        self._vecs = [self._vec(toks) for toks in self._docs]
        self._norms = [math.sqrt(sum(w * w for w in v.values())) or 1.0
                       for v in self._vecs]

    def _vec(self, toks: list[str]) -> dict:
        tf = Counter(toks)
        return {t: (c / len(toks)) * self.idf.get(t, 0.0) for t, c in tf.items()}

    def corpus_snapshot_sha256(self) -> str:
        """Hash over the ordered (doc_id, version, sha256) of every card."""
        h = hashlib.sha256()
        for c in self.cards:
            h.update(c["doc_id"].encode()); h.update(b"\x00")
            h.update(str(c["version"]).encode()); h.update(b"\x00")
            h.update(c["sha256"].encode()); h.update(b"\x00")
        return h.hexdigest()

    def retrieve(self, query: str, k: int = 4) -> list[RetrievedCard]:
        qv = self._vec(tokenize(query))
        qn = math.sqrt(sum(w * w for w in qv.values())) or 1.0
        scored = []
        for i, (v, n) in enumerate(zip(self._vecs, self._norms)):
            # cosine similarity
            dot = sum(qv.get(t, 0.0) * w for t, w in v.items())
            scored.append((dot / (qn * n), i))
        scored.sort(key=lambda x: (-x[0], x[1]))  # deterministic tie-break by index
        out = []
        for rank, (score, i) in enumerate(scored[:k], 1):
            c = self.cards[i]
            out.append(RetrievedCard(c["doc_id"], c["version"], c["sha256"],
                                     c["text"], rank, score))
        return out


class ExtractiveGenerator:
    """Reproducible, model-free generation: composes an answer from retrieved
    cards. Stands in for a local LLM so the pipeline runs deterministically; the
    provenance receipt is unaffected by the choice of generator."""
    model_id = "vip-extractive"
    model_version = "1.0"

    def gen_params(self) -> dict:
        return {"mode": "extractive", "sentences_per_source": 2}

    def generate(self, query: str, retrieved: list[RetrievedCard]) -> str:
        if not retrieved:
            return "No relevant internal records were found for this query."
        parts = [f"Based on {len(retrieved)} internal record(s):"]
        for rc in retrieved:
            # take the first two sentences of the card as the grounded snippet
            sents = re.split(r"(?<=[.])\s+", rc.text)
            snippet = " ".join(sents[:2])
            parts.append(f"[{rc.doc_id} v{rc.version}] {snippet}")
        return "\n".join(parts)


class LLMGenerator:
    """Adapter for a real local model (e.g. BioMistral-7B). Not used in the
    reproducible sandbox run; shown so the pipeline is drop-in for production.
    The caller provides a `complete(prompt)->str` callable and model identity."""
    def __init__(self, complete, model_id: str, model_version: str,
                 params: dict | None = None):
        self._complete = complete
        self.model_id = model_id
        self.model_version = model_version
        self._params = params or {}

    def gen_params(self) -> dict:
        """The REAL generation parameters, recorded in the receipt."""
        return {"mode": "llm", **self._params}

    def generate(self, query: str, retrieved: list[RetrievedCard]) -> str:
        context = "\n\n".join(f"[{rc.doc_id} v{rc.version}]\n{rc.text}"
                              for rc in retrieved)
        prompt = (f"You are a biomedical knowledge assistant. Answer the question "
                  f"using ONLY the internal records provided. Cite record IDs.\n\n"
                  f"Records:\n{context}\n\nQuestion: {query}\n\nAnswer:")
        return self._complete(prompt)
