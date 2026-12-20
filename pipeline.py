"""
VIP-Bio end-to-end pipeline.

Ties the retriever, generator and provenance signer into a single call:
a query produces an answer AND a signed, independently verifiable provenance
receipt binding that answer to the exact source cards (and versions) retrieved.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

from rag import TfidfRetriever, ExtractiveGenerator, RetrievedCard
from vip_bio import ProvenanceSigner, SourceRef, verify_receipt, corpus_snapshot_sha256
from anchor import AnchorLog


@dataclass
class InferenceResult:
    answer: str
    receipt: object          # ProvenanceReceipt
    retrieved: list          # list[RetrievedCard]
    timings_ms: dict


class VIPBioPipeline:
    def __init__(self, cards: list[dict], operator_id: str = "biotech-kb-operator",
                 generator=None, signer: ProvenanceSigner | None = None,
                 retriever_id: str = "tfidf-v1"):
        self.cards = cards
        self.retriever = TfidfRetriever(cards)
        self.generator = generator or ExtractiveGenerator()
        self.signer = signer or ProvenanceSigner(operator_id)
        self.retriever_id = retriever_id
        # snapshot hash recomputed from record TEXT (same function the verifier uses)
        self._corpus_hash = corpus_snapshot_sha256(cards)
        # external anchor log: every receipt is appended; heads are checkpointed
        self.anchor = AnchorLog()

    def answer(self, query: str, k: int = 4,
               gen_params: dict | None = None) -> InferenceResult:
        # record the generator's REAL parameters plus retrieval k
        gen_params = dict(gen_params or self.generator.gen_params()); gen_params["k"] = k
        t = {}
        t0 = time.perf_counter()
        retrieved = self.retriever.retrieve(query, k=k)
        t["retrieve"] = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        answer = self.generator.generate(query, retrieved)
        t["generate"] = (time.perf_counter() - t1) * 1000

        # provenance: build + sign the receipt (this is the VIP-Bio overhead)
        t2 = time.perf_counter()
        sources = [SourceRef(rc.doc_id, rc.version, rc.sha256, rc.rank, rc.score)
                   for rc in retrieved]
        receipt = self.signer.issue(
            query=query, answer=answer, sources=sources,
            model_id=self.generator.model_id,
            model_version=self.generator.model_version,
            gen_params=gen_params, retriever_id=self.retriever_id,
            corpus_snapshot_sha256=self._corpus_hash)
        t["provenance"] = (time.perf_counter() - t2) * 1000

        # anchor the receipt in the append-only chain
        t3 = time.perf_counter()
        self.anchor.append(receipt.to_dict())
        t["anchor"] = (time.perf_counter() - t3) * 1000

        return InferenceResult(answer=answer, receipt=receipt,
                               retrieved=retrieved, timings_ms=t)

    def public_key(self):
        return self.signer.public_key()

    def verify(self, result: InferenceResult, query: str, records: list | None = None,
               corpus: list | None = None) -> dict:
        """Verify against records/corpus WITH TEXT (hashes are recomputed inside)."""
        return verify_receipt(result.receipt, self.public_key(),
                              query=query, answer=result.answer,
                              records=self.cards if records is None else records,
                              corpus=self.cards if corpus is None else corpus)


if __name__ == "__main__":
    # load corpus
    cards = [json.loads(line) for line in open("corpus.jsonl")]
    pipe = VIPBioPipeline(cards)

    # pick a real compound id from the corpus to query
    first_compound = next(c for c in cards if c["kind"] == "compound")
    cid = first_compound["doc_id"]
    query = f"What is the target and reported toxicity of {cid}?"

    res = pipe.answer(query, k=3)
    print("QUERY:", query, "\n")
    print("ANSWER:\n", res.answer, "\n")
    print("RETRIEVED SOURCES (pinned in receipt):")
    for rc in res.retrieved:
        print(f"  rank {rc.rank}: {rc.doc_id} v{rc.version}  score={rc.score:.3f}")
    print("\nTIMINGS (ms):", {k: round(v, 3) for k, v in res.timings_ms.items()})

    v = pipe.verify(res, query)
    print("\nINDEPENDENT VERIFICATION:", v)
    print("\nRECEIPT (excerpt):")
    d = res.receipt.to_dict()
    print(json.dumps({k: d[k] for k in ("answer_sha256", "sources", "model_id",
          "operator_id", "signature_hex")}, indent=2)[:700])
