#!/usr/bin/env python3
"""
VIP-Bio worked example for the paper.

Runs ONE query on two contrasting models (default: an instruction-tuned general
model and a biomedical base model), prints the full answer and the answer after
removing the rank-1 retrieved source, and saves everything verbatim to JSON so
the paper can quote real model output rather than describe it.

Run:  python worked_example.py --models mistral cniongolo/biomistral --out results
"""
from __future__ import annotations

import argparse
import difflib
import json
import os

from rag import TfidfRetriever, LLMGenerator
from llm_runner import make_ollama_complete, ollama_available


def sim(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["mistral", "cniongolo/biomistral"])
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--compound", default="BTX-4003")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if not ollama_available(args.host):
        raise SystemExit("Ollama not reachable")

    cards = [json.loads(l) for l in open("corpus.jsonl")]
    retr = TfidfRetriever(cards)
    q = f"What is the primary target, mechanism and reported toxicity of {args.compound}?"
    retrieved = retr.retrieve(q, k=args.k)
    card = next(c for c in cards if c["doc_id"] == args.compound)

    out = {"query": q, "source_card": card["text"],
           "retrieved": [{"doc_id": r.doc_id, "version": r.version, "rank": r.rank,
                          "score": round(r.score, 3)} for r in retrieved],
           "models": {}}
    print("QUERY:", q)
    print("SOURCE CARD:", card["text"], "\n")
    for m in args.models:
        # skip models that are not pulled instead of aborting the whole run
        try:
            make_ollama_complete(m, args.host, 0.0)("ping")
        except Exception as e:
            print(f"=== {m} === [skip] not available in Ollama ({e}); run: ollama pull {m}\n")
            out["models"][m] = {"error": f"not available: {e}"}
            continue
        gen = LLMGenerator(make_ollama_complete(m, args.host, 0.0),
                           model_id=f"ollama:{m}", model_version="ollama-default-tag",
                           params={"temperature": 0.0, "backend": "ollama", "api": "chat", "max_tokens": 256})
        full = gen.generate(q, retrieved)
        no_rank1 = gen.generate(q, retrieved[1:])          # drop the rank-1 source
        no_rank2 = gen.generate(q, [retrieved[0]] + retrieved[2:])  # drop rank-2 (control)
        out["models"][m] = {
            "full_answer": full,
            "answer_without_rank1": no_rank1,
            "answer_without_rank2": no_rank2,
            "sim_full_vs_no_rank1": round(sim(full, no_rank1), 3),
            "sim_full_vs_no_rank2": round(sim(full, no_rank2), 3),
        }
        print(f"=== {m} ===")
        print("FULL ANSWER:\n", full)
        print(f"\nWITHOUT RANK-1 SOURCE ({retrieved[0].doc_id}):\n", no_rank1)
        print(f"  similarity to full: {sim(full, no_rank1):.3f}")
        print(f"\nWITHOUT RANK-2 SOURCE ({retrieved[1].doc_id}) [control]:\n", no_rank2)
        print(f"  similarity to full: {sim(full, no_rank2):.3f}\n")
        json.dump(out, open(os.path.join(args.out, "worked_example.json"), "w"), indent=2)
    print("wrote", os.path.join(args.out, "worked_example.json"))


if __name__ == "__main__":
    main()
