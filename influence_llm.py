#!/usr/bin/env python3
"""
VIP-Bio retrieval-vs-influence experiment with a real local LLM.

This is the experiment that needs a genuine generative model. For each query we
retrieve k sources (all pinned in the signed receipt), get the full answer, then
remove each retrieved source one at a time and regenerate. A source is
"influential" if dropping it changes the answer beyond a similarity threshold.

With a real LLM, some retrieved-and-pinned sources turn out NOT to influence the
answer (the model ignores them or relies on parametric knowledge). This
quantifies, empirically, the gap between what VIP-Bio certifies (retrieval
provenance: exactly what entered the context) and what it does not claim
(influence: what actually shaped the output).

Requires Ollama with a model pulled. Falls back to extractive only to smoke-test
plumbing (where the gap is trivially zero by construction, which is why a real
model is needed for a meaningful result).

Run:  python influence_llm.py --model meditron --k 4 --queries 30 --out results
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import statistics

from rag import TfidfRetriever, LLMGenerator, ExtractiveGenerator
from llm_runner import make_ollama_complete, ollama_available


def _similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def _queries(cards, n):
    comps = [c for c in cards if c["kind"] == "compound"][:n]
    return [f"What is the primary target, mechanism and reported toxicity of {c['doc_id']}?"
            for c in comps]


def _write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    print("  wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meditron")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--queries", type=int, default=30)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--change-threshold", type=float, default=0.98,
                    help="answers with similarity below this are 'changed'")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cards = [json.loads(line) for line in open("corpus.jsonl")]
    retr = TfidfRetriever(cards)
    qs = _queries(cards, args.queries)

    if ollama_available(args.host):
        gen = LLMGenerator(make_ollama_complete(args.model, args.host, args.temperature),
                           model_id=f"ollama:{args.model}", model_version="ollama-default-tag",
                           params={"temperature": args.temperature, "backend": "ollama", "api": "chat", "max_tokens": 256})
        backend = f"ollama:{args.model}"
        print(f"[influence] using real LLM {backend} — this is the meaningful run")
    else:
        gen = ExtractiveGenerator()
        backend = "extractive (fallback; gap trivially ~1.0)"
        print("[influence] Ollama not reachable; using extractive fallback (plumbing only)")

    per_query = []
    pinned_total = influential = 0
    detail_rows = []
    for qi, q in enumerate(qs, 1):
        retrieved = retr.retrieve(q, k=args.k)
        full = gen.generate(q, retrieved)
        infl_here = 0
        for i, rc in enumerate(retrieved):
            ablated = retrieved[:i] + retrieved[i + 1:]
            alt = gen.generate(q, ablated)
            changed = _similar(full, alt) < args.change_threshold
            if changed:
                infl_here += 1
            detail_rows.append({
                "query_idx": qi, "dropped_doc": rc.doc_id,
                "rank": rc.rank, "similarity": round(_similar(full, alt), 4),
                "influential": int(changed)})
        pinned_total += len(retrieved)
        influential += infl_here
        per_query.append(infl_here / len(retrieved) if retrieved else 0)
        print(f"  q{qi:>2} {q[-12:]:<12}  influential {infl_here}/{len(retrieved)}")

    frac = influential / pinned_total if pinned_total else 0
    summary = [{
        "backend": backend, "queries": len(qs), "k": args.k,
        "pinned_sources_total": pinned_total,
        "influential_sources_total": influential,
        "influential_fraction": round(frac, 4),
        "retrieved_not_influential_fraction": round(1 - frac, 4),
        "mean_influential_fraction_per_query": round(statistics.mean(per_query), 4),
        "change_threshold": args.change_threshold,
    }]
    _write_csv(os.path.join(args.out, "influence_llm.csv"), summary)
    _write_csv(os.path.join(args.out, "influence_llm_detail.csv"), detail_rows)
    print(f"\nRESULT: {influential}/{pinned_total} pinned sources were influential "
          f"({frac:.1%}); {1-frac:.1%} were retrieved and pinned but did NOT change "
          f"the answer. This is the retrieval-vs-influence gap that VIP-Bio makes "
          f"explicit: it certifies retrieval, not influence.")


if __name__ == "__main__":
    main()
