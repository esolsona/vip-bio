#!/usr/bin/env python3
"""
VIP-Bio multi-model retrieval-vs-influence experiment.

Runs the leave-one-source-out influence probe across several local LLMs and
reports how the retrieval-vs-influence gap depends on the model. This is the
strongest empirical result VIP-Bio can offer: a single model gives one data
point; several models reveal a *trend* (e.g. whether stronger or biomedical
models attend more faithfully to retrieved sources).

For each (model, query): retrieve k sources (all pinned in the signed receipt),
get the full answer, then drop each retrieved source in turn and regenerate. A
source is "influential" if removing it changes the answer below a similarity
threshold. The fraction of pinned sources that are influential is the model's
faithfulness to retrieval; 1 - fraction is the gap VIP-Bio makes explicit.

All models are served by Ollama. Pull them first, e.g.:
    ollama pull meditron
    ollama pull mistral
    ollama pull llama3
    ollama pull qwen2.5:7b

Run:
    python influence_multimodel.py \
        --models meditron mistral llama3 qwen2.5:7b \
        --k 4 --queries 30 --out results
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rag import TfidfRetriever, LLMGenerator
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


def run_model(model, retr, qs, k, host, temperature, threshold):
    gen = LLMGenerator(make_ollama_complete(model, host, temperature),
                       model_id=f"ollama:{model}", model_version="ollama-default-tag",
                           params={"temperature": temperature, "backend": "ollama", "api": "chat", "max_tokens": 256})
    pinned_total = influential = 0
    per_query = []
    latencies = []
    for qi, q in enumerate(qs, 1):
        retrieved = retr.retrieve(q, k=k)
        t0 = time.perf_counter()
        full = gen.generate(q, retrieved)
        latencies.append((time.perf_counter() - t0) * 1000)
        infl_here = 0
        for i in range(len(retrieved)):
            ablated = retrieved[:i] + retrieved[i + 1:]
            if _similar(full, gen.generate(q, ablated)) < threshold:
                infl_here += 1
        pinned_total += len(retrieved)
        influential += infl_here
        per_query.append(infl_here / len(retrieved) if retrieved else 0)
        print(f"    [{model}] q{qi:>2}: influential {infl_here}/{len(retrieved)}")
    frac = influential / pinned_total if pinned_total else 0
    return {
        "model": model, "queries": len(qs), "k": k,
        "pinned_sources_total": pinned_total,
        "influential_sources_total": influential,
        "influential_fraction": round(frac, 4),
        "retrieved_not_influential_fraction": round(1 - frac, 4),
        "mean_influential_fraction_per_query": round(statistics.mean(per_query), 4),
        "mean_generation_ms": round(statistics.mean(latencies), 1),
    }


def _fig(rows, out):
    models = [r["model"] for r in rows]
    infl = [r["influential_fraction"] * 100 for r in rows]
    gap = [r["retrieved_not_influential_fraction"] * 100 for r in rows]
    x = range(len(models))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x, infl, label="influential (changed answer)", color="tab:blue")
    ax.bar(x, gap, bottom=infl, label="retrieved but not influential (the gap)",
           color="tab:orange")
    ax.set_xticks(list(x)); ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylabel("% of pinned (retrieved) sources")
    ax.set_title("Retrieval-vs-influence gap by model (VIP-Bio pins all; not all influence)")
    ax.legend(); ax.set_ylim(0, 100)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_influence_multimodel.png"), dpi=150)
    fig.savefig(os.path.join(out, "fig_influence_multimodel.pdf"))
    print("  wrote fig_influence_multimodel.png/pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["mistral", "llama3", "qwen2.5:7b", "koesn/llama3-openbiollm-8b",
                             "llama3:text", "meditron", "cniongolo/biomistral"])
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--queries", type=int, default=30)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--change-threshold", type=float, default=0.98)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if not ollama_available(args.host):
        raise SystemExit("Ollama not reachable at " + args.host +
                         ". Install Ollama and `ollama pull` the models first.")

    cards = [json.loads(line) for line in open("corpus.jsonl")]
    retr = TfidfRetriever(cards)
    qs = _queries(cards, args.queries)

    rows = []
    for model in args.models:
        print(f"\n=== model: {model} ===")
        try:
            rows.append(run_model(model, retr, qs, args.k, args.host,
                                  args.temperature, args.change_threshold))
        except Exception as e:
            print(f"  [skip] {model}: {e}")

    _write_csv(os.path.join(args.out, "influence_multimodel.csv"), rows)
    if rows:
        _fig(rows, args.out)
    print("\n=== SUMMARY: retrieval-vs-influence gap by model ===")
    for r in rows:
        print(f"  {r['model']:<14} influential {r['influential_fraction']:.1%}  "
              f"gap {r['retrieved_not_influential_fraction']:.1%}  "
              f"(gen {r['mean_generation_ms']:.0f} ms)")
    print("\nVIP-Bio certifies retrieval (every pinned source is provably what entered "
          "the context); the gap column is what it deliberately does NOT claim — and "
          "it varies by model, which is the point.")


if __name__ == "__main__":
    main()
