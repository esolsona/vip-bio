#!/usr/bin/env python3
"""
VIP-Bio influence-result robustness validation.

Defends the retrieval-vs-influence finding against the three objections a
reviewer would raise, by re-measuring with:

  1. THRESHOLD SWEEP   — the gap at several similarity thresholds (0.90, 0.95,
                         0.98, 0.99). If the model ordering is stable across
                         thresholds, the finding is not an artefact of 0.98.

  2. BASELINE STABILITY — regenerate the FULL answer N times with NO ablation
                         and measure self-similarity. A model whose answers
                         vary a lot with nothing changed is unstable; its
                         "influence" counts would be driven by noise, not by
                         the dropped source. This separates "source matters"
                         from "model is erratic" — the key check for Meditron.

  3. FACT-OVERLAP METRIC — a second, semantic-ish metric: overlap of extracted
                         factual tokens (compound/protein ids, target names,
                         toxicity terms) between the full and ablated answers.
                         Text similarity can miss meaning changes (paraphrase
                         vs. changed fact); if both metrics agree on the model
                         ordering, the finding is robust to the metric choice.

Everything is saved per-source so distributions (not just means) can be
inspected. Run (no time pressure; this is thorough):

    python validate_influence.py \
        --models meditron cniongolo/biomistral mistral llama3 qwen2.5:7b \
        --k 4 --queries 30 --stability-reps 3 --out results
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rag import TfidfRetriever, LLMGenerator
from llm_runner import make_ollama_complete, ollama_available

THRESHOLDS = [0.90, 0.95, 0.98, 0.99]

# factual tokens we can extract from answers over our synthetic corpus
_FACT = re.compile(
    r"\b(BTX-\d{4}|PRT-\d{3}|kinase [A-Z]+-\d|GPCR [a-z]+-\d|ion channel [A-Za-z]+-\d|"
    r"protease [A-Z]+-[A-Z]|nuclear receptor [A-Z]+\d|transporter [A-Z]+-\d+|"
    r"phosphatase [A-Z]+-\d|methyltransferase [A-Z]+-\d|helicase [A-Z]+-\d|"
    r"integrase [A-Z]+-\d|hepatotoxicity|QT prolongation|nephrotoxicity|"
    r"myelosuppression|GI irritation|CNS depression|photosensitivity|"
    r"genotoxic|cardiac off-target|no overt toxicity|"
    r"competitive inhibition|allosteric modulation|covalent binding|"
    r"receptor agonism|receptor antagonism|enzyme induction|channel blockade|"
    r"substrate mimicry|degrader|partial agonism)\b", re.I)


def text_sim(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def facts(text):
    return {m.group(0).lower() for m in _FACT.finditer(text)}


def fact_overlap(a, b):
    fa, fb = facts(a), facts(b)
    if not fa and not fb:
        return 1.0
    return len(fa & fb) / len(fa | fb)   # Jaccard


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


def run_model(model, retr, qs, k, host, temperature, stability_reps):
    gen = LLMGenerator(make_ollama_complete(model, host, temperature),
                       model_id=f"ollama:{model}", model_version="ollama-default-tag",
                           params={"temperature": temperature, "backend": "ollama", "api": "chat", "max_tokens": 256})
    detail = []          # per (query, dropped source)
    stability = []       # per query: self-similarity of repeated full answers
    gen_ms = []
    for qi, q in enumerate(qs, 1):
        retrieved = retr.retrieve(q, k=k)

        # --- baseline stability: regenerate full answer N times, no ablation ---
        fulls = []
        for _ in range(stability_reps):
            t0 = time.perf_counter()
            fulls.append(gen.generate(q, retrieved))
            gen_ms.append((time.perf_counter() - t0) * 1000)
        # pairwise self-similarity
        pairs = [(i, j) for i in range(len(fulls)) for j in range(i + 1, len(fulls))]
        self_sim = statistics.mean(text_sim(fulls[i], fulls[j]) for i, j in pairs) \
            if pairs else 1.0
        self_fact = statistics.mean(fact_overlap(fulls[i], fulls[j]) for i, j in pairs) \
            if pairs else 1.0
        stability.append({"model": model, "query_idx": qi,
                          "self_text_sim": round(self_sim, 4),
                          "self_fact_overlap": round(self_fact, 4)})
        full = fulls[0]

        # --- ablation: drop each source, compare to full ---
        for i, rc in enumerate(retrieved):
            ablated = retrieved[:i] + retrieved[i + 1:]
            alt = gen.generate(q, ablated)
            detail.append({
                "model": model, "query_idx": qi, "dropped_doc": rc.doc_id,
                "rank": rc.rank,
                "text_sim": round(text_sim(full, alt), 4),
                "fact_overlap": round(fact_overlap(full, alt), 4),
            })
        print(f"    [{model}] q{qi:>2}  self-sim {self_sim:.3f}  "
              f"ablation sims {[round(d['text_sim'],2) for d in detail[-len(retrieved):]]}")
    return detail, stability, statistics.mean(gen_ms)


def summarise(model, detail, stability):
    """Build the summary row: gap at each threshold (text), fact-based gap,
    and baseline stability."""
    d = [x for x in detail if x["model"] == model]
    s = [x for x in stability if x["model"] == model]
    row = {"model": model, "n_sources": len(d)}
    for th in THRESHOLDS:
        infl = sum(1 for x in d if x["text_sim"] < th)
        row[f"influential_frac_th{th}"] = round(infl / len(d), 4)
    # fact-based: a source is influential if dropping it changes the fact set
    infl_f = sum(1 for x in d if x["fact_overlap"] < 1.0)
    row["influential_frac_fact"] = round(infl_f / len(d), 4)
    row["mean_ablation_text_sim"] = round(statistics.mean(x["text_sim"] for x in d), 4)
    row["sd_ablation_text_sim"] = round(statistics.pstdev(x["text_sim"] for x in d), 4)
    row["baseline_self_text_sim"] = round(statistics.mean(x["self_text_sim"] for x in s), 4)
    row["baseline_self_fact_overlap"] = round(statistics.mean(x["self_fact_overlap"] for x in s), 4)
    # KEY DIAGNOSTIC: ablation effect beyond baseline noise.
    # If baseline self-sim is low (model unstable), ablation "changes" are noise.
    row["ablation_minus_baseline_sim"] = round(
        row["mean_ablation_text_sim"] - row["baseline_self_text_sim"], 4)
    return row


def _fig_threshold_sweep(summary, out):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for r in summary:
        ax.plot(THRESHOLDS, [r[f"influential_frac_th{t}"] * 100 for t in THRESHOLDS],
                marker="o", label=r["model"])
    ax.set_xlabel("similarity threshold (answer counts as 'changed' below this)")
    ax.set_ylabel("% of pinned sources influential")
    ax.set_title("Influence fraction vs threshold — is the model ordering stable?")
    ax.set_ylim(0, 100); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_threshold_sweep.png"), dpi=150)
    fig.savefig(os.path.join(out, "fig_threshold_sweep.pdf"))
    print("  wrote fig_threshold_sweep.png/pdf")


def _fig_stability(summary, out):
    models = [r["model"] for r in summary]
    x = range(len(models))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    w = 0.38
    ax.bar([i - w/2 for i in x], [r["baseline_self_text_sim"] for r in summary],
           w, label="baseline self-similarity (no ablation)", color="tab:gray")
    ax.bar([i + w/2 for i in x], [r["mean_ablation_text_sim"] for r in summary],
           w, label="mean similarity after dropping one source", color="tab:orange")
    ax.set_xticks(list(x)); ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylabel("text similarity"); ax.set_ylim(0, 1.05)
    ax.set_title("Is the ablation effect real? Compare to each model's own noise floor")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_stability.png"), dpi=150)
    fig.savefig(os.path.join(out, "fig_stability.pdf"))
    print("  wrote fig_stability.png/pdf")


def _fig_distribution(detail, out):
    models = sorted({d["model"] for d in detail}, key=lambda m: m)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    data = [[d["text_sim"] for d in detail if d["model"] == m] for m in models]
    try:
        ax.boxplot(data, tick_labels=models, showfliers=True)   # matplotlib >= 3.9
    except TypeError:
        ax.boxplot(data, labels=models, showfliers=True)        # older matplotlib
    for th in (0.98,):
        ax.axhline(th, ls="--", color="red", lw=1, label=f"threshold {th}")
    ax.set_ylabel("similarity(full, ablated)"); ax.set_ylim(0, 1.05)
    ax.set_title("Distribution of ablation similarities per model")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_ablation_distribution.png"), dpi=150)
    fig.savefig(os.path.join(out, "fig_ablation_distribution.pdf"))
    print("  wrote fig_ablation_distribution.png/pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["mistral", "llama3", "qwen2.5:7b", "koesn/llama3-openbiollm-8b",
                             "llama3:text", "meditron", "cniongolo/biomistral"])
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--queries", type=int, default=30)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--stability-reps", type=int, default=3)
    ap.add_argument("--out", default="results")
    ap.add_argument("--figures-only", action="store_true",
                    help="rebuild figures from existing CSVs in --out; no LLM calls")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.figures_only:
        import csv as _csv
        def _load(name, numeric):
            rows = list(_csv.DictReader(open(os.path.join(args.out, name))))
            for r in rows:
                for k in numeric:
                    if k in r: r[k] = float(r[k])
            return rows
        summary = _load("validate_summary.csv",
                        [f"influential_frac_th{t}" for t in THRESHOLDS] +
                        ["influential_frac_fact","mean_ablation_text_sim","sd_ablation_text_sim",
                         "baseline_self_text_sim","baseline_self_fact_overlap",
                         "ablation_minus_baseline_sim","mean_generation_ms","n_sources"])
        detail = _load("validate_detail.csv", ["text_sim","fact_overlap","rank","query_idx"])
        _fig_threshold_sweep(summary, args.out)
        _fig_stability(summary, args.out)
        _fig_distribution(detail, args.out)
        print("figures rebuilt from existing CSVs")
        return

    if not ollama_available(args.host):
        raise SystemExit("Ollama not reachable at " + args.host)

    cards = [json.loads(line) for line in open("corpus.jsonl")]
    retr = TfidfRetriever(cards)
    qs = _queries(cards, args.queries)

    all_detail, all_stab, summary = [], [], []
    for model in args.models:
        print(f"\n=== model: {model} ===")
        try:
            d, s, gms = run_model(model, retr, qs, args.k, args.host,
                                  args.temperature, args.stability_reps)
            all_detail += d; all_stab += s
            row = summarise(model, d, s); row["mean_generation_ms"] = round(gms, 1)
            summary.append(row)
        except Exception as e:
            print(f"  [skip] {model}: {e}")

    _write_csv(os.path.join(args.out, "validate_detail.csv"), all_detail)
    _write_csv(os.path.join(args.out, "validate_stability.csv"), all_stab)
    _write_csv(os.path.join(args.out, "validate_summary.csv"), summary)
    if summary:
        _fig_threshold_sweep(summary, args.out)
        _fig_stability(summary, args.out)
        _fig_distribution(all_detail, args.out)

    print("\n=== ROBUSTNESS SUMMARY ===")
    print(f"{'model':<22} {'th.90':>6} {'th.95':>6} {'th.98':>6} {'th.99':>6} "
          f"{'fact':>6} {'base-sim':>9} {'abl-sim':>8}")
    for r in summary:
        print(f"{r['model']:<22} "
              f"{r['influential_frac_th0.9']:>6.2f} {r['influential_frac_th0.95']:>6.2f} "
              f"{r['influential_frac_th0.98']:>6.2f} {r['influential_frac_th0.99']:>6.2f} "
              f"{r['influential_frac_fact']:>6.2f} "
              f"{r['baseline_self_text_sim']:>9.3f} {r['mean_ablation_text_sim']:>8.3f}")
    print("\nHow to read: a model whose baseline self-similarity is LOW is unstable "
          "(its 'influence' is noise). A model whose influence fraction is stable "
          "across thresholds and agrees with the fact-based metric has a robust "
          "finding. ablation-sim far below baseline-sim = genuine source effect.")


if __name__ == "__main__":
    main()
