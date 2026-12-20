#!/usr/bin/env python3
"""
VIP-Bio evaluation harness.

Produces the empirical results for the paper, all reproducible from the fixed
seed. Subcommands:

  overhead     Cost of verifiable provenance per inference vs the bare RAG, as a
               function of retrieved-source count k and corpus size.
  completeness Retrieval-provenance completeness: fraction of inferences whose
               receipt pins exactly the set of sources placed in context (must
               be 1.0 by construction; measured to confirm end to end).
  tamper       Tamper-detection rate across adversarial conditions (answer,
               source card, receipt, operator key, version).
  scaling      Provenance + verification cost as corpus size grows.
  influence    Honest retrieval-vs-influence probe: how often a retrieved (and
               therefore pinned) source actually changes the answer, using a
               leave-one-source-out ablation on the extractive pipeline.
  all          Run everything; write CSVs + figures.

Results are written to --out (default: results/).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from corpus import generate_corpus
from rag import TfidfRetriever, ExtractiveGenerator
from vip_bio import ProvenanceSigner, SourceRef, verify_receipt
from pipeline import VIPBioPipeline


def _cards(n_comp, n_prot):
    return [c.to_dict() for c in generate_corpus(n_compounds=n_comp, n_proteins=n_prot)]


def _write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    print("  wrote", path)


def _queries(cards, n=40):
    """Deterministic query set: ask about the first n compounds by id."""
    comps = [c for c in cards if c["kind"] == "compound"][:n]
    return [f"What is the primary target, mechanism and reported toxicity of {c['doc_id']}?"
            for c in comps]


# --------------------------------------------------------------------------- #
def cmd_overhead(args):
    cards = _cards(60, 20)
    pipe = VIPBioPipeline(cards)
    pipe_noprov = VIPBioPipeline(cards)  # same, we just time stages separately
    qs = _queries(cards, 40)
    rows = []
    print("overhead: provenance cost vs bare RAG, by k")
    for k in (1, 2, 4, 8):
        prov, base, verify = [], [], []
        for _ in range(args.reps):
            for q in qs:
                res = pipe.answer(q, k=k)
                base.append(res.timings_ms["retrieve"] + res.timings_ms["generate"])
                prov.append(res.timings_ms["provenance"] + res.timings_ms["anchor"])
                t0 = time.perf_counter()
                pipe.verify(res, q)   # recomputes all hashes from text incl. snapshot
                verify.append((time.perf_counter() - t0) * 1000)
        b, p, v = statistics.mean(base), statistics.mean(prov), statistics.mean(verify)
        rows.append({"k": k,
                     "rag_ms": round(b, 4),
                     "provenance_ms": round(p, 4),
                     "verify_ms": round(v, 4),
                     "provenance_overhead_pct": round(100 * p / b, 1),
                     "end_to_end_ms": round(b + p, 4)})
        print(f"  k={k}: RAG={b:.3f}ms  +provenance={p:.3f}ms ({100*p/b:.0f}%)  verify={v:.3f}ms")
    _write_csv(os.path.join(args.out, "overhead.csv"), rows)
    _fig_overhead(rows, args.out)
    return rows


def cmd_completeness(args):
    cards = _cards(60, 20)
    pipe = VIPBioPipeline(cards)
    qs = _queries(cards, 40)
    total = complete = 0
    for k in (1, 2, 4, 8):
        for q in qs:
            res = pipe.answer(q, k=k)
            pinned = {(s["doc_id"], s["version"]) for s in res.receipt.to_dict()["sources"]}
            retrieved = {(rc.doc_id, rc.version) for rc in res.retrieved}
            total += 1
            if pinned == retrieved and pipe.verify(res, q)["ok"]:
                complete += 1
    rate = complete / total
    rows = [{"inferences": total, "complete_and_verified": complete,
             "completeness_rate": round(rate, 4)}]
    _write_csv(os.path.join(args.out, "completeness.csv"), rows)
    print(f"completeness: {complete}/{total} inferences have a complete, verified "
          f"retrieval-provenance receipt (rate {rate:.3f})")
    return rows


def cmd_tamper(args):
    """Tamper detection with REAL edits: every condition modifies the actual
    object (answer text, record text, receipt fields, key, version, chain
    entries). The verifier recomputes all hashes from text; nothing is pre-hashed."""
    import copy
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from anchor import verify_chain, verify_anchored
    cards = _cards(60, 20)
    pipe = VIPBioPipeline(cards)
    qs = _queries(cards, 40)
    conds = {"answer_text_altered": 0, "cited_record_text_edited": 0,
             "uncited_record_text_edited_snapshot": 0, "receipt_field_edited": 0,
             "wrong_operator_key": 0, "record_reissued_as_new_version": 0,
             "anchor_entry_rewritten": 0, "anchor_entry_deleted": 0}
    trials = 0
    results = []
    for q in qs:
        res = pipe.answer(q, k=4); results.append((q, res)); trials += 1
        d = res.receipt.to_dict(); cited = d["sources"][0]["doc_id"]
        V = lambda **kw: verify_receipt(res.receipt, pipe.public_key(), query=q,
                                        answer=kw.pop("answer", res.answer),
                                        records=kw.pop("records", cards),
                                        corpus=kw.pop("corpus", cards))
        if not V(answer=res.answer + " and is safe")["ok"]:
            conds["answer_text_altered"] += 1
        ed = copy.deepcopy(cards)
        r = next(c for c in ed if c["doc_id"] == cited); r["text"] = r["text"] + " [edited]"
        if V(records=ed, corpus=ed)["sources_intact"] is False:
            conds["cited_record_text_edited"] += 1
        ed2 = copy.deepcopy(cards)
        other = next(c for c in ed2 if c["doc_id"] not in {s["doc_id"] for s in d["sources"]})
        other["text"] += " [edited]"
        v = V(records=ed2, corpus=ed2)
        if v["sources_intact"] is True and v["snapshot_match"] is False:
            conds["uncited_record_text_edited_snapshot"] += 1
        tam = copy.deepcopy(res.receipt); tam.sources = list(reversed(tam.sources))
        if not verify_receipt(tam, pipe.public_key(), query=q, answer=res.answer,
                              records=cards, corpus=cards)["signature"]:
            conds["receipt_field_edited"] += 1
        if not verify_receipt(res.receipt, Ed25519PrivateKey.generate().public_key(),
                              query=q, answer=res.answer, records=cards, corpus=cards)["ok"]:
            conds["wrong_operator_key"] += 1
        v2 = copy.deepcopy(cards)
        r2 = next(c for c in v2 if c["doc_id"] == cited); r2["version"] += 1
        if V(records=v2, corpus=v2)["sources_intact"] is False:
            conds["record_reissued_as_new_version"] += 1
    # anchor-level attacks on the full chain of this run
    entries = pipe.anchor.export(); cp = pipe.anchor.checkpoint().to_dict()
    for i in range(trials):
        bad = copy.deepcopy(entries); bad[i]["receipt_sha256"] = "f" * 64
        if not verify_chain(bad)["ok"]:
            conds["anchor_entry_rewritten"] += 1
        # Deletion must be judged against the published checkpoint: truncating the
        # tail leaves a valid-looking chain, which is exactly why heads are published.
        bad2 = copy.deepcopy(entries); del bad2[i]
        ch = verify_chain(bad2)
        head_matches_cp = (ch["ok"] and cp["seq"] < len(bad2)
                           and bad2[cp["seq"]]["entry_hash"] == cp["head_hash"])
        if not head_matches_cp:
            conds["anchor_entry_deleted"] += 1
    rows = [{"condition": c, "detected": n, "trials": trials,
             "detection_rate": round(n / trials, 4)} for c, n in conds.items()]
    _write_csv(os.path.join(args.out, "tamper.csv"), rows)
    print("tamper detection with real edits (detected/trials):")
    for r in rows:
        print(f"  {r['condition']:<38} {r['detected']}/{r['trials']}  ({r['detection_rate']:.3f})")
    return rows


def cmd_scaling(args):
    qs = None
    rows = []
    print("scaling: provenance + verify cost vs corpus size")
    for n_comp in (60, 200, 600, 1200):
        cards = _cards(n_comp, n_comp // 3)
        pipe = VIPBioPipeline(cards)
        qs = _queries(cards, 20)
        prov, ver, build = [], [], []
        t0 = time.perf_counter()
        _ = TfidfRetriever(cards)
        idx_ms = (time.perf_counter() - t0) * 1000
        for _ in range(args.reps):
            for q in qs:
                res = pipe.answer(q, k=4)
                prov.append(res.timings_ms["provenance"] + res.timings_ms["anchor"])
                t1 = time.perf_counter(); pipe.verify(res, q)
                ver.append((time.perf_counter() - t1) * 1000)
        rows.append({"corpus_cards": len(cards),
                     "index_build_ms": round(idx_ms, 2),
                     "provenance_ms": round(statistics.mean(prov), 4),
                     "verify_ms": round(statistics.mean(ver), 4)})
        print(f"  {len(cards):>5} cards: provenance={statistics.mean(prov):.3f}ms  "
              f"verify={statistics.mean(ver):.3f}ms  index={idx_ms:.0f}ms")
    _write_csv(os.path.join(args.out, "scaling.csv"), rows)
    _fig_scaling(rows, args.out)
    return rows


def cmd_influence(args):
    """Honest retrieval-vs-influence probe. For each query, remove each retrieved
    source one at a time and see whether the answer changes. In the extractive
    pipeline a source is 'influential' iff dropping it changes the answer; this
    quantifies how often a *pinned* (retrieved) source actually affected the
    output, making explicit the gap between retrieval provenance (what VIP-Bio
    certifies) and influence (what it does not)."""
    cards = _cards(60, 20)
    gen = ExtractiveGenerator()
    retr = TfidfRetriever(cards)
    qs = _queries(cards, 40)
    k = 4
    pinned_total = influential = 0
    per_query = []
    for q in qs:
        retrieved = retr.retrieve(q, k=k)
        full = gen.generate(q, retrieved)
        infl_here = 0
        for i in range(len(retrieved)):
            ablated = retrieved[:i] + retrieved[i + 1:]
            if gen.generate(q, ablated) != full:
                infl_here += 1
        pinned_total += len(retrieved)
        influential += infl_here
        per_query.append(infl_here / len(retrieved) if retrieved else 0)
    rows = [{"queries": len(qs), "k": k,
             "pinned_sources_total": pinned_total,
             "influential_sources_total": influential,
             "influential_fraction": round(influential / pinned_total, 4),
             "mean_influential_fraction_per_query": round(statistics.mean(per_query), 4)}]
    _write_csv(os.path.join(args.out, "influence.csv"), rows)
    print(f"influence probe: {influential}/{pinned_total} pinned sources were "
          f"influential (fraction {influential/pinned_total:.3f}); the rest were "
          f"retrieved and pinned but did not change the answer, illustrating the "
          f"retrieval-vs-influence gap.")
    return rows


# --------------------------------------------------------------------------- #
def _fig_overhead(rows, out):
    ks = [r["k"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ks, [r["rag_ms"] for r in rows], marker="o", label="RAG (retrieve + generate)")
    ax.plot(ks, [r["provenance_ms"] for r in rows], marker="s", label="VIP-Bio provenance (sign)")
    ax.plot(ks, [r["verify_ms"] for r in rows], marker="^", label="Independent verification")
    ax.set_xlabel("retrieved sources k"); ax.set_ylabel("time per inference (ms)")
    ax.set_title("VIP-Bio: provenance and verification cost vs RAG")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_overhead.png"), dpi=150)
    fig.savefig(os.path.join(out, "fig_overhead.pdf"))
    print("  wrote fig_overhead.png/pdf")


def _fig_scaling(rows, out):
    n = [r["corpus_cards"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(n, [r["provenance_ms"] for r in rows], marker="s", label="provenance (sign)")
    ax.plot(n, [r["verify_ms"] for r in rows], marker="^", label="verification")
    ax.set_xlabel("corpus size (cards)"); ax.set_ylabel("time per inference (ms)")
    ax.set_title("VIP-Bio: provenance/verification cost vs corpus size")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_scaling.png"), dpi=150)
    fig.savefig(os.path.join(out, "fig_scaling.pdf"))
    print("  wrote fig_scaling.png/pdf")


def main():
    ap = argparse.ArgumentParser(description="VIP-Bio evaluation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("overhead", "completeness", "tamper", "scaling", "influence", "all"):
        sp = sub.add_parser(name)
        sp.add_argument("--out", default="results")
        sp.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.cmd == "overhead":
        cmd_overhead(args)
    elif args.cmd == "completeness":
        cmd_completeness(args)
    elif args.cmd == "tamper":
        cmd_tamper(args)
    elif args.cmd == "scaling":
        cmd_scaling(args)
    elif args.cmd == "influence":
        cmd_influence(args)
    elif args.cmd == "all":
        cmd_overhead(args); cmd_completeness(args); cmd_tamper(args)
        cmd_scaling(args); cmd_influence(args)
        print("\nAll VIP-Bio experiments complete. Artefacts in:", args.out)


if __name__ == "__main__":
    main()
