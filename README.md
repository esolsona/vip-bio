# VIP-Bio — Verifiable Inference Provenance for Biomedical Knowledge

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25460604.svg)](https://doi.org/10.5281/zenodo.25460604)

> Research prototype and experimental artefact, not production or clinical software. All biomedical records in the corpus are synthetic; the generated answers are not medical advice.

Reference implementation and reproducible evaluation for **VIP-Bio**: a method
that attaches a *cryptographically verifiable provenance receipt* to every answer
of a retrieval-augmented LLM over a biomedical knowledge base, so that a third
party can independently verify the integrity of the operator's signed declaration
of the source records and versions provided as retrieval context for that answer.

VIP-Bio reuses the signed-evidence pattern of [BHDAM-R](https://github.com/esolsona/bhdam-r) (Ed25519 signatures over a
canonical record, with an independent verifier that recomputes the bound hashes)
and applies it to the *inference* setting.

## What the receipt is, precisely

The receipt is a **signed, tamper-evident commitment** by the operator: a canonical
record of the query, answer, retrieved sources (by content hash and version), model
identity, generation parameters and corpus snapshot, signed with the operator's
Ed25519 key. The verifier **recomputes the query, answer, source-record and corpus hashes from supplied text**, rather than trusting supplied hashes. Model identity and the generation-parameters hash are signed metadata; the current verifier does not independently attest the model or recompute the parameters hash.

A signature alone cannot prove the operator was honest *at issuance*. To make later changes detectable against an independently held checkpoint, every receipt is appended to an
**append-only hash chain** (`anchor.py`) whose signed head (a checkpoint) is meant
to be published to parties outside the operator. Truncating or rewriting the chain
is detected against a published checkpoint. Attestation of the inference
environment (proving what the model actually received) is out of scope.

## What it certifies (and what it does not)

- **Verifies — declared retrieval provenance:** which sources the operator recorded as retrieval context,
  pinned by content hash and version, bound to the answer, the model identity
  and the generation parameters, under an operator signature that is
  tamper-evident. Verification requires the receipt, a trusted copy of the operator's public key and the corresponding query, answer, source text and corpus. Omitted inputs are reported as unchecked.
- **Does not claim — influence provenance:** that a retrieved source actually
  determined the answer. An LLM may ignore a retrieved chunk or rely on
  parametric knowledge. The `influence_llm.py` experiment measures this gap
  empirically; it is out of scope for the guarantee and identified as the main
  limitation.

## Layout

| File | Purpose |
|---|---|
| `corpus.py` | Deterministic synthetic biomedical knowledge corpus (versioned compound/protein cards). |
| `rag.py` | Retriever (TF-IDF, reproducible) + generators (extractive, and an `LLMGenerator` adapter for a real local model). |
| `vip_bio.py` | Provenance core: signed inference receipt + verifier that recomputes supplied evidence hashes from text. |
| `anchor.py` | Append-only hash-chained receipt log with signed checkpoints (external anchor). |
| `pipeline.py` | End-to-end: query → retrieve → generate → signed receipt → verify. |
| `evaluate.py` | Evaluation harness (overhead, completeness, tamper, scaling, influence). |
| `llm_runner.py` | Runs the pipeline against a local LLM via Ollama. |
| `influence_llm.py` | Retrieval-vs-influence experiment with one real LLM. |
| `influence_multimodel.py` | Retrieval-vs-influence across several local LLMs (the strongest result). |
| `validate_influence.py` | Multi-model ablation, threshold sweep, repeated-answer stability and fact-overlap evaluation. |
| `worked_example.py` | Worked example of full vs ablated model answers. |
| `capture_env.py` | Records execution environment and installed model identifiers. |
| `tests/` | Model-free regression checks for signed receipts and anchored evidence. |
| `results/` | Original reference CSVs, figures, examples and environment record. |
| `RUN.md` | Reference-run commands and reproduction limitations. |
| `CITATION.cff` | Software citation metadata. |

## Quick start (reproducible, no LLM needed)

```bash
python -m pip install -r requirements.txt
python corpus.py                 # generates corpus.jsonl
python pipeline.py               # one end-to-end inference + verification
python -m unittest discover -s tests -v
python evaluate.py all --out reproduced-results   # preserve reference results
```

All five model-free experiments (overhead, completeness, tamper, scaling and the extractive influence probe) run without an external model. Absolute benchmark timings depend on hardware and software.

## Running with a real local LLM (recommended for the influence result)

The retrieval-vs-influence experiment is only meaningful with a genuine
generative model. Use [Ollama](https://ollama.com):

```bash
# 1. install Ollama (https://ollama.com/download), then pull a model:
ollama pull meditron        # biomedical 7B  (or: ollama pull mistral)

# 2. a single inference against the real model:
python llm_runner.py --model meditron --k 4

# 3. the retrieval-vs-influence experiment with the real model:
python influence_llm.py --model meditron --k 4 --queries 30 --out reproduced-results
```

### Multi-model experiment: 2x2 design (strongest result — recommended)

To separate instruction tuning from biomedical pre-training, the default model
set covers all four cells: general-instruct (Mistral, Llama 3, Qwen2.5),
biomedical-instruct (OpenBioLLM-8B, built on Llama-3-8B-Instruct), general-base
(Llama 3 text) and biomedical-base (Meditron, BioMistral).

With a suitable GPU, measure how the retrieval-vs-influence gap depends on the model. Pull the models, then run the following commands:

```bash
ollama pull mistral                           # general, instruct
ollama pull llama3                            # general, instruct
ollama pull qwen2.5:7b                        # general, instruct
ollama pull koesn/llama3-openbiollm-8b     # biomedical, instruct
ollama pull llama3:text                       # general, base
ollama pull meditron                          # biomedical, base
ollama pull cniongolo/biomistral              # biomedical, base

# one coherent reference run (reference evaluation and raw figures):
python evaluate.py all --reps 5 --out reproduced-results
python validate_influence.py --k 4 --queries 30 --stability-reps 3 --out reproduced-results
python worked_example.py --models mistral cniongolo/biomistral koesn/llama3-openbiollm-8b llama3:text --out reproduced-results
```

The validation command writes per-source and per-query CSVs plus raw figures. The
separate exploratory script `influence_multimodel.py` writes its own
`influence_multimodel.csv` and figures. The ablation measures answer sensitivity
to removal of a retrieved source, not a proof of causal attribution or factual
correctness. Comparison with repeated full-answer stability and a fact-overlap
metric helps interpret differences.

`LLMGenerator` supports models served by Ollama. The receipt format is independent
of the model. `llm_runner.py` and `influence_llm.py` can fall back to the extractive
generator; the multi-model validation and worked-example scripts require Ollama.

## Reference results

The archived run uses 80 synthetic cards, seven local models, 30 queries per
model and four retrieved sources per query (840 source ablations). See
[reference environment](results/environment.json), [summary](results/validate_summary.csv)
and [results inventory](results/README.md).

| Check | Archived result |
|---|---:|
| Complete and verified retrieval receipts | 160/160 |
| Tamper detections across eight tested conditions | 320/320 |
| Source ablations across seven models | 840 |
| Repeated-answer stability records | 210 |

![Provenance and verification cost in the archived run](results/paper_figures/fig_cost.png)

![Sensitivity of ablation results across thresholds](results/paper_figures/fig_threshold_sweep.png)

These are archived experimental outcomes under the documented conditions, not
guarantees against all attacks or evidence of clinical accuracy.

## Scope and limitations

- An operator signature establishes integrity and authorship of the declaration,
  not honest issuance, execution attestation, biomedical correctness, or actual
  source influence.
- The prototype's anchor is an in-memory hash chain. Independent checkpoint
  publication, persistent storage, trusted key distribution, revocation and
  operational controls are deployment responsibilities.
- The verifier checks the inputs supplied to it; `ok` can be true even when
  optional query, answer, records or corpus checks were omitted.
- Model identities use configured labels, not independently verified weights;
  Ollama tags may change. The archived model IDs are in the environment record.
- The synthetic corpus and ablation metrics do not validate clinical utility.
- The supplied archive contains paper-specific rendered figures but not the
  original `make_paper_figures.py` script; the included validation script can
  rebuild the raw robustness figures from the CSVs.

## Reproducibility

The corpus is generated from a fixed seed and retrieval is deterministic.
Benchmark timings, signatures and timestamps vary by run; real-LLM outputs may
also vary, including at temperature zero. See [RUN.md](RUN.md) for reproduction
instructions and the archived results for the original reference run.

## Citation

The manuscript uses the model name **VIPR-Bio**; the reference implementation and repository use **VIP-Bio**. Both refer to the same research project.

If you use this software, please cite:

Solsona i Solà, E. (2026). *VIP-Bio: Reference Implementation of the Verifiable
Inference Provenance Model (VIPR-Bio)* (Version 1.0.0) [Software]. Zenodo.
[https://doi.org/10.5281/zenodo.25460604](https://doi.org/10.5281/zenodo.25460604).

See [CITATION.cff](CITATION.cff) for machine-readable citation metadata and the
[v1.0.0 release](https://github.com/esolsona/vip-bio/releases/tag/v1.0.0) for the corresponding archived version.

## License

MIT — © 2026 Enric Solsona i Solà.
