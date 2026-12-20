"""
VIP-Bio local-LLM runner.

Connects the VIP-Bio pipeline to a real local model served by Ollama
(https://ollama.com), so that the retrieval-vs-influence gap can be measured
with a genuine generative model that may ignore a retrieved source — unlike the
reproducible extractive generator used in the sandbox.

The provenance layer is identical regardless of generator: the signed receipt
binds the query, the retrieved sources (by content hash and version), the model
identity, the generation parameters, and the answer. Swapping the extractive
generator for a 7B biomedical model changes only which answer is produced, not
how it is certified.

Usage:
    # 1. install Ollama, then pull a model, e.g.:
    #    ollama pull meditron          (biomedical 7B)
    #    ollama pull mistral           (general 7B, good fallback)
    # 2. run:
    #    python llm_runner.py --model meditron --k 4
"""
from __future__ import annotations

import argparse
import json
import sys

from rag import LLMGenerator
from pipeline import VIPBioPipeline


def make_ollama_complete(model: str, host: str = "http://localhost:11434",
                         temperature: float = 0.0, mode: str = "chat",
                         max_tokens: int = 256):
    """Return a complete(prompt)->str callable backed by an Ollama model.

    mode="chat"     uses /api/chat, so Ollama applies the model's OWN chat
                    template (system/user turns). This is the correct way to
                    drive instruction-tuned models; a raw prompt can be
                    misparsed by models with strict templates.
    mode="generate" uses /api/generate with the raw prompt (legacy)."""
    import urllib.request

    def complete(prompt: str) -> str:
        if mode == "chat":
            payload = json.dumps({
                "model": model, "stream": False,
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": temperature, "num_predict": max_tokens},
            }).encode()
            url = f"{host}/api/chat"
        else:
            payload = json.dumps({
                "model": model, "prompt": prompt, "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            }).encode()
            url = f"{host}/api/generate"
        req = urllib.request.Request(url, data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.loads(r.read())
            text = data["message"]["content"] if mode == "chat" else data["response"]
            return text.strip()

    return complete


def ollama_available(host: str = "http://localhost:11434") -> bool:
    import urllib.request
    try:
        urllib.request.urlopen(f"{host}/api/tags", timeout=5)
        return True
    except Exception:
        return False


def build_pipeline(model: str, host: str, temperature: float):
    cards = [json.loads(line) for line in open("corpus.jsonl")]
    if ollama_available(host):
        complete = make_ollama_complete(model, host, temperature)
        gen = LLMGenerator(complete, model_id=f"ollama:{model}", model_version="ollama-default-tag",
                           params={"temperature": temperature, "backend": "ollama", "api": "chat", "max_tokens": 256})
        print(f"[VIP-Bio] using local LLM via Ollama: {model}")
    else:
        from rag import ExtractiveGenerator
        gen = ExtractiveGenerator()
        print("[VIP-Bio] Ollama not reachable; falling back to extractive generator")
    return VIPBioPipeline(cards, generator=gen), cards


def main():
    ap = argparse.ArgumentParser(description="VIP-Bio with a local LLM")
    ap.add_argument("--model", default="meditron",
                    help="Ollama model name (e.g. meditron, mistral, biomistral)")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--query", default=None)
    args = ap.parse_args()

    pipe, cards = build_pipeline(args.model, args.host, args.temperature)

    if args.query:
        query = args.query
    else:
        cid = next(c for c in cards if c["kind"] == "compound")["doc_id"]
        query = f"What is the primary target, mechanism and reported toxicity of {cid}?"

    res = pipe.answer(query, k=args.k)
    print("\nQUERY:", query)
    print("\nANSWER:\n", res.answer)
    print("\nPINNED SOURCES (in signed receipt):")
    for rc in res.retrieved:
        print(f"  rank {rc.rank}: {rc.doc_id} v{rc.version}  score={rc.score:.3f}")
    print("\nTIMINGS (ms):", {k: round(v, 2) for k, v in res.timings_ms.items()})
    print("\nVERIFICATION:", pipe.verify(res, query))


if __name__ == "__main__":
    main()
