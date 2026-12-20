#!/usr/bin/env python3
"""Capture the evaluation environment into results/environment.json so the
paper's setup table is reproducible from the run itself."""
import json, platform, subprocess, sys, os
def sh(cmd):
    try: return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e: return f"n/a ({e})"
env = {
    "os": platform.platform(),
    "python": sys.version.split()[0],
    "cpu": platform.processor() or sh("wmic cpu get name | findstr /v Name") or "n/a",
    "gpu": sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader") or "n/a (no nvidia-smi)",
    "ollama_version": sh("ollama --version"),
    "ollama_models": sh("ollama list"),
}
for pkg in ("cryptography", "numpy", "matplotlib"):
    try:
        m = __import__(pkg); env[f"{pkg}_version"] = getattr(m, "__version__", "?")
    except Exception: env[f"{pkg}_version"] = "missing"
os.makedirs("results", exist_ok=True)
json.dump(env, open("results/environment.json", "w"), indent=2)
print(json.dumps(env, indent=2))
