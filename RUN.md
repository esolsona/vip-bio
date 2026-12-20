# Reference run — VIP-Bio

Run these commands, in order, from a clean `results/` directory. Together they
produce the reference evaluation CSVs, raw figures and worked example, from one machine in one session. The archived paper-specific figures are included as rendered assets; their custom styling script is not included. Windows PowerShell shown; use `python` instead of `py` if needed.

```powershell
# 0. dependencies (once)
py -m pip install -r requirements.txt

# 1. models (2x2 design: general/biomedical x instruct/base)
ollama pull mistral; ollama pull llama3; ollama pull qwen2.5:7b
ollama pull koesn/llama3-openbiollm-8b; ollama pull llama3:text
ollama pull meditron; ollama pull cniongolo/biomistral
ollama list

# 2. clean results/
if (Test-Path results) { Rename-Item results "results_old_$(Get-Date -Format yyyyMMdd_HHmm)" }
mkdir results | Out-Null

# 3. environment record
py corpus.py
py capture_env.py

# 4. experiments (fast ones first)
py evaluate.py all --reps 5 --out results
py worked_example.py --models mistral cniongolo/biomistral koesn/llama3-openbiollm-8b llama3:text --out results
py validate_influence.py --k 4 --queries 30 --stability-reps 3 --out results

# 5. package
Compress-Archive -Path results -DestinationPath results_final.zip -Force
```

Expected duration: steps 3-4 take ~3 min + ~3 min + ~2 h (seven 7B models,
~210 generations each). `validate_influence.py` skips failing models and writes the combined results after the model loop. To run a subset, pass `--models` with a separate output directory so existing results are not overwritten.
