# Results — reference run

Every CSV, figure and example here comes from ONE run on ONE machine
(see environment.json: RTX 5070, Ollama 0.40.6, Python 3.13), produced by the
commands in ../RUN.md. The paper cites only these files.

  overhead.csv, scaling.csv        -> Fig 1 (paper_figures/fig_cost.*)
  tamper.csv, completeness.csv     -> Table 2
  validate_summary.csv             -> Table 3, Fig 2, Fig 5
  validate_detail.csv (840 rows)   -> Fig 3 (every per-source value)
  validate_stability.csv (210 rows)-> Fig 5 right
  worked_example.json              -> Fig 4 (verbatim answers), Sec 3.6, 5.2
  environment.json                 -> Table 1

The archived paper_figures/ contains the rendered paper-specific figures. The original paper-figure styling script (make_paper_figures.py) was not included in the supplied archive. To regenerate raw robustness figures without model calls, copy the three validate_*.csv files to a separate output directory and run from the repository root: python validate_influence.py --figures-only --out <directory>.
