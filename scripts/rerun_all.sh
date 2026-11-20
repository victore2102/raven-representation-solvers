#!/usr/bin/env bash
# Rerun everything downstream of the hand corrections (from the repo root, in the raven env):
#   conda activate raven && bash scripts/rerun_all.sh        (~20 minutes)
set -e
# (optional, before this script) python scripts/llm_annotate.py --set failing   # blind LLM annotation of failures
python scripts/validate_extraction_a.py          # perception accuracy, now with corrections
python scripts/run_solver_a.py                   # Solver A: corrected, automatic, 2 robustness orders
cd notebooks
for nb in 04_solver_a 05_analysis 06_demo; do
  jupyter nbconvert --to notebook --execute "$nb.ipynb" --inplace
done
echo "done: results/, figures/ and notebooks 04-06 are up to date"
