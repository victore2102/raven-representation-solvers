# What makes a puzzle hard? Rules vs images in abstract visual reasoning

Two computational models solve 840 Raven-style matrix puzzles, and I test which one **finds hard what people
find hard**. One reasons with symbolic rules, the other reasons directly with pictures. The measure of success is
not which model scores highest but whose pattern of difficulty matches 80 human participants.

*Representational Format and the Profile of Human Difficulty in Abstract Visual Reasoning.* Victor Bassey
Ekpenyong. Built as my term project for CS 6795 Cognitive Science (Georgia Tech OMSCS, Fall 2026).

![Accuracy by problem group: people vs Solver A (rules) vs Solver B (images)](figures/fig_profiles_all.png)

## Key findings

- **The rule-based model's search effort predicts human difficulty.** The number of rule hypotheses Solver A has to
  try before a puzzle makes sense predicts whether a person gets it right (pooled binomial logistic regression,
  z = −14, McFadden R² = 0.082 on non-logic items), slightly better than the problem-type labels themselves (0.079).
  The image-based model's confidence barely does (0.023).
- **The fit depends on searching rows and columns first.** Reverse the search order or start with diagonals and
  the relationship flips sign. A rule representation matches people only when it searches the way people do.
- **The image-based model breaks when relations stack.** It solves 98% of one-relation puzzles but 45% of two-relation
  ones, while people barely drop (91% to 83%; interaction p < .0001). One picture edit can't compose several
  rules at once.
- **Neither model explains the hardest puzzles.** Logic (overlay) puzzles are the hardest for people (38%) and easy
  for both models (88–93%).

<p float="left">
  <img src="figures/fig_signal_fit.png" width="49%" alt="Which difficulty signal predicts human accuracy" />
  <img src="figures/fig_h3_slope.png" width="40%" alt="Accuracy as relations stack: people vs the image model" />
</p>

## What I built

| Component | What it does |
|---|---|
| **Solver A: rules** | Turns each cell into symbols (shape, rotation, size, fill, count), then induces one rule per feature by testing hypotheses one at a time, rows first. Logic puzzles are re-represented as sets of overlapping figures and solved with set operations (OR / AND / XOR). Difficulty = hypotheses tried. Based on Carpenter, Just & Shell (1990). |
| **Solver B: images** | A re-implementation of Kunda, McGreggor & Goel's (2013) "affine model": it finds the picture edit (rotation, reflection, overlay) that best explains the complete rows and columns, draws the missing picture, and picks the closest answer by Tversky similarity. I extended it with wrapped-diagonal relations, which lifts one-relation accuracy from 55% to 81%. |
| **Perception front end** | Reads the puzzle generator's open-source code to recover its exact shape vocabulary (6 shapes, 45° rotation steps, ×0.66 size steps, 5 fills), then recognizes objects by template matching at native pixel resolution, with item-level context. Validated against the puzzles' structure codes: 73% of items fully correct automatically, 79% after corrections. |
| **Blind LLM annotation pipeline** | Hand-checking perception errors took ~5 minutes per item, so a vision LLM (Claude, run headlessly through the Claude Code CLI) reviews the failures. It is **blind** by design: it sees only image crops and the automatic readings, never the rules or answers, so it can't leak the solution into the model's input. Validated before use: it matched or beat my own hand corrections, and made **0 false corrections** on 20 control items. |
| **Analysis** | Pooled binomial logistic regression over all 3,360 human responses (840 items × 4 raters), hypothesis tests for each prediction, and a search-order robustness check. |

**Stack:** Python, NumPy, pandas, OpenCV, Pillow, statsmodels, matplotlib, Jupyter; Claude via the Claude Code CLI
(and the Anthropic Python SDK as an option) for annotation.

## Roadmap

- **Solver C: a connectionist representation.** A third solver that compares frozen pretrained-network features
  (e.g. ResNet, CLIP) using Solver B's exact procedure, so the only change is the representation. It was scoped out
  of the course deadline, and I plan to build it on my own time. Grounded in Peterson, Abbott & Griffiths (2018) and
  Geirhos et al. (2019), the prediction is that ImageNet features (texture-biased) will struggle with the shape and
  number relations in line drawings, and that a shape-biased (Stylized-ImageNet) encoder will fit people better.
- **Item-level models** (mixed-effects / IRT) and **strategy modeling** (response elimination vs constructive
  matching), since people switch strategies as items get harder.

## Run it yourself

```bash
conda env create -f environment.yml && conda activate raven
python scripts/get_data.py                 # downloads the Sandia Matrices norming set (~11 MB)
python scripts/run_baselines.py            # baselines
python scripts/run_solver_b.py             # Solver B (5 configurations, ~1 min)
bash scripts/rerun_all.sh                  # Solver A + validation + analysis notebooks (~20 min)
```

Then open the notebooks in order. **`notebooks/06_demo.ipynb` is the best place to start:** it shows both solvers
side by side on example puzzles, including what each one "sees" (Solver A's symbols and rules, Solver B's drawn
prediction).

| Notebook | What it shows |
|---|---|
| `00_data_sanity` | Loading and cleaning the human norms; the human difficulty profile |
| `01_crop_check` | Cutting each puzzle into 8 cells + 8 answer options (verified on all 1,680 images) |
| `02_solver_b` | The image model: results, failure modes, its drawn predictions |
| `03_review_extraction` | Tool for hand-correcting perception |
| `04_solver_a` | The rule model: results, search cost vs people, search-order robustness, logic figure sets |
| `05_analysis` | Logistic regression and hypothesis tests |
| `06_demo` | Both models side by side |

<details>
<summary>Repository layout</summary>

```
src/
  crop_cells.py           cut puzzle images into 100x100 cells and answer options
  items.py                item table, loading, structure-code helpers
  harness.py              run any solver over all items -> results table
  scorer.py               choice, confidence margin, accuracy by group, fit to the human profile
  baselines.py            random and copy-the-neighbour baselines
  solver_b.py             Solver B (Kunda et al. affine model + diagonal extension)
  extract_a.py            Solver A perception (template matching against the generator's vocabulary)
  overrides.py            apply perception corrections (LLM, then human; human wins)
  solver_a.py             Solver A reasoning (rule search, logic figure sets, difficulty signals)
  validate_extraction.py  check perception against the structure codes
scripts/                  data download, solver runs, validation, LLM annotation, rerun_all.sh
notebooks/                00-06 (above)
annotations/              every perception correction with its source and reason (human + LLM)
results/                  one CSV per solver run (option scores + difficulty signals per item)
figures/                  figures
data/                     dataset (downloaded, not committed)
```
</details>

## Design principles

- The solvers never read the puzzles' structure codes; those are used only to validate perception and to group
  results.
- Solver B's representation enters only through its similarity measure, so a future Solver C can reuse the same
  procedure and differ only in representation (a controlled comparison).
- Each puzzle was answered by only 4 people, so human data is analysed by problem group and with a pooled logistic
  regression over responses, never item by item.

## AI use

Claude (Anthropic) was used for brainstorming, explanations, boilerplate and for writing some of the code (solver
implementations, analysis notebooks, scripts), with all design decisions made by the author and recorded in the
project notes. A blind LLM annotator (Claude, via the Claude Code CLI) corrected perception errors for Solver A on
items that failed validation; it saw only the image crops and the automatic readings, never the structure codes,
rules, or answers, and its agreement with the author's hand corrections and its false-correction rate on control
items were measured (`scripts/llm_annotate.py --report`). The written report is the author's own.

## References

- Matzen, L. E., Benz, Z. O., Dixon, K. R., Posey, J., Kroger, J. K., & Speed, A. E. (2010). Recreating Raven's.
  *Behavior Research Methods*, 42(2), 525–541. Data and generator: https://github.com/sandialabs/Matrices
- Carpenter, P. A., Just, M. A., & Shell, P. (1990). What one intelligence test measures. *Psychological Review*,
  97(3), 404–431.
- Kunda, M., McGreggor, K., & Goel, A. K. (2013). A computational model for solving problems from the Raven's
  Progressive Matrices intelligence test using iconic visual representations. *Cognitive Systems Research*, 22–23,
  47–66.
- Lovett, A., & Forbus, K. (2017). Modeling visual problem solving as analogical reasoning. *Psychological Review*,
  124(1), 60–90.
- Peterson, J. C., Abbott, J. T., & Griffiths, T. L. (2018). Evaluating (and improving) the correspondence between
  deep neural networks and human representations. *Cognitive Science*, 42(8), 2648–2669.
- Geirhos, R., et al. (2019). ImageNet-trained CNNs are biased towards texture. *ICLR*.
- Thagard, P. (2005). *Mind: An Introduction to Cognitive Science* (2nd ed.). MIT Press.
