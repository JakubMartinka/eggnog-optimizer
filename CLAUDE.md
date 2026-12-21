# CLAUDE.md

Fun side project: optimize a Czech eggnog (*vaječňák*) recipe with Bayesian optimization driven by blind human taste ratings.

## Files

- `README.md`: GitHub front page **and** the user's method document (parameters, cooking method, tasting rules, data format, setup). Keep it in sync with the code. `RECIPE.md` was merged into it and removed.
- `logo/logo.tex`: TikZ logo (egg as an optimisation landscape, yolk = optimum, terracotta spark = optimum/AI; an original shape, not Anthropic's mark). Exported to `logo.svg` / `logo.png` with `pdftocairo`. The cards embed `logo.svg`.
- `.gitignore`: venv, caches, `data/demo/`, LaTeX build files. Git repo: https://github.com/JakubMartinka/eggnog-optimizer (branch `main`, Apache 2.0 `LICENSE`).
- `data/designs.csv`: one row per sample made: `round, sample, code, Y, S, A, C, V, spirit_abv, batch_ml, notes`.
- `data/ratings.csv`: one row per taster × sample: `round, taster, sample, overall, sweet_jar, alcohol_jar, thick_jar, vanilla_jar, comment`.
- `notebooks/eggnog.ipynb`: deliberately minimal (the user asked for this): emoji headings, 1–2 lines per cell, settings `BATCH_ML / DEMO / SAVE`. **Generated** by `tools/build_notebook.py`: edit that script and re-run it, don't hand-edit the notebook. Kernelspec "eggnog" (registered from `.venv`). The script also writes `notebooks/demo.ipynb` (same cells, `DEMO = True`, executed with outputs so GitHub shows the plots) and `docs/demo_progress.png` (shown in README.md). Re-run it after changing the notebook, the charts or the model.
- `src/eggnog/ui.py`: everything the notebook calls: `load`, `cooking_sheet` (+ `write_recipes`), `stop_if_no_ratings` (a `Stop` exception without a traceback, which ends Run All cleanly), `score_table`, `plot_progress`, `plot_jar`, `plot_model`, `next_round`, `save_round`. Paths come from `ROOT` = the project folder (editable install via `pyproject.toml`), so the working folder doesn't matter (VS Code).
- `data/demo/`: simulated 6-round study (`DEMO_ROUNDS` in ui.py) used when `DEMO = True` (created on first use by `load(demo=True)`, delete it to re-simulate). Never mix it with real data.
- `progress_report` (last notebook cell; in DEMO mode it is followed by `demo_summary`: best found vs. `DEMO_IDEAL`): per round it refits the model on earlier rounds only, then compares the predicted vs actual scores of that round's *new* samples (repeats excluded). Shows the mean score, the best so far and the prediction error.
- `recipes/kolo_<n>/<sample>.txt` (Czech) and `<sample>_en.txt` (English): short recipes, generated from designs.csv by `write_recipes` (texts in `RECIPE_TEXT` in ui.py; keep both languages in sync). Don't hand-edit.
- `src/eggnog/core.py`: all logic: constants/bounds, recipe calculator, CSV validation, rating model, JAR fits, GP, Thompson-sampling proposal, `simulate_ratings` (demo only).
- `cards/make_cards.py`: generates the printable rating cards (`rating_card_{cs,en}.pdf`, A4 = 2 × A5) using headless Chrome. The HTML is only a temp file. Box order maps directly onto `ratings.csv` (JAR boxes = −2..+2). Change the text there, and keep it in sync with README.md.
- `.venv/`: project virtualenv. Dependencies are in `pyproject.toml` (`pip install -e .`). Don't use the globally active venv (it belongs to another project).

## Domain model

Five continuous parameters, all **per litre of finished eggnog**:

| Sym | Meaning | Range |
|---|---|---|
| Y | yolks / L (1 yolk ≈ 15 g, ρ ≈ 1.03); always **whole yolks per sample**: Y = n / batch litres (600 ml → 2–7 yolks) | 3–12 |
| S | sugar g / L (dissolved volume ≈ 0.63 ml/g) | 80–300 |
| A | final ABV % | 5–20 |
| C | cream fraction of dairy (0 = milk, 1 = 33 % cream) | 0–1 |
| V | vanilla pods / L (proposal step 0.5; recipes round pods to 0.25, written as decimals, never fractions) | 0.5–3 |

Batch conversion (B ml, spirit ABV P % = `SPIRIT_ABV` = 35): yolk_g = Y·B/1000·15; sugar_g = S·B/1000; spirit_ml = A·B/P; dairy_ml = B − yolk_g/1.03 − 0.63·sugar_g − spirit_ml; cream = C·dairy; milk = (1−C)·dairy; pods = V·B/1000 (rounded to 0.25).
**Feasibility constraint:** dairy ≥ 300 ml per litre. Reject or clip candidates that violate it.

Everything else (35 % rum brand, pod brand, process, 48 h rest with the pod in the bottle, serving) is fixed, see README.md. **Process:** temper the yolks with the hot dairy (≈80 °C), then heat on low heat, stirring, to 75–80 °C, **never above 80 °C** (the user asked for this limit): it coats the back of a spoon; at the first bubbles take it off the heat. The user may have no thermometer, so always give these visual cues next to the temperatures. Strain through a sítko (catches the pěna), cool, add rum below 30 °C. Don't add parameters without the user agreeing (V was added at the user's request: they like strong vanilla). With 4 samples per round the model can't support many dimensions.

## Running / verifying

- Run: VS Code / `.venv/bin/jupyter lab notebooks/eggnog.ipynb`, kernel "eggnog (.venv)".
- Headless check: `.venv/bin/jupyter nbconvert --to notebook --execute notebooks/eggnog.ipynb --output <scratch>/x.ipynb`. With no ratings yet it stops at `Stop` (expected; add `--allow-errors` to see the earlier output).
- Full pipeline before real ratings exist: execute a copy (any folder) with `DEMO = True` (simulated study in `data/demo/`, real data untouched).
- Round 1 was designed for 40 % rum. When the user switched to 35 %, A was rescaled by 35/40 so the ml stayed identical (A = 16.275, 12.425, 9.363, 5.25). Before cooking, the user raised round 1 to 600 ml per sample (losses ~10 %; `BATCH_ML = 600` from then on) and set the pods to A 1.5, B 0.75, C 1.25, D 0.5 (4 pods = 2 packs; V = 2.5, 1.25, 2.083, 0.833 /L) and whole yolks A 3, B 2, C 3, D 5 (Y = 5, 3.3333, 5, 8.3333).
- Notebook outputs/PNGs: look at the plots after changing chart code.

## Analysis approach (as implemented)

1. **Load & validate** CSVs (check codes, ranges, JAR values in −2..+2, overall in 1..9).
2. **Taster correction** (`fit_scores`): `overall = mu[recipe] + b[taster] + e`, ridge on b (random taster intercept). Identical parameter vectors = one recipe (`recipe_key`), so the repeated control links rounds. Output: score + se per recipe.
3. **Surrogate** (`fit_gp`): sklearn GP on [0,1]^4, normalize_y, per-recipe se² as alpha. **< 3·dims (15) recipes: fixed hyperparameters** (Matern-5/2, length 0.6, no optimizer). With 4 points ML-II explained everything as noise and predicted a flat surface, so don't re-enable fitting for small n. ≥ 15 recipes: ARD length scales + small WhiteKernel are fitted.
4. **JAR = "how would you change it?"** (−2 much less … 0 keep … +2 much more; *desired change*, not intensity, and not a comparison between samples). `fit_jar`, `jar_just_right`, `jar_penalty`: ridge-linear fit of each answer on its matching parameter(s) (sweet~S, alcohol~A, thick~Y+C, vanilla~V) over individual ratings. The zero crossing is reported as the "just right" level, and the predicted JAR² is used as a soft penalty in the proposal.
5. **Next batch (4 points)** (`propose`): 1 control (tried recipe with highest GP mean) + 3 Thompson samples, then `next_round` shuffles the letters (bottles are labelled A–D and served as shots, so the control must not always be A). Thompson sampling over feasible, kitchen-rounded Sobol candidates, minus `JAR_WEIGHT × Σ predicted JAR²`, with min distance 0.15 (unit scale) from tried and chosen points.
6. **Output:** a weighing table per sample (grams/ml rounded: yolk 1 g, sugar 1 g, liquids 5 ml) and a shopping total, as a weighing table. Append the proposed rows to `data/designs.csv` (code blank).
7. **Plots:** score per round (progress), partial-dependence / slices of the GP mean, JAR bars per sample.

## Conventions

- Python 3.11, pandas 3 (note: `DataFrame.attrs` must hold plain dicts/floats, not Series). Fixed seeds for reproducibility.
- Notebook should be re-runnable top to bottom. Only BATCH_ML, DEMO and SAVE are in the config cell. Spirit ABV, JAR_WEIGHT and SEED are function defaults. The round number is derived from the data.
- Units in column names or comments. Parameters are always the per-litre values, never batch amounts.
- User writes English; ingredient names may be Czech (smetana, salko, tuzemák). Docs in English.
- Never change past rows in `data/` (they are experimental records), only append. Corrections go in `notes`.
- Simulated check (`DEMO = True`, 6 rounds, hidden ideal Y8/S170/A13/C0.6/V2): best found Y8.3/S155/A10.5/C0.55/V2.0 (true score 7.6 of 8.0; whole yolks per 600 ml). JAR estimates S≈167, A≈13.1, V≈2.0. Re-run it after changing the model.
- Rating cards carry short "how to rate" rules (anchors 1 = really dislike / 5 = so-so / 9 = excellent, don't be afraid of low or high numbers, the one you like more gets the higher number; no "worst ever" anchors plus "use the whole scale", which contradict each other), because the taster-offset model fixes level, not spread. Keep those rules if you edit the cards.
