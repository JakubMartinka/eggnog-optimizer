"""Regenerates the notebooks. Run: .venv/bin/python tools/build_notebook.py

notebooks/eggnog.ipynb  clean, no outputs: the one you use for real rounds
notebooks/demo.ipynb    same cells with DEMO = True, executed, so GitHub shows the plots
docs/demo_progress.png  the "Is the eggnog getting better?" chart, shown in README.md
"""
import base64
from pathlib import Path

import nbformat as nbf
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent

cells = [
    ("md", """<img src="../logo/logo.svg" width="90" align="left" style="margin-right:16px">

# Eggnog optimizer

We are looking for the best Czech *vaječňák*. Each round we cook 4 samples that differ only in yolks, sugar,
alcohol, cream and vanilla, and friends rate them blind. A Bayesian optimization model learns what people like and
proposes the next 4 samples, round after round, until the scores stop improving.

<br clear="left">
<hr style="border: none; border-top: 4px solid #3D3929; margin: 12px 0">

**Each round**
- 🍳 Cook `recipes/kolo_N/A–D.txt`, then 48 h in the fridge
- 🏷️ Bottles are labelled only A–D; tasters don't know which letter is which
- 🥄 Blind tasting with `cards/rating_card_cs.pdf`
- ✍️ Cards → `data/ratings.csv`, one row per person per sample
  - e.g. `1,Eva,B,7,0,1,-1,2,nice` (round, taster, sample, overall, sweet, alcohol, thick, vanilla, comment)
  - overall = 1–9; change boxes left → right = −2 … +2 (−2 much less, 0 keep, +2 much more)
- ▶️ Run All
- 💾 Like the proposed round? `SAVE = True` → Run All → recipes appear in `recipes/`

**Folders**
- `data/`: your results (only add rows)
- `recipes/`: printable recipes
- `cards/`: rating cards
- `README.md`: the whole method

`DEMO = True` → a simulated 6-round study (`data/demo/`). Kernel: **eggnog (.venv)**"""),
    ("code", """BATCH_ML = 600    # ml of each sample (~10 % is lost to foam, strainer and pot)
DEMO     = False  # True = simulated study in data/demo/
SAVE     = False  # True = save the proposed round to data/designs.csv"""),
    ("code", """%load_ext autoreload
%autoreload 2
import eggnog as eg   # kernel: "eggnog (.venv)"; autoreload picks up code changes without a restart

designs, ratings = eg.load(demo=DEMO)"""),
    ("md", "## 🛒 To cook"),
    ("code", """eg.cooking_sheet(designs, ratings)
eg.stop_if_no_ratings(ratings)"""),
    ("md", "## 🏆 Scores"),
    ("code", """scores = eg.fit_scores(designs, ratings)
eg.score_table(scores)"""),
    ("code", "eg.plot_progress(designs, ratings, scores)"),
    ("md", "## 🎯 How would tasters change it?"),
    ("code", "eg.plot_jar(designs, ratings)"),
    ("md", """## 🧠 What the model proposes
- **Model:** Gaussian process (scikit-learn), score = f(yolks, sugar, alcohol, cream, vanilla), with uncertainty
- **Input:** taster-corrected scores (each person's habit of scoring high or low is removed)
- **Kernel:** Matérn 5/2. Fixed smoothness until 15 recipes are tasted, then it learns how much each parameter matters
- **Charts:** one parameter varies, the others stay at the best guess. Band = ±2 SD; ticks = values already tried
- **Next round:** 1 sample = best so far (repeat, random letter); 3 new = Thompson sampling: draw one plausible taste landscape, take its peak, penalised where tasters wanted a change
- **📊 Across rounds** (last cell) checks whether its predictions get closer to the tasters' scores"""),
    ("code", """gp = eg.fit_gp(scores)
eg.plot_model(gp, scores)"""),
    ("md", "## 🧪 Next round"),
    ("code", """new = eg.next_round(designs, ratings, scores, gp, batch_ml=BATCH_ML, demo=DEMO)
if SAVE and not DEMO:
    eg.save_round(new)"""),
    ("md", "## 📊 Across rounds"),
    ("code", """eg.progress_report(designs, ratings)
if DEMO: display(eg.demo_summary(scores))   # best found vs. the simulated tasters' hidden ideal"""),
]

def make(cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in cells]
    nb.metadata["kernelspec"] = {"name": "eggnog", "display_name": "eggnog (.venv)", "language": "python"}
    return nb


nbf.write(make(cells), ROOT / "notebooks" / "eggnog.ipynb")

# demo: same notebook, DEMO = True, executed with its outputs
demo_note = ("md", "> 🎭 **Demo with invented tasters** (`DEMO = True`, 6 simulated rounds), saved with its output "
                   "so the plots are visible on GitHub. For real rounds use [eggnog.ipynb](eggnog.ipynb).")
demo_cells = [demo_note] + [(k, s.replace("DEMO     = False", "DEMO     = True ")) for k, s in cells]
assert any("DEMO     = True" in s for _, s in demo_cells)
nb = make(demo_cells)
kernel = "eggnog" if "eggnog" in KernelSpecManager().find_kernel_specs() else "python3"
NotebookClient(nb, kernel_name=kernel, timeout=600, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nb.metadata["kernelspec"] = {"name": "eggnog", "display_name": "eggnog (.venv)", "language": "python"}
nbf.write(nb, ROOT / "notebooks" / "demo.ipynb")

last_png = [o["data"]["image/png"] for o in nb.cells[-1]["outputs"] if "image/png" in o.get("data", {})][-1]
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "demo_progress.png").write_bytes(base64.b64decode(last_png))
print("wrote notebooks/eggnog.ipynb, notebooks/demo.ipynb, docs/demo_progress.png")
