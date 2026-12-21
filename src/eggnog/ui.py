"""Notebook-facing helpers: loading, friendly tables, plots, next-round proposal.

Keeps notebooks/eggnog.ipynb down to one or two lines per cell.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from . import core

ROOT = Path(__file__).resolve().parents[2]  # project folder (editable install)
DATA = ROOT / "data"
RECIPES = ROOT / "recipes"

# ---------------------------------------------------------------- style
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
})

DEMO_ROUNDS = 6  # rounds in the DEMO study (data/demo/)

NICE = {"Y": "Yolks / L", "S": "Sugar g/L", "A": "Alcohol %", "C": "Cream share", "V": "Vanilla pods/L"}


class Stop(Exception):
    """Stops 'Run All' with a plain message instead of a traceback."""

    def _render_traceback_(self):
        return [f"⏸  {self}"]


def _nice_params(df: pd.DataFrame) -> pd.DataFrame:
    out = df[core.PARAMS].astype(float).rename(columns=NICE)
    return out.round({"Yolks / L": 1, "Sugar g/L": 0, "Alcohol %": 1, "Cream share": 2, "Vanilla pods/L": 2})


# ---------------------------------------------------------------- data
def load(demo=False, data_dir=DATA):
    """Load designs + ratings. demo=True uses a simulated study in data/demo/ (created on first use)."""
    if demo:
        data_dir = Path(data_dir) / "demo"
        f = data_dir / "ratings.csv"
        if not f.exists() or pd.read_csv(f)["round"].nunique() != DEMO_ROUNDS:
            print(f"Simulating a {DEMO_ROUNDS}-round demo study (~25 s, only the first time)…")
            designs, ratings = simulate_study(rounds=DEMO_ROUNDS)
            data_dir.mkdir(parents=True, exist_ok=True)
            designs[core.DESIGN_COLS].to_csv(data_dir / "designs.csv", index=False)
            ratings[core.RATING_COLS].to_csv(data_dir / "ratings.csv", index=False)
        print("⚠️  DEMO: invented ratings from data/demo/ (delete that folder to re-simulate).")
    designs, ratings = core.load_data(data_dir)
    print(f"{designs['round'].nunique()} round(s) planned, {ratings['round'].nunique()} tasted, "
          f"{ratings['taster'].nunique()} tasters, {len(ratings)} ratings.")
    return designs, ratings


def _untasted(designs, ratings):
    return sorted(set(designs["round"]) - set(ratings["round"]))


# ---------------------------------------------------------------- cooking sheet
def cooking_sheet(designs, ratings, out_dir=RECIPES):
    """Weighing table + Czech recipe files for the round that hasn't been tasted yet."""
    todo = _untasted(designs, ratings)
    if not todo:
        print("Nothing to cook: every planned round is tasted. See 'Next round' below.")
        return
    cur = designs[designs["round"] == todo[0]]
    print(f"Round {todo[0]}: {cur['batch_ml'].iloc[0]:.0f} ml of each sample")
    table = core.weighing_table(cur)
    display(table.rename_axis("Sample"))
    print(core.shopping_note(table))
    write_recipes(designs, todo[0], out_dir)


RECIPE_TEXT = {
    "cs": {
        "title": "Vaječňák – kolo {rnd}, vzorek {s} ({ml} ml)",
        "ingredients": "Suroviny:",
        "yolk": "- žloutky: {n} ks (cca {g} g)",
        "sugar": "- moučkový cukr: {g} g",
        "cream": "- smetana ke šlehání 31–33 %: {ml} ml",
        "milk": "- plnotučné mléko: {ml} ml",
        "rum": "- tmavý rum {abv} %: {ml} ml",
        "pods": "- vanilkový lusk: {n}",
        "dairy": {"cream": "smetanu", "milk": "mléko", "and": " a "},
        "method": "Postup:",
        "steps": [
            "1. Žloutky s cukrem vyšlehejte do pěny.",
            "2. {dairy} s vanilkou (semínka i lusk) ohřejte v rendlíku do horka (cca 80 °C, na okraji se objeví "
            "první bublinky). Nevařte.",
            "3. Horkou směs za stálého míchání pomalu nalijte ke žloutkům, promíchejte a vlijte zpět do rendlíku.",
            "4. Na mírném ohni za stálého míchání zahřívejte na 75–80 °C, nikdy ne přes 80 °C: směs zhoustne a pokryje "
            "hřbet vařečky. Jakmile se objeví první bublinky, hned stáhněte z ohně.",
            "5. Přeceďte přes sítko do studené nádoby (sítko zachytí pěnu a případné sraženiny; lusk si nechte) "
            "a za občasného míchání nechte vychladnout. Směs lehce zhoustne.",
            "6. Do vychladlé směsi (pod 30 °C) vmíchejte rum.",
            "7. Slijte do láhve označené jen písmenem {s}, přidejte lusk a nechte 48 h v lednici.",
            "   Lusk vyndejte až před podáváním.",
        ],
        "decimal": ",",
    },
    "en": {
        "title": "Eggnog – round {rnd}, sample {s} ({ml} ml)",
        "ingredients": "Ingredients:",
        "yolk": "- egg yolks: {n} (about {g} g)",
        "sugar": "- powdered sugar: {g} g",
        "cream": "- whipping cream 31–33 %: {ml} ml",
        "milk": "- whole milk: {ml} ml",
        "rum": "- dark rum {abv} %: {ml} ml",
        "pods": "- vanilla pod: {n}",
        "dairy": {"cream": "cream", "milk": "milk", "and": " and "},
        "method": "Method:",
        "steps": [
            "1. Whisk the yolks with the sugar until foamy.",
            "2. Heat the {dairy} with the vanilla (seeds and pod) in a saucepan until hot (about 80 °C, the first small "
            "bubbles appear at the edge). Do not boil.",
            "3. Slowly pour the hot mixture onto the yolks while stirring, mix, and pour everything back into the saucepan.",
            "4. On low heat, stirring all the time, heat to 75–80 °C, never above 80 °C: it thickens and coats the back "
            "of a spoon. At the first bubbles, take it off the heat at once.",
            "5. Pour through a strainer into a cold container (the strainer catches the foam and any lumps; keep the pod) "
            "and let it cool, stirring now and then. It thickens slightly.",
            "6. Stir the rum into the cooled mixture (below 30 °C).",
            "7. Pour into a bottle labelled only with the letter {s}, add the pod and refrigerate for 48 h.",
            "   Take the pod out just before serving.",
        ],
        "decimal": ".",
    },
}


def write_recipes(designs, round_no, out_dir=RECIPES):
    """One short recipe per sample: recipes/kolo_<n>/<sample>.txt (Czech) and <sample>_en.txt (English)."""
    cur = designs[designs["round"] == round_no]
    folder = Path(out_dir) / f"kolo_{round_no}"
    folder.mkdir(parents=True, exist_ok=True)
    ml5 = lambda v: 5 * round(v / 5)
    for _, r in cur.iterrows():
        a = core.batch_amounts(r.Y, r.S, r.A, r.C, r.V, r.batch_ml, r.spirit_abv)
        for lang, T in RECIPE_TEXT.items():
            d = T["dairy"]
            dairy = d["and"].join(d[k] for k in ("cream", "milk") if ml5(a[f"{k}_ml"]))
            n_yolks = round(a["yolk_g"] / core.YOLK_G)   # whole yolks (designs use Y = n / batch litres)
            lines = [T["title"].format(rnd=round_no, s=r["sample"], ml=f"{r.batch_ml:.0f}"), "", T["ingredients"],
                     T["yolk"].format(g=f"{a['yolk_g']:.0f}", n=n_yolks),
                     T["sugar"].format(g=f"{a['sugar_g']:.0f}")]
            lines += [T[k].format(ml=ml5(a[f"{k}_ml"])) for k in ("cream", "milk") if ml5(a[f"{k}_ml"])]
            lines += [T["rum"].format(abv=f"{r.spirit_abv:.0f}", ml=ml5(a["spirit_ml"])),
                      T["pods"].format(n=core.fmt_pods(a["vanilla_pods"], T["decimal"])), "", T["method"]]
            steps = [s.format(dairy=dairy, s=r["sample"]) for s in T["steps"]]
            if lang == "cs":   # "2. Smetanu a mléko …" starts the sentence
                steps[1] = steps[1].replace(dairy, dairy.capitalize(), 1)
            lines += steps + [""]
            name = f"{r['sample']}.txt" if lang == "cs" else f"{r['sample']}_{lang}.txt"
            (folder / name).write_text("\n".join(lines), encoding="utf-8")
    print(f"Recepty / recipes: recipes/kolo_{round_no}/ ({', '.join(cur['sample'])}.txt, *_en.txt)")


def stop_if_no_ratings(ratings):
    if len(ratings) == 0:
        raise Stop("No ratings yet. Cook, taste, fill in data/ratings.csv, then Run All again.")


# ---------------------------------------------------------------- scores
def score_table(scores):
    """Best first. Score = taster-corrected 1–9 liking; ± = uncertainty."""
    t = pd.concat([scores[["rounds", "samples"]].rename(columns=str.title), _nice_params(scores)], axis=1)
    t["Score"] = scores["score"].round(1)
    t["±"] = scores["se"].round(1)
    t["Tasters"] = scores["n"]
    return t.reset_index(drop=True).style.hide(axis="index").bar(subset="Score", vmin=1, vmax=9, color="#cfe2f8")


def plot_progress(designs, ratings, scores):
    d = designs.assign(recipe=core.recipe_key(designs))
    s = scores.assign(recipe=core.recipe_key(scores))
    pr = d.merge(s[["recipe", "score", "se"]], on="recipe")
    pr = pr[pr["round"].isin(set(ratings["round"]))]
    best = pr.groupby("round")["score"].max().cummax()
    rounds = sorted(pr["round"].unique())

    x = pr["round"] + pr["sample"].map(lambda v: (ord(v) - ord("A") - 1.5) * 0.12)
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.errorbar(x, pr["score"], yerr=pr["se"], fmt="o", ms=8, color=BLUE, elinewidth=1, label="sample")
    for xi, (_, r) in zip(x, pr.iterrows()):
        ax.annotate(r['sample'], (xi, r.score), xytext=(6, 4), textcoords="offset points", color=INK2, fontsize=9)
    ax.plot(best.index, best.values, color=ORANGE, drawstyle="steps-post", marker="_", ms=24, mew=2,
            label="best so far")
    ax.set(xlabel="Round", ylabel="Score (1–9)", title="Progress", xticks=rounds,
           xlim=(rounds[0] - 0.5, rounds[-1] + 0.5))
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    plt.show()


# ---------------------------------------------------------------- JAR
def plot_jar(designs, ratings):
    lr = int(ratings["round"].max())
    jar = ratings[ratings["round"] == lr].groupby("sample")[core.JAR_COLS].mean()
    titles = {"sweet_jar": "Sweetness", "alcohol_jar": "Alcohol", "thick_jar": "Thickness", "vanilla_jar": "Vanilla"}
    fig, axes = plt.subplots(1, len(core.JAR_COLS), figsize=(12, 2.8), sharey=True, gridspec_kw={"wspace": 0.3})
    for ax, c in zip(axes, core.JAR_COLS):
        ax.barh(jar.index, jar[c], color=BLUE, height=0.6)
        ax.axvline(0, color=INK, lw=1)
        ax.set(xlim=(-2.7, 2.7), title=titles[c], xticks=[-2, 0, 2])
        ax.set_xticklabels(["less", "keep", "more"])
        for v, x in zip(jar.index, jar[c]):
            ax.annotate(f"{x:+.1f}", (x, v), xytext=(4 if x >= 0 else -4, 0), textcoords="offset points",
                        ha="left" if x >= 0 else "right", va="center", fontsize=8, color=INK2)
        ax.grid(axis="y", visible=False)
    axes[0].set_ylabel(f"Round {lr}")
    axes[0].invert_yaxis()
    plt.show()

    ideal = core.jar_just_right(core.fit_jar(designs, ratings)).dropna(subset=["just right ≈"])
    fmt = {"S": "{:.0f} g/L sugar", "A": "{:.1f} % alcohol", "V": "{:.1f} vanilla pods/L"}
    parts = [fmt[r.param].format(r["just right ≈"]) for _, r in ideal.iterrows() if r.note == "inside range"]
    if parts:
        print("Tasters' 'just right' estimate: " + ", ".join(parts))


# ---------------------------------------------------------------- model
def plot_model(gp, scores, spirit_abv=core.SPIRIT_ABV, batch_ml=core.BATCH_ML):
    """Predicted score along each parameter, others held at the best guess."""
    star = core.best_predicted(gp, spirit_abv, batch_ml=batch_ml)
    fig, axes = plt.subplots(1, len(core.PARAMS), figsize=(14, 3), sharey=True)
    for ax, p in zip(axes, core.PARAMS):
        lo, hi = core.BOUNDS[p]
        grid = np.linspace(lo, hi, 120)
        X = np.tile(star[core.PARAMS].to_numpy(float), (len(grid), 1))
        X[:, core.PARAMS.index(p)] = grid
        mu, sd = gp.predict(core.to_unit(X), return_std=True)
        ax.fill_between(grid, mu - 2 * sd, mu + 2 * sd, color=BLUE, alpha=0.15, lw=0, label="uncertainty")
        ax.plot(grid, mu, color=BLUE, label="predicted score")
        ax.axvline(star[p], color=ORANGE, lw=1.2, ls="--", label="best guess")
        ax.plot(scores[p], np.full(len(scores), 0.02), "|", color=INK, ms=10,
                transform=ax.get_xaxis_transform(), label="tried")
        ax.set(xlabel=core.LABELS[p], xlim=(lo, hi))
    axes[0].set(ylabel="Predicted score", ylim=(1, 9))
    plt.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.1))
    plt.show()
    print("Best guess: " + ", ".join(f"{NICE[p]} {round(star[p], 2):g}" for p in core.PARAMS)
          + f"  →  score {star.pred_score:.1f} ± {star.pred_sd:.1f}")


# ---------------------------------------------------------------- next round
def next_round(designs, ratings, scores, gp, batch_ml=core.BATCH_ML, spirit_abv=core.SPIRIT_ABV, seed=2026, demo=False):
    """Propose 4 samples (1 = best so far, 3 new; letters shuffled) and print their weighing table."""
    todo = _untasted(designs, ratings)
    if todo and not demo:
        print(f"Round {todo[0]} is planned but not tasted yet. Taste it first.")
        return None
    rnd = int(designs["round"].max()) + 1
    prop = core.propose(scores, gp, core.fit_jar(designs, ratings), spirit_abv=spirit_abv, seed=seed, batch_ml=batch_ml)
    # bottles are labelled with these letters, so the repeat must not always be "A"
    prop = prop.sample(frac=1, random_state=seed + rnd).reset_index(drop=True)
    new = core.to_design_rows(prop, rnd, batch_ml, spirit_abv)
    new["notes"] = np.where(prop["role"].str.startswith("control"), "best so far (repeat)", "new")

    t = _nice_params(new).set_index(new["sample"])
    t["What"] = new["notes"].to_numpy()
    t["Expected score"] = [f"{m:.1f} ± {s:.1f}" for m, s in zip(prop["pred_score"], prop["pred_sd"])]
    print(f"Round {rnd}:")
    display(t.rename_axis("Sample"))
    table = core.weighing_table(new)
    display(table.rename_axis("Sample"))
    print(core.shopping_note(table))
    return new


def save_round(new, data_dir=DATA):
    if new is None:
        return
    core.append_designs(Path(data_dir) / "designs.csv", new)
    print(f"✅ Round {int(new['round'].iloc[0])} saved to data/designs.csv. Set SAVE = False again.")
    write_recipes(new, int(new["round"].iloc[0]))


# ---------------------------------------------------------------- across rounds
def progress_report(designs, ratings):
    """Per round: how good the eggnog got, and how well the model predicted it beforehand.

    For round r the model is refitted on rounds < r only (what it knew when it chose
    round r), then compared with the tasters' scores. Repeats of earlier recipes are
    left out of the prediction check (the model already knew them).
    """
    rounds = sorted(set(ratings["round"]))
    final = core.fit_scores(designs, ratings)
    actual = dict(zip(core.recipe_key(final), final["score"]))
    d = designs[designs["round"].isin(rounds)].assign(recipe=core.recipe_key(designs))
    rows, seen = [], set()
    for r in rounds:
        cur = d[d["round"] == r]
        cur_actual = cur["recipe"].map(actual)
        new = cur[~cur["recipe"].isin(seen)]
        row = {"Round": r, "Mean score": cur_actual.mean(), "Best score": cur_actual.max(),
               "Predicted (new)": np.nan, "Actual (new)": np.nan, "Prediction error": np.nan}
        if r > rounds[0] and len(new):
            past_d = designs[designs["round"] < r]
            past_r = ratings[ratings["round"] < r]
            gp = core.fit_gp(core.fit_scores(past_d, past_r))
            pred = gp.predict(core.to_unit(new[core.PARAMS].to_numpy(float)))
            act = new["recipe"].map(actual).to_numpy()
            row.update({"Predicted (new)": pred.mean(), "Actual (new)": act.mean(),
                        "Prediction error": np.mean(np.abs(pred - act))})
        seen |= set(cur["recipe"])
        rows.append(row)
    t = pd.DataFrame(rows).set_index("Round")
    t["Best so far"] = t["Best score"].cummax()

    if len(rounds) < 2:
        print("Needs at least 2 tasted rounds to show progress.")
        return t.drop(columns="Best score").round(1)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
    a1.plot(t.index, t["Mean score"], "o-", color=BLUE, label="round average (tasters)")
    a1.plot(t.index, t["Predicted (new)"], "o--", color=INK2, mfc="white", label="model expected (new samples)")
    a1.plot(t.index, t["Actual (new)"], "o", color=BLUE, mfc="white", ms=7, label="tasters gave (new samples)")
    a1.plot(t.index, t["Best so far"], "s-", color=ORANGE, ms=4, label="best so far")
    a1.set(title="Is the eggnog getting better?", xlabel="Round", ylabel="Score (1–9)", xticks=rounds, ylim=(1, 9))
    a1.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    a2.bar(t.index, t["Prediction error"], color=BLUE, width=0.6)
    a2.set(title="Is the model learning?", xlabel="Round", ylabel="Avg. prediction error", xticks=rounds,
           ylim=(0, max(1.0, t["Prediction error"].max() * 1.2)))
    a2.grid(axis="x", visible=False)
    for r, e in t["Prediction error"].dropna().items():
        a2.annotate(f"{e:.1f}", (r, e), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK2)
    plt.tight_layout()
    plt.show()
    return t.drop(columns="Best score").round(1)


# ---------------------------------------------------------------- demo study
def simulate_study(rounds=6, tasters=8, seed=1):
    """Run a whole study with fake tasters, starting from the real round 1. Nothing is saved."""
    designs = core.load_data(DATA)[0]
    designs = designs[designs["round"] == 1].copy()
    ratings = pd.DataFrame()
    for r in range(1, rounds + 1):
        cur = designs[designs["round"] == r]
        ratings = pd.concat([ratings, core.simulate_ratings(cur, tasters, seed=seed * 100 + r)],
                            ignore_index=True)
        if r < rounds:
            scores = core.fit_scores(designs, ratings)
            gp = core.fit_gp(scores)
            prop = core.propose(scores, gp, core.fit_jar(designs, ratings), seed=seed * 100 + r)
            designs = pd.concat([designs, core.to_design_rows(prop, r + 1)], ignore_index=True)
    print(f"Simulated {rounds} rounds × 4 samples × {tasters} tasters.")
    return designs, ratings


def demo_summary(scores):
    best = scores.iloc[0]
    x = best[core.PARAMS].to_numpy(float)
    ideal = np.array(list(core.DEMO_IDEAL.values()))
    t = pd.DataFrame([x, ideal], index=["best found", "hidden ideal"], columns=core.PARAMS)
    t = _nice_params(t)
    t["True score"] = [core.demo_true_score(x)[0].round(1), core.demo_true_score(ideal)[0].round(1)]
    return t
