"""Eggnog optimization: recipe calculator, rating model, Bayesian-optimization proposals.

All recipe parameters are per litre of finished eggnog (see README.md / CLAUDE.md):
    Y  yolks per litre
    S  sugar, g per litre
    A  final alcohol, % ABV
    C  cream fraction of the dairy (0 = all milk, 1 = all cream)
    V  vanilla pods per litre
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

# ---------------------------------------------------------------- constants
PARAMS = ["Y", "S", "A", "C", "V"]
BOUNDS = {"Y": (3.0, 12.0), "S": (80.0, 300.0), "A": (5.0, 20.0), "C": (0.0, 1.0), "V": (0.5, 3.0)}
LABELS = {
    "Y": "Yolks per litre",
    "S": "Sugar [g/L]",
    "A": "Alcohol [% ABV]",
    "C": "Cream fraction of dairy",
    "V": "Vanilla [pods/L]",
}
ROUNDING = {"S": 5.0, "A": 0.5, "C": 0.05, "V": 0.5}  # proposal steps; Y = whole yolks per batch (_round_params)
BATCH_ML = 600.0  # default ml per sample (~10 % is lost to foam, strainer and pot)

YOLK_G = 15.0  # mass of one yolk [g] (user: assume 15 g)
YOLK_DENSITY = 1.03  # [g/ml]
SUGAR_ML_PER_G = 0.63  # volume dissolved sugar adds [ml/g]
MIN_DAIRY_ML_PER_L = 300.0  # feasibility constraint
SPIRIT_ABV = 35.0  # % ABV of the rum actually used

# "How would you change it?" answers: -2 much less … 0 keep … +2 much more (not intensity)
JAR_COLS = ["sweet_jar", "alcohol_jar", "thick_jar", "vanilla_jar"]
JAR_PARAMS = {"sweet_jar": ["S"], "alcohol_jar": ["A"], "thick_jar": ["Y", "C"], "vanilla_jar": ["V"]}

DESIGN_COLS = ["round", "sample", "code", *PARAMS, "spirit_abv", "batch_ml", "notes"]
RATING_COLS = ["round", "taster", "sample", "overall", *JAR_COLS, "comment"]


# ---------------------------------------------------------------- recipe calculator
def batch_amounts(Y, S, A, C, V=1.0, batch_ml=BATCH_ML, spirit_abv=SPIRIT_ABV) -> dict:
    """Ingredient amounts for one batch. Works on scalars or numpy arrays."""
    f = batch_ml / 1000.0
    yolk_g = Y * f * YOLK_G
    sugar_g = S * f
    spirit_ml = A * batch_ml / spirit_abv
    dairy_ml = batch_ml - yolk_g / YOLK_DENSITY - SUGAR_ML_PER_G * sugar_g - spirit_ml
    return {
        "yolk_g": yolk_g,
        "sugar_g": sugar_g,
        "spirit_ml": spirit_ml,
        "cream_ml": C * dairy_ml,
        "milk_ml": (1 - C) * dairy_ml,
        "vanilla_pods": V * f,  # volume negligible
        "dairy_ml_per_L": dairy_ml / f,
    }


def is_feasible(X: np.ndarray, spirit_abv=SPIRIT_ABV) -> np.ndarray:
    """X: (n, 5) array in real units [Y, S, A, C, V]. True where dairy >= minimum."""
    X = np.atleast_2d(X)
    d = batch_amounts(*X.T, batch_ml=1000.0, spirit_abv=spirit_abv)["dairy_ml_per_L"]
    return d >= MIN_DAIRY_ML_PER_L


def weighing_table(designs: pd.DataFrame) -> pd.DataFrame:
    """Rounded kitchen amounts per sample plus a TOTAL row."""
    rows = []
    for _, r in designs.iterrows():
        a = batch_amounts(r.Y, r.S, r.A, r.C, r.V, r.batch_ml, r.spirit_abv)
        rows.append(
            {
                "sample": r['sample'],
                "yolks [pcs]": round(a["yolk_g"] / YOLK_G),
                "yolk [g]": round(a["yolk_g"]),
                "sugar [g]": round(a["sugar_g"]),
                "rum [ml]": 5 * round(a["spirit_ml"] / 5),
                "cream [ml]": 5 * round(a["cream_ml"] / 5),
                "milk [ml]": 5 * round(a["milk_ml"] / 5),
                "vanilla [pods]": round(a["vanilla_pods"] * 4) / 4,
            }
        )
    t = pd.DataFrame(rows).set_index("sample")
    t.loc["TOTAL"] = t.sum()
    return t


def shopping_note(table: pd.DataFrame) -> str:
    tot = table.loc["TOTAL"]
    eggs = int(tot["yolks [pcs]"]) + 2  # spare for broken yolks
    return (
        f"Buy: {eggs} eggs, {tot['sugar [g]']:.0f} g powdered sugar, "
        f"{tot['rum [ml]']:.0f} ml rum, {tot['cream [ml]']:.0f} ml cream, "
        f"{tot['milk [ml]']:.0f} ml milk, {math.ceil(tot['vanilla [pods]'])} vanilla pods."
    )


def fmt_pods(x: float, decimal=".") -> str:
    """Quarter pods as decimals, no fractions: 0.75 -> '0.75', 1.5 -> '1.5', 2 -> '2'."""
    q = round(x * 4) / 4
    return f"{q:g}".replace(".", decimal)


# ---------------------------------------------------------------- scaling
def to_unit(X: np.ndarray) -> np.ndarray:
    lo = np.array([BOUNDS[p][0] for p in PARAMS])
    hi = np.array([BOUNDS[p][1] for p in PARAMS])
    return (np.asarray(X, float) - lo) / (hi - lo)


def from_unit(U: np.ndarray) -> np.ndarray:
    lo = np.array([BOUNDS[p][0] for p in PARAMS])
    hi = np.array([BOUNDS[p][1] for p in PARAMS])
    return lo + np.asarray(U, float) * (hi - lo)


# ---------------------------------------------------------------- data I/O
def load_data(data_dir: str | Path):
    data_dir = Path(data_dir)
    designs = pd.read_csv(data_dir / "designs.csv", dtype={"code": "string", "notes": "string"})
    ratings = pd.read_csv(data_dir / "ratings.csv", dtype={"taster": "string", "comment": "string"})
    validate(designs, ratings)
    return designs, ratings


def validate(designs: pd.DataFrame, ratings: pd.DataFrame) -> None:
    """Raise ValueError with all problems found (not just the first)."""
    errs = []
    if missing := set(DESIGN_COLS) - set(designs.columns):
        errs.append(f"designs.csv missing columns {missing}")
    if missing := set(RATING_COLS) - set(ratings.columns):
        errs.append(f"ratings.csv missing columns {missing}")
    if errs:
        raise ValueError("\n".join(errs))

    if designs.duplicated(["round", "sample"]).any():
        errs.append("designs.csv: duplicate (round, sample) rows")
    for p in PARAMS:
        lo, hi = BOUNDS[p]
        bad = designs[(designs[p] < lo - 1e-9) | (designs[p] > hi + 1e-9)]
        if len(bad):
            errs.append(f"designs.csv: {p} outside {BOUNDS[p]} in rows {bad.index.tolist()}")

    if len(ratings):
        keys = set(zip(designs["round"], designs["sample"]))
        unknown = [k for k in zip(ratings["round"], ratings["sample"]) if k not in keys]
        if unknown:
            errs.append(f"ratings.csv: (round, sample) not in designs.csv: {sorted(set(unknown))}")
        bad = ratings[~ratings["overall"].between(1, 9)]
        if len(bad):
            errs.append(f"ratings.csv: overall not in 1..9 in rows {bad.index.tolist()}")
        for c in JAR_COLS:
            v = ratings[c].dropna()
            if (~v.between(-2, 2)).any():
                errs.append(f"ratings.csv: {c} not in -2..2")
        if ratings.duplicated(["round", "taster", "sample"]).any():
            errs.append("ratings.csv: a taster rated the same sample twice in one round")
    if errs:
        raise ValueError("\n".join(errs))


def append_designs(path: str | Path, new: pd.DataFrame) -> None:
    """Append proposed rows. Refuses if that round already exists (never rewrite history)."""
    path = Path(path)
    old = pd.read_csv(path)
    rounds = set(new["round"])
    if rounds & set(old["round"]):
        raise ValueError(f"Round(s) {rounds} already in {path.name}; not appending twice.")
    new[DESIGN_COLS].to_csv(path, mode="a", header=False, index=False, float_format="%g")  # 5.6, not 5.6000000000000005


# ---------------------------------------------------------------- rating model
def recipe_key(df: pd.DataFrame) -> pd.Series:
    """Same parameters = same recipe (e.g. the control repeated across rounds)."""
    return df[PARAMS].astype(float).round(3).astype(str).agg("|".join, axis=1)


def fit_scores(designs: pd.DataFrame, ratings: pd.DataFrame, taster_shrink=2.0) -> pd.DataFrame:
    """Per-recipe liking score corrected for taster bias.

    Model: overall = mu[recipe] + b[taster] + noise, with ridge penalty
    `taster_shrink` on b (a random taster intercept). Taster offsets absorb people
    who score everything high/low; a recipe repeated across rounds links rounds.
    Returns one row per unique recipe: params, score (mu), se, n, raw mean, rounds.
    """
    d = designs.assign(recipe=recipe_key(designs))
    r = ratings.merge(d[["round", "sample", "recipe", *PARAMS]], on=["round", "sample"])
    recipes = sorted(r["recipe"].unique())
    tasters = sorted(r["taster"].unique())
    R, T, n = len(recipes), len(tasters), len(r)

    M = np.zeros((n, R + T))
    M[np.arange(n), r["recipe"].map({k: i for i, k in enumerate(recipes)})] = 1
    M[np.arange(n), R + r["taster"].map({k: i for i, k in enumerate(tasters)}).to_numpy()] = 1
    y = r["overall"].to_numpy(float)
    P = np.diag([1e-6] * R + [taster_shrink] * T)
    A = M.T @ M + P
    coef = np.linalg.solve(A, M.T @ y)
    resid = y - M @ coef
    dof = max(n - R - T / 2, 1)
    sigma2 = max(resid @ resid / dof, 0.5)  # floor: ~0.7 scale points noise
    se = np.sqrt(sigma2 * np.diag(np.linalg.inv(A))[:R])

    out = (
        r.groupby("recipe")
        .agg(**{p: (p, "first") for p in PARAMS}, n=("overall", "size"),
             raw_mean=("overall", "mean"),
             rounds=("round", lambda s: ",".join(map(str, sorted(set(s))))),
             samples=("sample", lambda s: ",".join(sorted(set(s)))))
        .loc[recipes]
    )
    out[PARAMS] = out[PARAMS].astype(float).round(3)
    out["score"] = coef[:R]
    out["se"] = se
    out.attrs["taster_offset"] = dict(zip(tasters, coef[R:].round(3).tolist()))  # plain dict: pandas 3 attrs
    out.attrs["sigma"] = math.sqrt(sigma2)
    return out.reset_index(drop=True).sort_values("score", ascending=False)


# ---------------------------------------------------------------- JAR ("just about right")
def fit_jar(designs: pd.DataFrame, ratings: pd.DataFrame) -> dict:
    """Linear fit of each JAR answer on its matching parameter(s), in unit scale.

    Returns {jar_col: (intercept, coef_vector_over_PARAMS)}; parameters not
    linked to that question get coefficient 0.
    """
    r = ratings.merge(designs[["round", "sample", *PARAMS]], on=["round", "sample"])
    U = to_unit(r[PARAMS].to_numpy())
    fits = {}
    for col, ps in JAR_PARAMS.items():
        ok = r[col].notna().to_numpy()
        if ok.sum() < 3:
            continue
        idx = [PARAMS.index(p) for p in ps]
        X = np.column_stack([np.ones(ok.sum()), U[ok][:, idx]])
        lam = np.diag([0.0] + [0.1] * len(idx))  # mild ridge, tiny data
        b = np.linalg.solve(X.T @ X + lam, X.T @ r.loc[ok, col].to_numpy(float))
        w = np.zeros(len(PARAMS))
        w[idx] = b[1:]
        fits[col] = (b[0], w)
    return fits


def jar_just_right(fits: dict) -> pd.DataFrame:
    """For single-parameter JAR questions: the level where the fit crosses 0."""
    rows = []
    for col, (b0, w) in fits.items():
        for p in JAR_PARAMS[col]:
            i = PARAMS.index(p)
            slope = w[i]
            if len(JAR_PARAMS[col]) == 1 and abs(slope) > 1e-6:
                u = -b0 / slope
                lo, hi = BOUNDS[p]
                val = lo + u * (hi - lo)
                where = "inside range" if 0 <= u <= 1 else "OUTSIDE range"
            else:
                val, where = np.nan, "(multi-parameter fit)"
            rows.append({"question": col, "param": p,
                         "slope per full range": slope, "just right ≈": val, "note": where})
    return pd.DataFrame(rows)


def jar_penalty(fits: dict, U: np.ndarray) -> np.ndarray:
    """Sum of squared predicted JAR deviations at unit-scale points U."""
    pen = np.zeros(len(U))
    for b0, w in fits.values():
        pen += (b0 + U @ w) ** 2
    return pen


# ---------------------------------------------------------------- Gaussian process
def fit_gp(scores: pd.DataFrame, seed=0) -> GaussianProcessRegressor:
    X = to_unit(scores[PARAMS].to_numpy())
    y = scores["score"].to_numpy(float)
    ystd = y.std() if y.std() > 1e-9 else 1.0
    # Measurement noise per recipe is known (se from the rating model) -> alpha.
    if len(y) < 3 * len(PARAMS):
        # Too few recipes to learn hyperparameters: maximum likelihood tends to
        # explain everything as noise. Fix them instead: signal variance = data
        # variance (normalize_y), one length scale of 0.6 of each parameter range.
        kernel = ConstantKernel(1.0, "fixed") * Matern(0.6, "fixed", nu=2.5)
        optimizer = None
    else:
        # Enough data: learn one length scale per parameter (ARD) + extra noise.
        kernel = (ConstantKernel(1.0, (0.1, 10.0))
                  * Matern(np.full(len(PARAMS), 0.6), (0.3, 5.0), nu=2.5)
                  + WhiteKernel(0.02, (1e-4, 0.3)))
        optimizer = "fmin_l_bfgs_b"
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=(scores["se"].to_numpy() / ystd) ** 2 + 1e-6,
        normalize_y=True,
        optimizer=optimizer,
        n_restarts_optimizer=10,
        random_state=seed,
    )
    with warnings.catch_warnings():  # hyperparameters hitting bounds is normal with tiny n
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(X, y)
    return gp


def feasible_candidates(n=4096, spirit_abv=SPIRIT_ABV, seed=0, batch_ml=BATCH_ML) -> np.ndarray:
    """Sobol points in real units, rounded to kitchen steps, feasible only."""
    X = _round_params(from_unit(qmc.Sobol(len(PARAMS), seed=seed).random(n)), batch_ml)
    X = np.unique(X, axis=0)
    return X[is_feasible(X, spirit_abv)]


def best_predicted(gp, spirit_abv=SPIRIT_ABV, seed=0, batch_ml=BATCH_ML) -> pd.Series:
    """Feasible recipe with the highest GP mean (may be untried)."""
    X = feasible_candidates(8192, spirit_abv, seed, batch_ml)
    mu, sd = gp.predict(to_unit(X), return_std=True)
    i = int(np.argmax(mu))
    return pd.Series({**dict(zip(PARAMS, X[i])), "pred_score": mu[i], "pred_sd": sd[i]})


def _round_params(X: np.ndarray, batch_ml=BATCH_ML) -> np.ndarray:
    """Kitchen steps. Y: whole yolks per batch (e.g. 600 ml -> 2..7 yolks -> Y = n / 0.6 per litre)."""
    X = X.copy()
    f = batch_ml / 1000.0
    for j, p in enumerate(PARAMS):
        if p == "Y":
            lo, hi = math.ceil(BOUNDS["Y"][0] * f - 1e-9), math.floor(BOUNDS["Y"][1] * f + 1e-9)
            X[:, j] = np.clip(np.round(X[:, j] * f), lo, hi) / f
        else:
            step = ROUNDING[p]
            X[:, j] = np.clip(np.round(X[:, j] / step) * step, *BOUNDS[p])
    return X


def propose(scores, gp, jar_fits=None, *, n_new=3, jar_weight=0.5, min_dist=0.15,
            spirit_abv=SPIRIT_ABV, n_candidates=2048, seed=0, batch_ml=BATCH_ML):
    """Next round = 1 control (best tried recipe by GP mean) + n_new Thompson samples.

    Thompson sampling: draw a function from the GP posterior, take its maximiser.
    Each draw is a plausible "true taste landscape", so points land where the
    model thinks it's good OR where it is unsure. The JAR penalty (score points
    per squared JAR unit) nudges away from regions where people want a change.
    """
    rng = np.random.default_rng(seed)
    tried_U = to_unit(scores[PARAMS].to_numpy())

    # control: tried recipe with highest posterior mean
    mu_tried = gp.predict(tried_U)
    best = scores.iloc[int(np.argmax(mu_tried))]
    control = best[PARAMS].to_numpy(float)

    cand_X = feasible_candidates(n_candidates, spirit_abv, seed, batch_ml)
    cand_U = to_unit(cand_X)

    pen = jar_weight * jar_penalty(jar_fits, cand_U) if jar_fits else 0.0
    draws = gp.sample_y(cand_U, n_samples=50 * n_new, random_state=int(rng.integers(1 << 31)))

    chosen_U = [to_unit(control)]
    chosen_X = [control]
    for k in range(draws.shape[1]):
        if len(chosen_X) == n_new + 1:
            break
        obj = draws[:, k] - pen
        ref = np.vstack([tried_U, *chosen_U])
        dist = np.min(np.linalg.norm(cand_U[:, None, :] - ref[None, :, :], axis=2), axis=1)
        obj = np.where(dist >= min_dist, obj, -np.inf)
        i = int(np.argmax(obj))
        if np.isfinite(obj[i]):
            chosen_U.append(cand_U[i])
            chosen_X.append(cand_X[i])

    X = np.array(chosen_X)
    mu, sd = gp.predict(to_unit(X), return_std=True)
    out = pd.DataFrame(X, columns=PARAMS)
    out["role"] = ["control (best so far)"] + ["explore/exploit"] * (len(X) - 1)
    out["pred_score"] = mu
    out["pred_sd"] = sd
    return out


def to_design_rows(proposal: pd.DataFrame, round_no: int, batch_ml=BATCH_ML, spirit_abv=SPIRIT_ABV):
    d = proposal[PARAMS].copy()
    d.insert(0, "sample", list("ABCDEFGH"[: len(d)]))
    d.insert(0, "round", round_no)
    d.insert(2, "code", "")
    d["spirit_abv"] = spirit_abv
    d["batch_ml"] = batch_ml
    d["notes"] = proposal["role"].to_numpy()
    return d[DESIGN_COLS]


# ---------------------------------------------------------------- demo data
DEMO_IDEAL = {"Y": 8.0, "S": 170.0, "A": 13.0, "C": 0.6, "V": 2.0}  # hidden "perfect eggnog" of the fake tasters


def demo_true_score(X) -> np.ndarray:
    """True average liking (1–9 scale) of the fake tasters for recipes X (n, 4)."""
    dev = to_unit(np.atleast_2d(np.asarray(X, float))) - to_unit([list(DEMO_IDEAL.values())])[0]
    return 8.0 - 12 * np.sum(dev**2, axis=1)


def simulate_ratings(designs: pd.DataFrame, n_tasters=8, seed=0) -> pd.DataFrame:
    """Fake ratings from a made-up 'true' taste function. For trying the notebook only.

    Each fake taster has a fixed personal bias (same in every round) plus noise.
    """
    rng = np.random.default_rng(seed)
    bias = np.random.default_rng(12345).normal(0, 0.8, n_tasters)
    ideal = to_unit([list(DEMO_IDEAL.values())])[0]
    rows = []
    for _, r in designs.iterrows():
        x = r[PARAMS].to_numpy(float)
        dev = to_unit(x) - ideal
        true = demo_true_score(x)[0]
        for t in range(n_tasters):
            # desired change: too much (dev > 0) -> wants less (negative)
            jar = np.clip(np.round(-np.array([dev[1], dev[2], dev[0] + 0.5 * dev[3], dev[4]]) * 4
                                   + rng.normal(0, 0.5, len(JAR_COLS))), -2, 2).astype(int) + 0
            rows.append({
                "round": r["round"], "taster": f"T{t + 1}", "sample": r['sample'],
                "overall": int(np.clip(round(true + bias[t] + rng.normal(0, 1.0)), 1, 9)),
                "sweet_jar": jar[0], "alcohol_jar": jar[1], "thick_jar": jar[2], "vanilla_jar": jar[3],
                "comment": "",
            })
    return pd.DataFrame(rows)
