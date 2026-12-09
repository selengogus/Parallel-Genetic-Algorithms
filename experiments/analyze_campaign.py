from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# ** STYLE **
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
PROBLEM_COLOR = {"tsp": BLUE, "rastrigin": ORANGE, "knapsack": AQUA, "rastrigin_costly": YELLOW}
PROBLEM_MARKER = {"tsp": "o", "rastrigin": "s", "knapsack": "^", "rastrigin_costly": "D"}
PROBLEM_NAME = {
    "tsp": "TSP berlin52",
    "rastrigin": "Rastrigin n=30",
    "knapsack": "Knapsack n=500",
    "rastrigin_costly": "Rastrigin +1 ms/eval",
}
MODEL_COLOR = {"sequential": BLUE, "island4": ORANGE, "island8": AQUA, "mw4": ORANGE}
LOWER_IS_BETTER = {"tsp": True, "rastrigin": True, "knapsack": False}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": TEXT_2,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "lines.markersize": 7,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
    }
)


def _save(fig, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def _split(variant: str) -> tuple[str, str]:
    """'tsp/island4' to ('tsp', 'island4')."""
    first, second = variant.split("/", 1)
    return first, second


def _label_line_end(ax, x, y, text, color) -> None:
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT)


def _md_table(df: pd.DataFrame, floatfmt: dict | None = None) -> str:
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(format(v, floatfmt.get(c, ".3g")))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def a12(x: np.ndarray, y: np.ndarray, lower_is_better: bool) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    better = (x[:, None] < y[None, :]) if lower_is_better else (x[:, None] > y[None, :])
    ties = x[:, None] == y[None, :]
    return float((better.sum() + 0.5 * ties.sum()) / (len(x) * len(y)))


def a12_size(a: float) -> str:
    d = abs(a - 0.5)
    return "negligible" if d < 0.06 else "small" if d < 0.14 else "medium" if d < 0.21 else "large"


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


# E1
def table_e1(res: Path) -> tuple[str, pd.DataFrame]:
    rows = []
    for prob in ("tsp", "rastrigin", "knapsack"):
        path = res / f"E1_tuning_{prob}.csv"
        if not path.is_file():
            continue
        d = pd.read_csv(path)
        g = d.groupby(["population_size", "generations", "mutation_prob", "tournament_size"])["best_objective"]
        summary = g.agg(["mean", "std", "count"]).reset_index()
        summary = summary.sort_values("mean", ascending=LOWER_IS_BETTER[prob])
        best = summary.iloc[0]
        worst = summary.iloc[-1]
        rows.append(
            {
                "problem": PROBLEM_NAME[prob],
                "configs tried": len(summary),
                "best N": int(best["population_size"]),
                "best G": int(best["generations"]),
                "best p_m": best["mutation_prob"],
                "best k": int(best["tournament_size"]),
                "best mean ± std": f"{best['mean']:.4g} ± {best['std']:.2g}",
                "worst config mean": f"{worst['mean']:.4g}",
            }
        )
    df = pd.DataFrame(rows)
    return "## Table 1 — E1 tuning (sequential GA, 48,000 evaluations, 10 seeds per config)\n\n" + _md_table(df), df


#E2 - E3
def speedup_frame(csv: Path, prefix: str) -> pd.DataFrame:
    d = pd.read_csv(csv)
    d[["prob", "model"]] = d["variant"].apply(lambda v: pd.Series(_split(v)))
    t = d.groupby(["prob", "model"]).agg(mean=("wall_seconds", "mean"), std=("wall_seconds", "std"),
                                          evals=("n_evaluations", "mean")).reset_index()
    out = []
    for prob, g in t.groupby("prob", sort=False):
        seq = g[g["model"] == "sequential"].iloc[0]
        t_seq, e_seq = float(seq["mean"]), float(seq["evals"])
        for _, r in g.iterrows():
            if r["model"] == "sequential":
                continue
            p = int(r["model"].replace(prefix, ""))
            raw = t_seq / r["mean"]
            norm = (t_seq / e_seq) / (r["mean"] / r["evals"])
            out.append({"prob": prob, "p": p, "time": r["mean"], "time_std": r["std"], "t_seq": t_seq,
                        "raw_speedup": raw, "eval_ratio": r["evals"] / e_seq,
                        "speedup": norm, "efficiency": norm / p})
    return pd.DataFrame(out).sort_values(["prob", "p"])


def fig_speedup(df: pd.DataFrame, out: Path, name: str, title: str, xlabel: str) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ps = sorted(df["p"].unique())
    ax.plot(ps, ps, color=TEXT_2, linestyle="--", linewidth=1.2, zorder=1)
    ax.annotate("ideal (S = p)", (ps[-1], ps[-1]), xytext=(-4, 6), textcoords="offset points",
                ha="right", fontsize=9, color=TEXT_2)
    ax.axhline(1, color=TEXT_2, linewidth=1, zorder=1)
    order = [p for p in PROBLEM_COLOR if p in set(df["prob"])]
    for prob in order:
        g = df[df["prob"] == prob]
        ax.plot(g["p"], g["speedup"], color=PROBLEM_COLOR[prob], marker=PROBLEM_MARKER[prob],
                markeredgecolor="white", markeredgewidth=1.5, label=PROBLEM_NAME[prob], zorder=3)

    ends = sorted(((float(df[df["prob"] == p]["speedup"].iloc[-1]), p) for p in order))
    placed: list[float] = []
    for y, prob in ends:
        y_lab = y
        for prev in placed:
            if abs(y_lab - prev) < 0.35:
                y_lab = prev + 0.35
        placed.append(y_lab)
        ax.annotate(f"{PROBLEM_NAME[prob]}  {y:.2f}×", (ps[-1], y), xytext=(ps[-1] + 0.25, y_lab),
                    textcoords="data", va="center", fontsize=9, color=TEXT)
    ax.set_xticks(ps)
    ax.set_xlim(0.7, ps[-1] + 3.6)
    ax.set_ylim(0, max(ps) + 0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("speedup per evaluation\n(time per evaluation: sequential ÷ parallel)")
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left")
    _save(fig, out, name)


def table_speedup(df: pd.DataFrame, title: str) -> tuple[str, pd.DataFrame]:
    rows = []
    for prob in [p for p in PROBLEM_COLOR if p in set(df["prob"])]:
        g = df[df["prob"] == prob]
        row = {"problem": PROBLEM_NAME[prob], "T_seq [s]": float(g["t_seq"].iloc[0])}
        for _, r in g.iterrows():
            cell = f"{r['speedup']:.2f}× ({r['efficiency']:.0%})"
            if abs(r["eval_ratio"] - 1) > 0.005:
                cell += f" · raw {r['raw_speedup']:.2f}×, {r['eval_ratio']:.0%} of evals"
            row[f"p={int(r['p'])}"] = cell
        rows.append(row)
    t = pd.DataFrame(rows)
    note = ("speedup per evaluation × (efficiency = speedup / p). Where the parallel model did fewer "
            "evaluations than the sequential GA, the raw wall-clock ratio and the share of evaluations are shown too.")
    return f"## {title}\n\n{note}\n\n" + _md_table(t, {"T_seq [s]": ".2f"}), t


# E4
def quality(res: Path, out: Path) -> tuple[str, pd.DataFrame]:
    d = pd.read_csv(res / "E4_quality.csv")
    d[["prob", "model"]] = d["variant"].apply(lambda v: pd.Series(_split(v)))
    fair = False
    if (res / "E4b_quality_equal_budget.csv").is_file():
        b = pd.read_csv(res / "E4b_quality_equal_budget.csv")
        b[["prob", "model"]] = b["variant"].apply(lambda v: pd.Series(_split(v)))
        b["model"] = b["model"].str.replace("_equal", "", regex=False)
        counts = b.groupby(["prob", "model"]).size()
        fair = len(counts) == 6 and int(counts.min()) >= 2
    if fair:
        unequal = d[d["model"] != "sequential"].copy()
        d = pd.concat([d[d["model"] == "sequential"], b], ignore_index=True)
    models = ["sequential", "island4", "island8"]
    probs = ["tsp", "rastrigin", "knapsack"]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
    for ax, prob in zip(axes, probs):
        data = [d[(d["prob"] == prob) & (d["model"] == m)]["best_objective"].to_numpy() for m in models]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=True,
                        medianprops={"color": TEXT, "linewidth": 1.5},
                        whiskerprops={"color": TEXT_2}, capprops={"color": TEXT_2},
                        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": TEXT_2, "markeredgecolor": "none"})
        for patch, m in zip(bp["boxes"], models):
            patch.set_facecolor(MODEL_COLOR[m])
            patch.set_alpha(0.85)
            patch.set_edgecolor("white")
        ax.set_xticks([1, 2, 3], ["sequential", "4 islands", "8 islands"])
        ax.set_title(PROBLEM_NAME[prob], loc="left")
        better = "lower is better" if LOWER_IS_BETTER[prob] else "higher is better"
        ax.set_ylabel(f"best value found ({better})")
        if prob == "rastrigin":
            ax.set_yscale("log")
        ax.grid(axis="x", visible=False)
    budget = "same number of evaluations (E4b)" if fair else "same generations (E4)"
    fig.suptitle(f"Final solution quality, {budget}, 30 seeds each",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    _save(fig, out, "fig3_quality")

    rows, pvals = [], []
    for prob in probs:
        seq = d[(d["prob"] == prob) & (d["model"] == "sequential")]["best_objective"].to_numpy()
        for m in ("island4", "island8"):
            isl = d[(d["prob"] == prob) & (d["model"] == m)]["best_objective"].to_numpy()
            p = stats.mannwhitneyu(seq, isl, alternative="two-sided").pvalue
            a = a12(seq, isl, LOWER_IS_BETTER[prob])
            pvals.append(p)
            rows.append({"problem": PROBLEM_NAME[prob], "comparison": f"sequential vs {m}",
                         "median seq": float(np.median(seq)), "median island": float(np.median(isl)),
                         "p (Mann–Whitney)": p, "A12 (seq better)": a, "effect": a12_size(a)})
    for r, ph in zip(rows, holm(pvals)):
        r["p Holm"] = ph
        r["significant (α=0.05)"] = "yes" if ph < 0.05 else "no"
    t = pd.DataFrame(rows)
    md = ("## Table 4 — Quality: sequential vs island model (30 seeds, two-sided Mann–Whitney U, Holm-corrected)\n\n"
          + ("Islands from E4b: given extra generations so they do the same number of fitness evaluations "
             "as the sequential GA.\n\n" if fair else "")
          + "A12 = probability that a random sequential run beats a random island run "
          "(0.5 = no difference; ≥0.71 large).\n\n")
    if fair:
        extra = []
        for prob in probs:
            for m in ("island4", "island8"):
                u = unequal[(unequal["prob"] == prob) & (unequal["model"] == m)]
                f = d[(d["prob"] == prob) & (d["model"] == m)]
                extra.append({"problem": PROBLEM_NAME[prob], "model": m,
                              "median, same generations (E4)": float(u["best_objective"].median()),
                              "evaluations (E4)": int(u["n_evaluations"].mean()),
                              "median, same evaluations (E4b)": float(f["best_objective"].median()),
                              "evaluations (E4b)": int(f["n_evaluations"].mean())})
        t_extra = pd.DataFrame(extra)
        md_extra = ("\n\n### Table 4b — effect of the evaluation budget on the island results\n\n"
                    + _md_table(t_extra, {"median, same generations (E4)": ".5g", "median, same evaluations (E4b)": ".5g"}))
    else:
        md_extra = ""
    return md + _md_table(t, {"p (Mann–Whitney)": ".2g", "p Holm": ".2g", "A12 (seq better)": ".2f",
                              "median seq": ".5g", "median island": ".5g"}) + md_extra, t


# E5
def island_params(res: Path, out: Path) -> tuple[str, pd.DataFrame]:
    d = pd.read_csv(res / "E5_island_params.csv")
    no_mig = pd.read_csv(res / "E5b_no_migration.csv")["best_objective"] if (res / "E5b_no_migration.csv").is_file() else None
    seq_ref = None
    if (res / "E4_quality.csv").is_file():
        e4 = pd.read_csv(res / "E4_quality.csv")
        seq_ref = e4[e4["variant"] == "rastrigin/sequential"]["best_objective"].mean()

    d["M"] = d["migration_interval"].astype(int)
    topo_order = ["ring", "fully_connected", "random"]
    topo_color = {"ring": BLUE, "fully_connected": ORANGE, "random": AQUA}
    topo_marker = {"ring": "o", "fully_connected": "s", "random": "^"}
    topo_name = {"ring": "ring", "fully_connected": "fully connected", "random": "random"}

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    Ms = sorted(d["M"].unique())
    for topo in topo_order:
        g = d[d["topology"] == topo].groupby("M")["best_objective"].median().reindex(Ms)
        ax.plot(Ms, g.values, color=topo_color[topo], marker=topo_marker[topo], markeredgecolor="white",
                markeredgewidth=1.5, label=topo_name[topo], zorder=3)
    if no_mig is not None:
        ax.axhline(no_mig.median(), color=TEXT_2, linestyle="--", linewidth=1.2)
        ax.annotate(f"no migration (median {no_mig.median():.2f})", (Ms[0], no_mig.median()),
                    xytext=(0, 5), textcoords="offset points", fontsize=9, color=TEXT_2)
    if seq_ref is not None:
        ax.axhline(seq_ref, color=TEXT_2, linestyle=":", linewidth=1.2)
        ax.annotate(f"sequential GA (mean {seq_ref:.4f})", (Ms[0], seq_ref), xytext=(0, 4),
                    textcoords="offset points", fontsize=9, color=TEXT_2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(Ms, [str(m) for m in Ms])
    ax.minorticks_off()
    ax.set_xlabel("migration interval M (generations between migrations)")
    ax.set_ylabel("best value found, median over r and seeds\n(Rastrigin, lower is better)")
    ax.set_title("E5 — Migrating more often helps; topology barely matters", loc="left")
    ax.legend(title="topology", loc="upper left", bbox_to_anchor=(0.0, 0.9))
    _save(fig, out, "fig4_island_params")

    lines = ["## Table 5 — E5 island parameters (Rastrigin n=30, 4 islands, 10 seeds per config)\n"]
    factor_rows = []
    for factor, label in (("M", "migration interval M"), ("migration_rate", "migration rate r"), ("topology", "topology")):
        groups = [g["best_objective"].to_numpy() for _, g in d.groupby(factor)]
        h, p = stats.kruskal(*groups)
        med = d.groupby(factor)["best_objective"].median()
        factor_rows.append({"factor": label, "levels (median best)": ", ".join(f"{k}: {v:.3g}" for k, v in med.items()),
                            "Kruskal–Wallis H": h, "p": p})
    ft = pd.DataFrame(factor_rows)
    lines.append(_md_table(ft, {"Kruskal–Wallis H": ".1f", "p": ".2g"}))
    best = (d.groupby(["topology", "M", "migration_rate"])["best_objective"].agg(["mean", "median", "std"])
            .reset_index().sort_values("mean").head(5))
    best = best.rename(columns={"M": "M", "migration_rate": "r", "mean": "mean best", "median": "median best", "std": "std"})
    lines.append("\nBest 5 configurations (by mean):\n")
    lines.append(_md_table(best, {"mean best": ".4f", "median best": ".4f", "std": ".4f"}))
    if no_mig is not None:
        lines.append(f"\nNo migration (E5b): mean {no_mig.mean():.3f} ± {no_mig.std():.3f}, median {no_mig.median():.3f}.")
    return "\n".join(lines), ft


# E6
def fitness_cost(res: Path, out: Path) -> tuple[str, pd.DataFrame]:
    d = pd.read_csv(res / "E6_fitness_cost.csv")
    d[["cost", "model"]] = d["variant"].apply(lambda v: pd.Series(_split(v)))
    t = d.groupby(["cost", "model"], sort=False)["wall_seconds"].mean().unstack()
    ev = d.groupby(["cost", "model"], sort=False)["n_evaluations"].mean().unstack()
    costs = list(dict.fromkeys(d["cost"]))
    t, ev = t.reindex(costs), ev.reindex(costs)
    per_eval = t / ev
    sp = pd.DataFrame({"master–worker (4 workers)": per_eval["sequential"] / per_eval["mw4"],
                       "island (4 islands)": per_eval["sequential"] / per_eval["island4"]})
    labels = [c.replace("cost", "").replace("ms", " ms") for c in costs]

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    x = np.arange(len(costs))
    ax.axhline(1, color=TEXT_2, linewidth=1, zorder=1)
    ax.annotate("sequential (1×)", (x[1] + 0.5, 1), xytext=(0, 4), textcoords="offset points", ha="center",
                fontsize=9, color=TEXT_2)
    ax.axhline(4, color=TEXT_2, linestyle="--", linewidth=1.2, zorder=1)
    ax.annotate("ideal for 4 processes", (x[0], 4), xytext=(0, 5), textcoords="offset points", fontsize=9, color=TEXT_2)
    for (name, series), color, marker in zip(sp.items(), (ORANGE, AQUA), ("s", "^")):
        ax.plot(x, series.values, color=color, marker=marker, markeredgecolor="white", markeredgewidth=1.5,
                label=name, zorder=3)
        ax.annotate(f"{series.values[-1]:.2f}×", (x[-1], series.values[-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.3, len(costs) - 0.5)
    ax.set_ylim(0, 4.6)
    ax.set_xlabel("extra cost per fitness evaluation")
    ax.set_ylabel("speedup per evaluation over sequential")
    ax.set_title("E6 — Master–worker only pays off when fitness is expensive", loc="left")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.0))
    _save(fig, out, "fig5_fitness_cost")

    table = pd.DataFrame({
        "extra cost": labels,
        "T sequential [s]": t["sequential"].values,
        "T master–worker [s]": t["mw4"].values,
        "T island [s]": t["island4"].values,
        "speedup MW": sp.iloc[:, 0].values,
        "speedup island (per eval)": sp.iloc[:, 1].values,
        "speedup island (raw)": (t["sequential"] / t["island4"]).values,
    })
    md = ("## Table 6 — E6 fitness cost (Rastrigin n=30, G=150, 4 processes, 3 seeds)\n\n"
          + _md_table(table, {"T sequential [s]": ".3f", "T master–worker [s]": ".3f", "T island [s]": ".3f",
                              "speedup MW": ".2f", "speedup island (per eval)": ".2f",
                              "speedup island (raw)": ".2f"}))
    return md, table


# E3 QUALITY
def table_e3_quality(res: Path) -> str:
    d = pd.read_csv(res / "E3_island_speedup.csv")
    d[["prob", "model"]] = d["variant"].apply(lambda v: pd.Series(_split(v)))
    g = d.groupby(["prob", "model"], sort=False)["best_objective"].mean().unstack()
    g = g[["sequential", "island1", "island2", "island4", "island8"]].reindex(["tsp", "rastrigin", "knapsack"])
    g.index = [PROBLEM_NAME[p] for p in g.index]
    g = g.reset_index().rename(columns={"index": "problem"})
    return ("## Table 3b — E3 mean best value per number of islands (5 seeds; quality side of the speedup runs)\n\n"
            + _md_table(g, {c: ".5g" for c in g.columns if c != "problem"}))


# E8 - E10

EFS_ORDER = ["standard", "ga_slow_rate", "ga_fast_rate", "standard_half", "efs", "island4", "island8"]
EFS_LABEL = {
    "standard": "standard GA",
    "ga_slow_rate": "GA, slow rate",
    "ga_fast_rate": "GA, fast rate",
    "standard_half": "GA, half budget",
    "efs": "EFS",
    "island4": "4 islands",
    "island8": "8 islands",
}
NEUTRAL = "#a3a3a3"


def _efs_color(model: str) -> str:
    return BLUE if model == "efs" else ORANGE if model.startswith("island") else NEUTRAL


def table_e8(res: Path) -> tuple[str, pd.DataFrame]:
    rows = []
    for prob in ("tsp", "rastrigin", "knapsack"):
        path = res / f"E8_efs_tuning_{prob}.csv"
        if not path.is_file():
            continue
        d = pd.read_csv(path)
        g = d.groupby("variant", sort=False)["best_objective"].agg(["mean", "std"]).reset_index()
        g = g.sort_values("mean", ascending=LOWER_IS_BETTER[prob])
        best, worst = g.iloc[0], g.iloc[-1]
        parts = dict(x.split("=") for x in best["variant"].split("/"))
        # effect of G_in, averaged over the mutation rates
        d["G_in"] = d["variant"].str.extract(r"sub_generations=(\d+)").astype(int)
        by_gin = d.groupby("G_in")["best_objective"].mean()
        rows.append({
            "problem": PROBLEM_NAME[prob],
            "configs": len(g),
            "best slow rate": float(parts["slow_mutation"]),
            "best fast rate": float(parts["fast_mutation"]),
            "best G_in": int(parts["sub_generations"]),
            "best mean ± std": f"{best['mean']:.5g} ± {best['std']:.2g}",
            "worst config mean": f"{worst['mean']:.5g}",
            "mean by G_in": ", ".join(f"{k}: {v:.4g}" for k, v in by_gin.items()),
        })
    df = pd.DataFrame(rows)
    return ("## Table 7 — E8 EFS tuning (10 seeds per config, same evaluations as the tuned standard GA)\n\n"
            + _md_table(df)), df


def efs_quality(res: Path, out: Path) -> tuple[str, pd.DataFrame]:
    d = pd.read_csv(res / "E9_efs_quality.csv")
    d[["prob", "model"]] = d["variant"].apply(lambda v: pd.Series(_split(v)))
    if (res / "E4b_quality_equal_budget.csv").is_file():
        b = pd.read_csv(res / "E4b_quality_equal_budget.csv")
        b[["prob", "model"]] = b["variant"].apply(lambda v: pd.Series(_split(v)))
        b["model"] = b["model"].str.replace("_equal", "", regex=False)
        d = pd.concat([d, b], ignore_index=True)
    probs = [p for p in ("tsp", "rastrigin", "knapsack") if p in set(d["prob"])]
    models = [m for m in EFS_ORDER if m in set(d["model"])]

    fig, axes = plt.subplots(1, len(probs), figsize=(4.6 * len(probs), 4.4))
    axes = np.atleast_1d(axes)
    for ax, prob in zip(axes, probs):
        ms = [m for m in models if not d[(d["prob"] == prob) & (d["model"] == m)].empty]
        data = [d[(d["prob"] == prob) & (d["model"] == m)]["best_objective"].to_numpy() for m in ms]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True,
                        medianprops={"color": TEXT, "linewidth": 1.5},
                        whiskerprops={"color": TEXT_2}, capprops={"color": TEXT_2},
                        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": TEXT_2, "markeredgecolor": "none"})
        for patch, m in zip(bp["boxes"], ms):
            patch.set_facecolor(_efs_color(m))
            patch.set_edgecolor("white")
        ax.set_xticks(range(1, len(ms) + 1), [EFS_LABEL[m] for m in ms], fontsize=9, rotation=35, ha="right",
                      rotation_mode="anchor")
        ax.set_title(PROBLEM_NAME[prob], loc="left")
        ax.set_ylabel("best value found (" + ("lower" if LOWER_IS_BETTER[prob] else "higher") + " is better)")
        if prob == "rastrigin":
            ax.set_yscale("log")
        ax.grid(axis="x", visible=False)
    fig.suptitle("E9 — Evolving Fast and Slow vs standard GAs (same evaluations, 30 seeds; islands from E4b)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    _save(fig, out, "fig6_efs_quality")

    rows, pvals = [], []
    for prob in probs:
        efs = d[(d["prob"] == prob) & (d["model"] == "efs")]["best_objective"].to_numpy()
        for m in models:
            if m == "efs":
                continue
            other = d[(d["prob"] == prob) & (d["model"] == m)]["best_objective"].to_numpy()
            if len(other) < 2 or len(efs) < 2:
                continue
            p = stats.mannwhitneyu(efs, other, alternative="two-sided").pvalue
            a = a12(efs, other, LOWER_IS_BETTER[prob])
            pvals.append(p)
            rows.append({"problem": PROBLEM_NAME[prob], "EFS vs": EFS_LABEL[m],
                         "median EFS": float(np.median(efs)), "median other": float(np.median(other)),
                         "p (Mann–Whitney)": p, "A12 (EFS better)": a, "effect": a12_size(a),
                         "winner": ("EFS" if a > 0.5 else "other") if a12_size(a) != "negligible" else "tie"})
    for r, ph in zip(rows, holm(pvals)):
        r["p Holm"] = ph
        r["significant (α=0.05)"] = "yes" if ph < 0.05 else "no"
        if ph >= 0.05:
            r["winner"] = "no significant difference"
    t = pd.DataFrame(rows)
    md = ("## Table 8 — E9 accuracy: EFS vs standard GAs and islands (30 seeds, Mann–Whitney U, Holm-corrected)\n\n"
          "A12 = probability that a random EFS run beats a random run of the other method "
          "(0.5 = no difference; ≥0.71 large). Islands come from E4b (same seeds, same evaluations).\n\n")
    md += _md_table(t, {"p (Mann–Whitney)": ".2g", "p Holm": ".2g", "A12 (EFS better)": ".2f",
                        "median EFS": ".5g", "median other": ".5g"})
    # who contributes: share of the merged population coming from the fast GA
    efs_rows = d[(d["model"] == "efs") & d.get("extra", pd.Series(dtype=str)).notna()] if "extra" in d else pd.DataFrame()
    if not efs_rows.empty:
        import json as _json

        share = efs_rows.assign(
            fast_share=efs_rows["extra"].apply(lambda x: _json.loads(x).get("fast_share_mean", np.nan)),
            best_fast=efs_rows["extra"].apply(lambda x: _json.loads(x).get("best_from_fast", np.nan)),
        ).groupby("prob")[["fast_share", "best_fast"]].mean().reindex(probs)
        share.index = [PROBLEM_NAME[p] for p in share.index]
        share = share.reset_index().rename(columns={"index": "problem",
                                                    "fast_share": "share of merged N from fast GA",
                                                    "best_fast": "sub-generations where fast GA had the best"})
        md += ("\n\n### Table 8b — who contributes in EFS (mean over sub-generations and seeds)\n\n"
               + _md_table(share, {c: ".0%" for c in share.columns if c != "problem"}))
    return md, t


def efs_speed(res: Path, out: Path) -> tuple[str, pd.DataFrame]:
    d = pd.read_csv(res / "E10_efs_speed.csv")
    d[["prob", "model"]] = d["variant"].apply(lambda v: pd.Series(_split(v)))
    t = d.groupby(["prob", "model"], sort=False).agg(time=("wall_seconds", "mean"),
                                                     evals=("n_evaluations", "mean")).reset_index()
    probs = list(dict.fromkeys(t["prob"]))
    backends = [("efs_serial", "EFS, 1 process"), ("efs_process", "EFS, 2 processes"),
                ("efs_http", "EFS, 2 FastAPI workers")]
    colors = {"efs_serial": BLUE, "efs_process": ORANGE, "efs_http": AQUA}
    rows = []
    for prob in probs:
        g = t[t["prob"] == prob].set_index("model")
        base = g.loc["standard"]
        row = {"problem": PROBLEM_NAME.get(prob, prob), "T standard GA [s]": base["time"]}
        for key, label in backends:
            if key in g.index:
                r = g.loc[key]
                row[label] = (base["time"] / base["evals"]) / (r["time"] / r["evals"])
                row[f"T {label} [s]"] = r["time"]
        rows.append(row)
    table = pd.DataFrame(rows)
    speed_cols = [label for _, label in backends if label in table]
    time_cols = [f"T {label} [s]" for label in speed_cols]
    table = table[["problem", "T standard GA [s]", *speed_cols, *time_cols]]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(probs))
    width = 0.24
    for i, (key, label) in enumerate(backends):
        if label not in table:
            continue
        vals = table[label].to_numpy()
        bars = ax.bar(x + (i - 1) * width, vals, width - 0.03, color=colors[key], label=label, zorder=3)
        for rect, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}×", (rect.get_x() + rect.get_width() / 2, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.axhline(1, color=TEXT_2, linewidth=1, zorder=2)
    ax.axhline(2, color=TEXT_2, linestyle="--", linewidth=1.2, zorder=2)
    ax.annotate("ideal with 2 machines", (x[-1] + 0.45, 2), xytext=(0, 4), textcoords="offset points",
                ha="right", fontsize=9, color=TEXT_2)
    ax.set_xticks(x, [PROBLEM_NAME.get(p, p) for p in probs])
    ax.set_ylim(0, 2.6)
    ax.set_ylabel("speedup per evaluation\nover the standard GA")
    ax.set_title("E10 — EFS speed: the two GAs on 2 processes or 2 FastAPI workers", loc="left")
    ax.legend(loc="upper left", ncols=3, bbox_to_anchor=(0, 1.0))
    ax.grid(axis="x", visible=False)
    _save(fig, out, "fig7_efs_speed")

    fmt = {c: ".2f" for c in table.columns if c != "problem"}
    md = ("## Table 9 — E10 EFS speed (3 seeds; speedup per evaluation over the tuned standard GA; "
          "ideal with two machines = 2×)\n\n" + _md_table(table, fmt))
    return md, table


# MAIN
def machine_line(res: Path) -> str:
    for name in ("E2_master_worker_speedup.csv", "E3_island_speedup.csv", "E6_fitness_cost.csv", "E10_efs_speed.csv"):
        p = res / name
        if p.is_file():
            r = pd.read_csv(p).iloc[0]
            return f"Timing experiments ran on: {r['machine']}, {int(r['cpu_count'])} CPU cores, Python {r['python']}."
    return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=None, help="default: <results>/report")
    args = parser.parse_args(argv)
    res = args.results
    out = args.out or res / "report"
    out.mkdir(parents=True, exist_ok=True)

    sections = ["# Experiment results (generated by experiments/analyze_campaign.py)\n", machine_line(res)]
    tables: dict[str, pd.DataFrame] = {}

    if (res / "E1_tuning_tsp.csv").is_file():
        md, tables["table1_e1_tuning"] = table_e1(res)
        sections.append(md)
    if (res / "E2_master_worker_speedup.csv").is_file():
        df = speedup_frame(res / "E2_master_worker_speedup.csv", "mw")
        fig_speedup(df, out, "fig1_master_worker_speedup",
                    "E2 — Master–worker: speedup only with expensive fitness", "number of worker processes p")
        md, tables["table2_e2_master_worker"] = table_speedup(df, "Table 2 — E2 master–worker speedup (3 seeds)")
        sections.append(md)
    if (res / "E3_island_speedup.csv").is_file():
        df = speedup_frame(res / "E3_island_speedup.csv", "island")
        fig_speedup(df, out, "fig2_island_speedup",
                    "E3 — Island model: speedup on every problem", "number of islands p (one process each)")
        md, tables["table3_e3_island"] = table_speedup(df, "Table 3 — E3 island-model speedup (5 seeds)")
        sections.append(md)
        sections.append(table_e3_quality(res))
    if (res / "E4_quality.csv").is_file():
        md, tables["table4_e4_quality"] = quality(res, out)
        sections.append(md)
    if (res / "E5_island_params.csv").is_file():
        md, tables["table5_e5_factors"] = island_params(res, out)
        sections.append(md)
    if (res / "E6_fitness_cost.csv").is_file():
        md, tables["table6_e6_cost"] = fitness_cost(res, out)
        sections.append(md)

    if any(res.glob("E8_efs_tuning_*.csv")):
        md, tables["table7_e8_efs_tuning"] = table_e8(res)
        sections.append(md)
    if (res / "E9_efs_quality.csv").is_file():
        md, tables["table8_e9_efs_quality"] = efs_quality(res, out)
        sections.append(md)
    if (res / "E10_efs_speed.csv").is_file():
        md, tables["table9_e10_efs_speed"] = efs_speed(res, out)
        sections.append(md)

    (out / "tables.md").write_text("\n\n".join(s for s in sections if s) + "\n", encoding="utf-8")
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    print(f"wrote {len(list(out.glob('*.png')))} figures and {len(tables)} tables to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
