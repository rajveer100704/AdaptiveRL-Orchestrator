"""Figures and Markdown report generated directly from aggregated experiment artifacts.

Everything in ``benchmarks/results/reports/<experiment>/`` is derived from
``aggregated/<experiment>/*.csv`` and the raw records; no number is typed by hand.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluation.metrics import METRIC_DEFINITIONS  # noqa: E402

# Validated with the dataviz skill's validate_palette.js (light mode, all pairs): PASS.
# Contrast of slots 2-3 is below 3:1, so identity is also carried by marker shape,
# row labels / direct labels, and every figure has a table view (CSV + report tables).
GROUP_COLORS = {"routing": "#257de0", "ablation": "#f47230"}
GROUP_MARKERS = {"routing": "o", "ablation": "s"}
LINE_COLORS = ["#257de0", "#f47230", "#00b894"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT, "axes.titlesize": 10, "axes.titlecolor": TEXT, "figure.dpi": 110,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})


def _group(spec: dict[str, Any]) -> str:
    groups = spec.get("groups") or ["routing"]
    return "ablation" if "ablation" in groups else "routing"


def dot_ci_figure(agg: dict[str, Any], metrics: list[str], title: str, path: Path, note: str = "") -> Path | None:
    summary: pd.DataFrame = agg["summary"]
    exp = agg["experiment"]
    if summary.empty:
        return None
    strategies = list(exp.strategies)
    scenarios = exp.scenarios
    fig, axes = plt.subplots(len(metrics), len(scenarios), figsize=(3.3 * len(scenarios), 0.32 * len(strategies) * len(metrics) + 1.4),
                             squeeze=False, sharey=True)
    ypos = {s: i for i, s in enumerate(reversed(strategies))}
    for i, m in enumerate(metrics):
        unit = METRIC_DEFINITIONS.get(m, ("", "", ""))[0]
        for j, scen in enumerate(scenarios):
            ax = axes[i][j]
            sub = summary[(summary.metric == m) & (summary.scenario == scen)]
            for _, r in sub.iterrows():
                if pd.isna(r["mean"]):
                    continue
                g = _group(exp.strategies[r.strategy])
                y = ypos[r.strategy]
                ax.plot([r.ci_low, r.ci_high], [y, y], color=GROUP_COLORS[g], lw=2, solid_capstyle="round")
                ax.plot(r["mean"], y, GROUP_MARKERS[g], color=GROUP_COLORS[g], ms=6, mec="white", mew=1.2)
            ax.set_yticks(list(ypos.values()), list(ypos.keys()))
            ax.grid(axis="y", visible=False)
            if i == 0:
                ax.set_title(scen.replace("_", " "))
            if j == 0:
                ax.set_ylabel("")
            ax.set_xlabel(f"{m} ({unit})" if j == 0 or len(metrics) == 1 else f"{m}", fontsize=8)
            ax.tick_params(axis="y", length=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], color=GROUP_COLORS[g], marker=GROUP_MARKERS[g], lw=2, label=lab)
               for g, lab in (("routing", "routing-only (static capacity)"), ("ablation", "routing x capacity ablation"))]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    sub_note = f"mean and 95% bootstrap CI over {len(exp.seeds)} seeds (simulated). {note}".strip()
    fig.text(0.01, 0.955 if len(metrics) > 1 else 0.93, sub_note, fontsize=8, color=TEXT2, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94 if len(metrics) > 1 else 0.9))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _label_points(ax, items: list[tuple[str, float, float]]) -> None:
    """Direct labels with greedy vertical de-collision (labels placed right of their point)."""
    if not items:
        return
    ys = [y for _, _, y in items]
    xs = [x for _, x, _ in items]
    yr = (max(ys) - min(ys)) or 1.0
    xr = (max(xs) - min(xs)) or 1.0
    min_gap = 0.055 * yr
    placed: list[tuple[float, float]] = []
    for name, x, y in sorted(items, key=lambda it: it[2]):
        ly = y
        for px, py in sorted(placed, key=lambda q: q[1]):
            if abs(px - x) < 0.35 * xr and abs(py - ly) < min_gap:
                ly = py + min_gap
        placed.append((x, ly))
        ax.annotate(name, (x, y), xytext=(x + 0.02 * xr, ly), textcoords="data", fontsize=7, color=TEXT,
                    va="center", arrowprops={"arrowstyle": "-", "color": GRID, "lw": 0.6} if ly != y else None)
    ax.set_xlim(right=max(xs) + 0.45 * xr)
    ax.set_ylim(top=max(max(ys), max(p[1] for p in placed)) + 0.08 * yr)


def pareto_figure(agg: dict[str, Any], path: Path) -> Path | None:
    pareto: pd.DataFrame = agg["pareto"]
    exp = agg["experiment"]
    if pareto.empty:
        return None
    scenarios = exp.scenarios
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.0 * len(scenarios), 4.2), squeeze=False)
    for j, scen in enumerate(scenarios):
        ax = axes[0][j]
        sub = pareto[pareto.scenario == scen].sort_values("mean_cost_total")
        front = sub[sub.pareto_optimal]
        ax.plot(front.mean_cost_total, front.mean_latency_p95_s, color=TEXT2, lw=1, ls="--", zorder=1)
        for _, r in sub.iterrows():
            g = _group(exp.strategies[r.strategy])
            ax.plot(r.mean_cost_total, r.mean_latency_p95_s, GROUP_MARKERS[g], color=GROUP_COLORS[g], ms=8,
                    mec="white", mew=1.5, zorder=2)
        _label_points(ax, [(r.strategy + (" *" if r.pareto_optimal else ""), r.mean_cost_total, r.mean_latency_p95_s)
                           for _, r in sub.iterrows()])
        ax.set_title(scen.replace("_", " "))
        ax.set_xlabel("mean cost in window (CU)")
        if j == 0:
            ax.set_ylabel("mean p95 latency (s)")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle("Cost vs p95 latency (lower-left is better; * = Pareto-optimal, dashed = front)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.text(0.01, 0.91, "Means over seeds. p95 is over successful requests only: read together with success rate.",
             fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def timeseries_figure(agg: dict[str, Any], scen: str, strategies: list[str], path: Path) -> Path | None:
    recs = agg["records"]
    plan = agg["plan"]
    exp = agg["experiment"]
    panels = [("arrivals", "offered requests / 5 s"), ("queue_total", "queued requests"),
              ("active_workers", "ACTIVE workers"), ("succeeded", "successful completions / 5 s")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 8.5), sharex=True)
    plotted = False
    for c, sname in enumerate(strategies):
        series = []
        for seed in exp.seeds:
            rec = recs.get(plan["keys"].get((scen, seed, sname), ""))
            if rec and rec.get("status") == "ok":
                series.append(rec["timeseries_5s"])
        if not series:
            continue
        plotted = True
        t = np.array(series[0]["t"])
        for ax, (k, lab) in zip(axes, panels, strict=True):
            arr = np.array([s[k] for s in series])
            mean = arr.mean(axis=0)
            if k == "arrivals" and c > 0:
                continue  # identical trace for every strategy
            color = TEXT2 if k == "arrivals" else LINE_COLORS[c % len(LINE_COLORS)]
            ax.plot(t, mean, color=color, lw=2, label=sname if k != "arrivals" else "offered load (same for all)")
            if k == "active_workers":
                ax.annotate(sname, (t[-1], mean[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7,
                            color=TEXT, va="center")
            ax.set_ylabel(lab, fontsize=8)
    if not plotted:
        plt.close(fig)
        return None
    warm = float(agg["plan"]["scenario_cfgs"][scen]["warmup_s"])
    dur = float(agg["plan"]["scenario_cfgs"][scen]["duration_s"])
    for ax in axes:
        ax.axvspan(0, warm, color=GRID, alpha=0.5, lw=0)
        ax.axvline(dur, color=TEXT2, lw=0.8, ls=":")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ev in agg["plan"]["scenario_cfgs"][scen].get("failures", {}).get("events", []):
        for ax in axes:
            ax.axvline(ev["at_s"], color="#ec4647", lw=0.8, ls="--")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    axes[1].legend(frameon=False, fontsize=7, loc="upper left")
    axes[-1].set_xlabel("simulated time (s); shaded = warm-up (excluded), dotted = end of window, red dashed = injected failure")
    fig.suptitle(f"{scen}: mean over {len(exp.seeds)} seeds (5 s bins, simulated)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 0.95, 0.97))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


FIGURES = [
    ("latency", ["latency_p50_s", "latency_p95_s", "latency_p99_s"], "End-to-end latency of successful requests", ""),
    ("throughput", ["successful_rps", "offered_rps"], "Measured successful throughput vs offered load", ""),
    ("cost_total", ["cost_total"], "Total modeled infrastructure cost", "Modeled cost units, not cloud billing."),
    ("cost_per_success", ["cost_per_successful_request"], "Cost per successful request", "Modeled cost units."),
    ("cpu_utilization", ["cpu_utilization_modeled"], "Modeled compute (slot) utilization", "Simulated, not a hardware reading."),
    ("memory_utilization", ["memory_utilization_modeled"], "Modeled memory (model-cache) utilization", "Simulated."),
    ("worker_utilization", ["util_cpu_pool", "util_gpu_pool", "util_quantized_pool"], "Worker slot utilization per pool", "Simulated."),
    ("queue_backlog", ["queue_backlog_mean", "queue_backlog_p95"], "Queue backlog", ""),
    ("failures_recovery", ["request_failure_rate", "timeout_rate", "recovery_time_mean_s"], "Failures, timeouts and recovery", "Recovery time is NaN when no crash fell in the window."),
    ("provisioning", ["provisioning_delay_mean_s", "provisioning_failures"], "Provisioning delay and failures", "Only strategies that spawn workers have values."),
    ("cache", ["cache_hit_ratio", "cold_starts", "evictions"], "Model cache performance", ""),
    ("scaling", ["scaling_events", "scaling_oscillations", "active_workers_mean"], "Scaling activity and oscillations", ""),
    ("success_rate", ["success_rate"], "Request success rate (within the 5 s timeout)", ""),
]


def _fmt(v: float, metric: str) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    unit = METRIC_DEFINITIONS.get(metric, ("",))[0]
    if unit == "fraction":
        return f"{100 * v:.1f}%"
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.3f}"


def _table(summary: pd.DataFrame, scen: str, strategies: list[str], metrics: list[str]) -> str:
    head = "| strategy | " + " | ".join(metrics) + " |\n|" + "---|" * (len(metrics) + 1) + "\n"
    lines = []
    for s in strategies:
        cells = []
        for m in metrics:
            r = summary[(summary.scenario == scen) & (summary.strategy == s) & (summary.metric == m)]
            if r.empty:
                cells.append("n/a")
                continue
            r = r.iloc[0]
            cells.append(f"{_fmt(r['mean'], m)} [{_fmt(r.ci_low, m)}, {_fmt(r.ci_high, m)}]")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    return head + "\n".join(lines) + "\n"


def write_report(agg: dict[str, Any]) -> Path:
    exp = agg["experiment"]
    dirs = agg["dirs"]
    rep = dirs["reports"]
    figdir = rep / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    figs = []
    for fname, metrics, title, note in FIGURES:
        p = dot_ci_figure(agg, metrics, title, figdir / f"{fname}.png", note)
        if p:
            figs.append((title, p))
    p = pareto_figure(agg, figdir / "pareto_cost_p95.png")
    if p:
        figs.append(("Cost vs p95 latency (Pareto)", p))
    ts_strats = [s for s in ("ll_threshold", "ppo_threshold", "hierarchical_ppo") if s in exp.strategies]
    if not ts_strats:
        ts_strats = list(exp.strategies)[:3]
    for scen in exp.scenarios:
        p = timeseries_figure(agg, scen, ts_strats, figdir / f"timeseries_{scen}.png")
        if p:
            figs.append((f"Time series: {scen}", p))

    sj = agg["summary_json"]
    integ = sj["integrity"]
    summary = agg["summary"]
    comps = agg["comparisons"]
    strategies = list(exp.strategies)
    md = [f"# Experiment report: `{exp.name}`", ""]
    md.append("> Auto-generated by `python -m evaluation report` from the raw records in "
              f"`benchmarks/results/raw/{exp.name}/`. All values are **simulated** (cluster-sim-v1); "
              "costs are modeled cost units (CU), not cloud billing; utilization is modeled slot/cache occupancy.")
    md.append("")
    md.append("## Provenance")
    md.append("")
    md.append(f"* Description: {exp.raw.get('description', '')}")
    md.append(f"* Scenarios: {', '.join(exp.scenarios)}")
    md.append(f"* Evaluation seeds: {exp.seeds[0]}..{exp.seeds[-1]} ({len(exp.seeds)} seeds)")
    md.append(f"* Strategies: {len(strategies)}; episodes expected {integ['expected_episodes']}, ok {integ['ok_episodes']}, "
              f"missing {len(integ['missing_episodes'])}, errors {len(integ['error_episodes'])}, "
              f"stale records ignored {integ['stale_records_ignored']}")
    md.append(f"* Code fingerprint: `{sj['code_fingerprint'][:16]}`; metric version `{sj['metric_version']}`")
    for k, v in sj["checkpoints"].items():
        seed = (v.get("training") or {}).get("training_seed")
        md.append(f"* {k} checkpoint: `{v['path']}` sha256 `{v['sha256'][:16]}`; training seed: "
                  f"{seed if seed is not None else 'not recorded'}")
    md.append(f"* Raw episodes file sha256: `{(integ.get('raw_episodes_sha256') or 'n/a')[:16]}`")
    md.append("* Paired-trace check: every strategy replayed the identical trace for each (scenario, seed): "
              f"{integ['paired_trace_consistency']}")
    md.append("")
    md.append("## Strategies")
    md.append("")
    md.append("| strategy | router | scaler | group |\n|---|---|---|---|")
    for s, spec in exp.strategies.items():
        md.append(f"| {s} | {spec['router']} | {spec['scaler']} | {_group(spec)} |")
    md.append("")
    md.append("## Primary metrics (mean [95% bootstrap CI] over seeds)")
    md.append("")
    for scen in exp.scenarios:
        md.append(f"### {scen}")
        md.append("")
        md.append(_table(summary, scen, strategies, ["latency_p95_s", "latency_p99_s", "success_rate", "successful_rps"]))
        md.append(_table(summary, scen, strategies, ["cost_total", "cost_per_successful_request", "queue_backlog_mean",
                                                     "scaling_oscillations"]))
    md.append("## Paired comparisons")
    md.append("")
    md.append("Differences are A - B per seed (same trace). CI: paired bootstrap of the mean difference; p: exact "
              "sign-flip permutation test, Holm-adjusted per metric across all comparisons and scenarios; d_z: "
              "Cohen's paired effect size. 'no clear difference' when the CI covers 0 or p_holm >= 0.05.")
    md.append("")
    if not comps.empty:
        for m in ("latency_p95_s", "success_rate", "cost_total", "successful_rps"):
            md.append(f"### {m} ({METRIC_DEFINITIONS[m][0]}, {METRIC_DEFINITIONS[m][1]} is better)")
            md.append("")
            md.append("| scenario | A | B | mean A | mean B | diff [95% CI] | p_holm | d_z | seeds A>B / A<B | verdict |")
            md.append("|---|---|---|---|---|---|---|---|---|---|")
            sub = comps[comps.metric == m]
            for _, r in sub.iterrows():
                dz = "n/a" if pd.isna(r.cohens_dz) else (f"{r.cohens_dz:.2f}" if math.isfinite(r.cohens_dz) else "inf")
                md.append(f"| {r.scenario} | {r.a} | {r.b} | {_fmt(r.mean_a, m)} | {_fmt(r.mean_b, m)} | "
                          f"{r.mean_diff:+.4g} [{r.diff_ci_low:+.4g}, {r.diff_ci_high:+.4g}] | "
                          f"{r.p_holm:.3g} | {dz} | {r.wins_a}/{r.wins_b} | {r.verdict} |")
            md.append("")
    ab = [s for s in ("ll_threshold", "ppo_threshold", "ll_ppo_capacity", "hierarchical_ppo") if s in exp.strategies]
    if len(ab) == 4:
        md.append("## Ablation: routing x capacity controller")
        md.append("")
        md.append("Rows: routing controller; columns: capacity controller. Cells: mean p95 latency (s) / success rate / cost (CU).")
        md.append("")
        for scen in exp.scenarios:
            def cell(s: str, scen: str = scen) -> str:
                vals = []
                for m in ("latency_p95_s", "success_rate", "cost_total"):
                    r = summary[(summary.scenario == scen) & (summary.strategy == s) & (summary.metric == m)]
                    vals.append(_fmt(r.iloc[0]["mean"], m) if not r.empty else "n/a")
                return " / ".join(vals)
            md.append(f"**{scen}**")
            md.append("")
            md.append("| routing \\ capacity | threshold | PPO |\n|---|---|---|")
            md.append(f"| least-loaded | {cell('ll_threshold')} | {cell('ll_ppo_capacity')} |")
            md.append(f"| PPO | {cell('ppo_threshold')} | {cell('hierarchical_ppo')} |")
            md.append("")
    md.append("## Pareto analysis (mean cost vs mean p95 latency)")
    md.append("")
    md.append("| scenario | strategy | mean cost | mean p95 (s) | mean success rate | Pareto-optimal |\n|---|---|---|---|---|---|")
    for _, r in agg["pareto"].iterrows():
        md.append(f"| {r.scenario} | {r.strategy} | {r.mean_cost_total:.1f} | {r.mean_latency_p95_s:.3f} | "
                  f"{100 * r.mean_success_rate:.1f}% | {'yes' if r.pareto_optimal else ''} |")
    md.append("")
    md.append("Caveat: p95 latency is computed over successful requests only; a strategy that times out many "
              "requests can show a low p95. Always read p95 together with the success rate.")
    md.append("")
    md.append("## Figures")
    md.append("")
    for title, p in figs:
        md.append(f"### {title}")
        md.append("")
        md.append(f"![{title}](figures/{p.name})")
        md.append("")
    md.append("## Data files")
    md.append("")
    md.append(f"* Raw per-episode records: `benchmarks/results/raw/{exp.name}/episodes.jsonl` (+ `manifest.json`, `config/`)")
    md.append(f"* Aggregates: `benchmarks/results/aggregated/{exp.name}/` (`episodes.csv`, `summary.csv`, "
              "`comparisons.csv`, `pareto.csv`, `summary.json`)")
    md.append("* Metric definitions: `evaluation/metrics.py` (`METRIC_DEFINITIONS`) and `docs/experiment_methodology.md`")
    out = rep / "report.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[{exp.name}] report -> {out} ({len(figs)} figures)")
    return out
