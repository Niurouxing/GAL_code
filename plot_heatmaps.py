from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


# ===========================
# Runtime parameters (edit here directly)
# ===========================
RESULTS_ROOT = Path("results")

# Specify the run directory to analyze; None selects the latest grid_* under results/
RUN_DIR_NAME: Optional[str] = None

# Whether to annotate values in each heatmap cell (9x9 is readable by default)
ANNOTATE_VALUES = False

# Image DPI
DPI = 200

# Markdown output: display for missing values
MD_NA = "—"


# === Derived metric constants from war.md Appendix B ===
WORLD_TOTAL_LANDS = 500.0  # N
MILITARY_GENIUS_K = 1.0    # K baseline


@dataclass(frozen=True)
class MetricSpec:
    key: str
    title: str
    unit: str = ""
    fmt: str = ".3g"  # annotation formatting


METRICS: List[MetricSpec] = [
    MetricSpec("avg_gini_last500", "Average Gini (Last 500 Years)", fmt=".3f"),
    MetricSpec("active_fams_end", "Active Families (End)", fmt=".0f"),
    MetricSpec("extinct_family_count", "Extinct Family Count", fmt=".0f"),
    MetricSpec("mean_extinct_family_lifespan", "Mean Extinct Family Lifespan", unit="years", fmt=".2f"),
    MetricSpec("final_saio_price", "Final Saio Price (EMA)", fmt=".2f"),
    MetricSpec("final_reserve_ratio", "Final Wealth/Income Reserve Ratio", unit="years", fmt=".2f"),
    MetricSpec("final_noble_beauty", "Final Noble Beauty Mean", fmt=".2f"),
    MetricSpec("final_commoner_beauty", "Final Commoner Beauty Mean", fmt=".2f"),
    MetricSpec("runtime_s", "Runtime", unit="seconds", fmt=".2f"),

    # === Top family dynamics (requires newer sim.py outputs) ===
    MetricSpec("top1_max_lands", "Top1 Family: Max Lands", fmt=".0f"),
    MetricSpec("top1_lifespan", "Top1 Family: Lifespan", unit="years", fmt=".0f"),
    MetricSpec("top5_max_lands_mean", "Top5 Families: Mean(Max Lands)", fmt=".1f"),
    MetricSpec("top5_lifespan_mean", "Top5 Families: Mean(Lifespan)", unit="years", fmt=".1f"),

    # === war.md Appendix B derived metric ===
    MetricSpec(
        "anti_warlord_min_investment_ratio",
        "Min Military Investment Ratio to Block Warlord Unification",
        unit="%",
        fmt=".2f",
    ),
]


def _find_latest_grid_dir(results_root: Path) -> Path:
    candidates = [p for p in results_root.iterdir() if p.is_dir() and p.name.startswith("grid_")]
    if not candidates:
        raise FileNotFoundError(f"No grid_* directory found under: {results_root}")
    # Directory names are timestamped as grid_YYYYMMDD_HHMMSS so lexicographic max works.
    return sorted(candidates, key=lambda p: p.name)[-1]


def _load_summary_rows(run_dir: Path) -> List[Dict[str, str]]:
    summary_path = run_dir / "summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary.csv: {summary_path}")
    with summary_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def _try_load_top_families_from_csv(path: Path) -> Optional[List[Dict[str, str]]]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return rows if rows else None


def _augment_rows_with_top_family_metrics(rows: List[Dict[str, str]], run_dir: Path) -> None:
    """Mutates rows in-place by adding derived metrics based on per-scenario top-family analysis.

    Strong consistency mode: requires per-scenario CSV (top_families_analysis.csv) to exist.
    """

    cache: Dict[str, Dict[str, float]] = {}
    cases_dir = run_dir / "cases"

    for row in rows:
        scenario = row.get("scenario_dir")
        if not scenario:
            continue

        if scenario in cache:
            row.update({k: str(v) for k, v in cache[scenario].items()})
            continue

        scenario_dir = cases_dir / scenario
        metrics: Dict[str, float] = {}

        top_csv = scenario_dir / "top_families_analysis.csv"
        top_rows = _try_load_top_families_from_csv(top_csv)
        if top_rows is None:
            raise FileNotFoundError(
                f"Missing required top-family analysis file: {top_csv}. "
                "Re-run simulations with the updated sim.py to generate it."
            )

        max_lands = [float(r["max_lands"]) for r in top_rows]
        lifespans = [float(r["lifespan"]) for r in top_rows]
        max_lands_arr = np.asarray(max_lands, dtype=float)
        lifespans_arr = np.asarray(lifespans, dtype=float)

        if max_lands_arr.size == 0 or lifespans_arr.size == 0:
            raise ValueError(f"Empty top_families_analysis.csv: {top_csv}")

        # Top1 = first row (ranked by max lands in sim.py)
        metrics["top1_max_lands"] = float(max_lands_arr[0])
        metrics["top1_lifespan"] = float(lifespans_arr[0])
        metrics["top5_max_lands_mean"] = float(np.mean(max_lands_arr))
        metrics["top5_lifespan_mean"] = float(np.mean(lifespans_arr))

        cache[scenario] = metrics
        row.update({k: str(v) for k, v in metrics.items()})


def _compute_mu_min_bisection(
    x0: float,
    N: float,
    rho: float,
    K: float = 1.0,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> float:
    """Bisection solver for the minimum alliance mobilization rate (symmetric model).

    Solves g(mu) = Pi(max(x0, xc(mu))) = 0 where Pi is the warlord's
    cumulative stock+flow balance at the valley floor.

    See war.md Section 6 for the full derivation.
    """

    def g(mu: float) -> float:
        if mu <= 0.0:
            return rho * x0  # trivially positive
        xc = mu * N / (K + mu)
        if x0 >= xc:
            # No valley: only stock condition
            return rho * (x0 - mu * (N - x0))
        else:
            # Valley exists: stock + flow
            stock = rho * (x0 * (1.0 + mu) - mu * N)
            valley_width = xc - x0
            flow_deficit = (K + mu) / (2.0 * K) * valley_width ** 2
            return stock - flow_deficit

    # Boundary: g(0) > 0
    if g(0.0) <= 0.0:
        return 0.0

    # Find upper bound where g < 0
    mu_hi = 1.0
    while g(mu_hi) > 0.0:
        mu_hi *= 2.0
        if mu_hi > 1e6:
            return float("inf")

    # Bisection
    mu_lo = 0.0
    for _ in range(max_iter):
        mu_mid = 0.5 * (mu_lo + mu_hi)
        if g(mu_mid) > 0.0:
            mu_lo = mu_mid
        else:
            mu_hi = mu_mid
        if mu_hi - mu_lo < tol:
            break

    return 0.5 * (mu_lo + mu_hi)


def _augment_rows_with_anti_warlord_metric(rows: List[Dict[str, str]]) -> None:
    """Mutates rows in-place with mu_min from the symmetric stock+flow war model (war.md).

    mu_min is the minimum alliance mobilization rate such that the warlord's
    cumulative balance Pi(max(x0, xc)) <= 0, computed via bisection.

    Inputs per row:
      - rho = final_reserve_ratio (wealth-to-income ratio)
      - x0  = top1_max_lands (warlord's peak territory)
      - N   = WORLD_TOTAL_LANDS
      - K   = MILITARY_GENIUS_K
    """

    for row in rows:
        rho_raw = row.get("final_reserve_ratio", "")
        x0_raw = row.get("top1_max_lands", "")

        try:
            rho = float(rho_raw)
            x0 = float(x0_raw)
        except (TypeError, ValueError):
            row["anti_warlord_min_investment_ratio"] = ""
            continue

        # Invalid / degenerate parameter region
        if rho <= 0.0 or x0 < 0.0 or x0 >= WORLD_TOTAL_LANDS:
            row["anti_warlord_min_investment_ratio"] = ""
            continue

        mu_min = _compute_mu_min_bisection(
            x0=x0,
            N=WORLD_TOTAL_LANDS,
            rho=rho,
            K=MILITARY_GENIUS_K,
        )
        row["anti_warlord_min_investment_ratio"] = str(float(mu_min * 100.0))


def _unique_sorted(values: Iterable[float]) -> List[float]:
    uniq = sorted({float(v) for v in values})
    return uniq


def _build_grid(
    rows: Sequence[Dict[str, str]],
    metric_key: str,
) -> Tuple[List[float], List[int], np.ndarray, np.ndarray, int]:
    # Group values by (approval, quota)
    grouped: Dict[Tuple[float, int], List[float]] = {}
    approvals_raw: List[float] = []
    quotas_raw: List[int] = []

    for row in rows:
        approval = float(row["approval"])
        quota = int(row["quota"])
        approvals_raw.append(approval)
        quotas_raw.append(quota)

        val_str = row.get(metric_key, "")
        if val_str is None or val_str == "" or val_str.lower() == "none":
            # Missing values become NaN
            val = float("nan")
        else:
            val = float(val_str)

        grouped.setdefault((approval, quota), []).append(val)

    approvals = _unique_sorted(approvals_raw)
    quotas = sorted({int(v) for v in quotas_raw})

    mean_grid = np.full((len(approvals), len(quotas)), np.nan, dtype=float)
    std_grid = np.full((len(approvals), len(quotas)), np.nan, dtype=float)

    replicate_max = 0
    for (approval, quota), values in grouped.items():
        i = approvals.index(float(approval))
        j = quotas.index(int(quota))
        arr = np.asarray(values, dtype=float)
        arr = arr[~np.isnan(arr)]
        replicate_max = max(replicate_max, int(len(values)))
        if arr.size == 0:
            continue
        mean_grid[i, j] = float(np.mean(arr))
        if arr.size >= 2:
            std_grid[i, j] = float(np.std(arr, ddof=1))
        else:
            std_grid[i, j] = 0.0

    return approvals, quotas, mean_grid, std_grid, replicate_max


def _format_axis_labels(vals: Sequence[float]) -> List[str]:
    # Keep 0.1 .. 0.9 stable string
    return [f"{v:.1f}" for v in vals]


def _plot_heatmap(
    *,
    approvals: Sequence[float],
    quotas: Sequence[int],
    grid: np.ndarray,
    title: str,
    out_path: Path,
    unit: str = "",
    annotate: bool = False,
    fmt: str = ".3g",
    cmap_name: str = "viridis",
) -> None:
    matplotlib.use("Agg", force=True)

    masked = np.ma.masked_invalid(grid)
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(color=(0.85, 0.85, 0.85, 1.0))

    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(masked, origin="lower", aspect="auto", cmap=cmap)

    ax.set_title(title)
    ax.set_xlabel("Quota (GLOBAL_SAIOS_PER_YEAR)")
    ax.set_ylabel("Approval Probability")

    ax.set_xticks(range(len(quotas)))
    ax.set_xticklabels([str(q) for q in quotas])

    ax.set_yticks(range(len(approvals)))
    ax.set_yticklabels(_format_axis_labels(approvals))

    cbar = fig.colorbar(im, ax=ax)
    if unit:
        cbar.set_label(unit)

    if annotate:
        for i in range(len(approvals)):
            for j in range(len(quotas)):
                v = grid[i, j]
                if np.isnan(v):
                    continue
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=8, color="black")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def _grid_to_markdown_table(
    *,
    approvals: Sequence[float],
    quotas: Sequence[int],
    grid: np.ndarray,
    value_fmt: str,
    na: str = MD_NA,
) -> str:
    """Convert a 2D grid into a GitHub-flavored Markdown table.

    Rows: approval probabilities (ascending).
    Cols: quotas (ascending).
    """
    headers = ["approval\\quota"] + [str(q) for q in quotas]
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for i, approval in enumerate(approvals):
        row = [f"{approval:.1f}"]
        for j in range(len(quotas)):
            v = grid[i, j]
            if np.isnan(v):
                row.append(na)
            else:
                row.append(format(float(v), value_fmt))
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines) + "\n"


def _write_grid_triplet_csv(out_path: Path, grid: np.ndarray) -> None:
    """Write a grid as row/col/value triples.

    Output format:
        row,col,z
        0,0,0.06
        0,1,0.2
        ...
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "col", "z"])
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                value = grid[i, j]
                writer.writerow([i, j, "" if np.isnan(value) else float(value)])


def _write_metric_markdown(
    *,
    out_dir: Path,
    metric: MetricSpec,
    approvals: Sequence[float],
    quotas: Sequence[int],
    mean_grid: np.ndarray,
    std_grid: Optional[np.ndarray],
    extra_title: str,
) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)

    def render(header_level: int) -> str:
        h1 = "#" * header_level
        h2 = "#" * (header_level + 1)

        parts: List[str] = []
        parts.append(f"{h1} {metric.title}{extra_title}\n")

        unit_line = f" ({metric.unit})" if metric.unit else ""

        parts.append(f"{h2} Mean{unit_line}\n")
        parts.append(
            _grid_to_markdown_table(
                approvals=approvals,
                quotas=quotas,
                grid=mean_grid,
                value_fmt=metric.fmt,
            )
        )

        if std_grid is not None:
            parts.append(f"\n{h2} Std{unit_line}\n")
            parts.append(
                _grid_to_markdown_table(
                    approvals=approvals,
                    quotas=quotas,
                    grid=std_grid,
                    value_fmt=metric.fmt,
                )
            )

        return "\n".join(parts)

    # 1) Per-metric markdown (standalone)
    content_single = render(header_level=1)
    (out_dir / f"{metric.key}.md").write_text(content_single + "\n", encoding="utf-8")

    # 2) Return a slightly lower header level for aggregation
    return render(header_level=2)


def main() -> None:
    if not RESULTS_ROOT.exists():
        raise FileNotFoundError(f"RESULTS_ROOT not found: {RESULTS_ROOT}")

    run_dir = RESULTS_ROOT / RUN_DIR_NAME if RUN_DIR_NAME else _find_latest_grid_dir(RESULTS_ROOT)
    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    # Optional: load metadata for record; not required for plotting.
    meta_path = run_dir / "run_metadata.json"
    meta = None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    rows = _load_summary_rows(run_dir)
    if not rows:
        raise ValueError(f"summary.csv is empty: {run_dir / 'summary.csv'}")

    # Extend rows with scenario-level top-family derived metrics (newer sim outputs).
    _augment_rows_with_top_family_metrics(rows, run_dir)
    _augment_rows_with_anti_warlord_metric(rows)

    out_dir = run_dir / "heatmaps"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Summary markdown index
    md_index_parts: List[str] = []
    md_index_parts.append(f"# Heatmaps (Tables)\n")
    md_index_parts.append(f"Run: `{run_dir.name}`\n")

    # Determine replicate count from data
    rep_vals = [int(r.get("replicate", "0")) for r in rows if r.get("replicate") is not None]
    has_replicates = len(set(rep_vals)) > 1

    for spec in METRICS:
        approvals, quotas, mean_grid, std_grid, rep_max = _build_grid(rows, spec.key)

        # Strong consistency: missing metric values are an error.
        if np.all(np.isnan(mean_grid)):
            raise ValueError(
                f"Metric '{spec.key}' is missing for all scenarios. "
                "Check that summary.csv contains it (for built-in metrics), or that per-scenario "
                "top_families_analysis.csv exists (for top-family metrics)."
            )

        extra = ""
        if meta is not None:
            extra = f" (steps={meta.get('steps')})"

        mean_title = f"{spec.title} (mean){extra}"
        mean_path = out_dir / f"{spec.key}__mean.png"
        _plot_heatmap(
            approvals=approvals,
            quotas=quotas,
            grid=mean_grid,
            title=mean_title,
            out_path=mean_path,
            unit=spec.unit,
            annotate=ANNOTATE_VALUES,
            fmt=spec.fmt,
        )
        _write_grid_triplet_csv(out_dir / f"{spec.key}__mean.csv", mean_grid)

        # If any scenario was repeated, also plot std heatmap.
        std_grid_to_write: Optional[np.ndarray] = None
        if has_replicates or rep_max >= 2:
            std_title = f"{spec.title} (std){extra}"
            std_path = out_dir / f"{spec.key}__std.png"
            _plot_heatmap(
                approvals=approvals,
                quotas=quotas,
                grid=std_grid,
                title=std_title,
                out_path=std_path,
                unit=spec.unit,
                annotate=ANNOTATE_VALUES,
                fmt=spec.fmt,
                cmap_name="magma",
            )
            _write_grid_triplet_csv(out_dir / f"{spec.key}__std.csv", std_grid)
            std_grid_to_write = std_grid

        # Markdown tables (also append full content into heatmaps.md)
        aggregated = _write_metric_markdown(
            out_dir=out_dir,
            metric=spec,
            approvals=approvals,
            quotas=quotas,
            mean_grid=mean_grid,
            std_grid=std_grid_to_write,
            extra_title=extra,
        )

        md_index_parts.append("\n---\n")
        md_index_parts.append(aggregated)

    (out_dir / "heatmaps.md").write_text("\n".join(md_index_parts) + "\n", encoding="utf-8")

    print(f"Heatmaps saved to: {out_dir}")


if __name__ == "__main__":
    main()
