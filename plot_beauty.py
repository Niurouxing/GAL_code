#!/usr/bin/env python3
"""
    python plot_beauty.py                           # automatically select latest grid_* and plot beauty evolution for all quotas under default approval
    python plot_beauty.py --approval 0.5            # specify an approval
    python plot_beauty.py --approval 0.5 --quota 50 # specify (approval, quota)
    python plot_beauty.py --run-dir grid_20260325_151225  # specify run directory
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ===========================
# Configuration
# ===========================
RESULTS_ROOT = Path("results")
DPI = 200


def _find_latest_grid_dir(results_root: Path) -> Path:
    candidates = [p for p in results_root.iterdir() if p.is_dir() and p.name.startswith("grid_")]
    if not candidates:
        raise FileNotFoundError(f"No grid_* directory found under: {results_root}")
    return sorted(candidates, key=lambda p: p.name)[-1]


def _safe_float_tag(x: float) -> str:
    s = f"{x:.1f}"
    return s.replace(".", "p")


def _load_run_metadata(run_dir: Path) -> Dict:
    meta_path = run_dir / "run_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing run_metadata.json: {meta_path}")
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_beauty_series(scenario_dir: Path) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Load (noble_beauty, commoner_beauty) arrays from a scenario dir. Returns None if missing."""
    npz_path = scenario_dir / "raw_timeseries.npz"
    if not npz_path.exists():
        return None
    data = np.load(npz_path)
    noble = data["history_noble_beauty"]
    commoner = data["history_commoner_beauty"]
    return noble, commoner


def collect_beauty_data(
    run_dir: Path,
    approvals: Sequence[float],
    quotas: Sequence[int],
    replicates: int,
) -> Dict[Tuple[float, int], Dict]:
    """
    Returns a dict keyed by (approval, quota) with value:
      {
        "noble_mean": np.ndarray,      # shape (steps,) — replicate mean
        "commoner_mean": np.ndarray,
        "noble_std": np.ndarray,        # replicate standard deviation
        "commoner_std": np.ndarray,
        "n_reps": int,                  # number of replicates actually loaded
      }
    """
    cases_dir = run_dir / "cases"
    results: Dict[Tuple[float, int], Dict] = {}

    for approval in approvals:
        for quota in quotas:
            noble_stack: List[np.ndarray] = []
            commoner_stack: List[np.ndarray] = []

            for r in range(replicates):
                scenario_name = f"approval_{_safe_float_tag(approval)}__quota_{quota:03d}__rep_{r:02d}"
                scenario_dir = cases_dir / scenario_name
                pair = _load_beauty_series(scenario_dir)
                if pair is not None:
                    noble_stack.append(pair[0])
                    commoner_stack.append(pair[1])

            if not noble_stack:
                continue

            noble_arr = np.stack(noble_stack, axis=0)   # (n_reps, steps)
            commoner_arr = np.stack(commoner_stack, axis=0)

            results[(approval, quota)] = {
                "noble_mean": np.mean(noble_arr, axis=0),
                "commoner_mean": np.mean(commoner_arr, axis=0),
                "noble_std": np.std(noble_arr, axis=0),
                "commoner_std": np.std(commoner_arr, axis=0),
                "n_reps": len(noble_stack),
            }

    return results


def write_csv(
    out_path: Path,
    data: Dict[Tuple[float, int], Dict],
    steps: int,
) -> None:
    """Write a tidy-format CSV with columns:
    year, approval, quota, noble_beauty_mean, noble_beauty_std, commoner_beauty_mean, commoner_beauty_std, n_reps
    """
    keys = sorted(data.keys())
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "year", "approval", "quota",
            "noble_beauty_mean", "noble_beauty_std",
            "commoner_beauty_mean", "commoner_beauty_std",
            "n_reps",
        ])
        for (approval, quota) in keys:
            d = data[(approval, quota)]
            n_reps = d["n_reps"]
            for t in range(steps):
                writer.writerow([
                    t,
                    f"{approval:.2f}",
                    quota,
                    f"{d['noble_mean'][t]:.6f}",
                    f"{d['noble_std'][t]:.6f}",
                    f"{d['commoner_mean'][t]:.6f}",
                    f"{d['commoner_std'][t]:.6f}",
                    n_reps,
                ])
    print(f"CSV saved: {out_path}  ({out_path.stat().st_size / 1024:.0f} KB)")


def plot_beauty_evolution(
    out_path: Path,
    data: Dict[Tuple[float, int], Dict],
    steps: int,
    *,
    fixed_approval: Optional[float] = None,
    fixed_quota: Optional[int] = None,
) -> None:
    keys = sorted(data.keys())
    years = np.arange(steps)

    if fixed_approval is not None and fixed_quota is not None:
        # Single scenario — detailed plot
        key = (fixed_approval, fixed_quota)
        if key not in data:
            print(f"Warning: no data for approval={fixed_approval}, quota={fixed_quota}")
            return
        d = data[key]
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(years, d["noble_mean"], color="crimson", linewidth=1.2, label="Noble Mean")
        ax.fill_between(years,
                        d["noble_mean"] - d["noble_std"],
                        d["noble_mean"] + d["noble_std"],
                        color="crimson", alpha=0.15, label="Noble ±1σ")
        ax.plot(years, d["commoner_mean"], color="steelblue", linewidth=1.2, label="Commoner Mean")
        ax.fill_between(years,
                        d["commoner_mean"] - d["commoner_std"],
                        d["commoner_mean"] + d["commoner_std"],
                        color="steelblue", alpha=0.15, label="Commoner ±1σ")
        ax.set_title(f"Beauty Evolution — approval={fixed_approval:.2f}, quota={fixed_quota}  (n={d['n_reps']} reps)")
        ax.set_xlabel("Year")
        ax.set_ylabel("Beauty Score")
        ax.legend(loc="best")
        ax.grid(True, linestyle="--", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)
        print(f"Plot saved: {out_path}")
        return

    if fixed_approval is not None:
        # Fixed approval; compare across different quotas
        subset = {k: v for k, v in data.items() if k[0] == fixed_approval}
        if not subset:
            print(f"Warning: no data for approval={fixed_approval}")
            return

        quota_list = sorted(set(k[1] for k in subset))
        n_plots = len(quota_list)
        ncols = min(4, n_plots)
        nrows = (n_plots + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)

        for idx, q in enumerate(quota_list):
            ax = axes[idx // ncols][idx % ncols]
            d = subset[(fixed_approval, q)]
            ax.plot(years, d["noble_mean"], color="crimson", linewidth=0.8, label="Noble")
            ax.fill_between(years, d["noble_mean"] - d["noble_std"], d["noble_mean"] + d["noble_std"],
                            color="crimson", alpha=0.1)
            ax.plot(years, d["commoner_mean"], color="steelblue", linewidth=0.8, label="Commoner")
            ax.fill_between(years, d["commoner_mean"] - d["commoner_std"], d["commoner_mean"] + d["commoner_std"],
                            color="steelblue", alpha=0.1)
            ax.set_title(f"quota={q}", fontsize=9)
            ax.set_xlabel("Year", fontsize=8)
            ax.set_ylabel("Beauty", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, linestyle="--", alpha=0.3)
            if idx == 0:
                ax.legend(fontsize=7)

        # Hide unused subplots
        for idx in range(n_plots, nrows * ncols):
            axes[idx // ncols][idx % ncols].set_visible(False)

        fig.suptitle(f"Beauty Evolution across Quotas — approval={fixed_approval:.2f}", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)
        print(f"Plot saved: {out_path}")
        return

    if fixed_quota is not None:
        # Fixed quota; compare across different approvals
        subset = {k: v for k, v in data.items() if k[1] == fixed_quota}
        if not subset:
            print(f"Warning: no data for quota={fixed_quota}")
            return

        approval_list = sorted(set(k[0] for k in subset))
        n_plots = len(approval_list)
        ncols = min(4, n_plots)
        nrows = (n_plots + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)

        for idx, a in enumerate(approval_list):
            ax = axes[idx // ncols][idx % ncols]
            d = subset[(a, fixed_quota)]
            ax.plot(years, d["noble_mean"], color="crimson", linewidth=0.8, label="Noble")
            ax.fill_between(years, d["noble_mean"] - d["noble_std"], d["noble_mean"] + d["noble_std"],
                            color="crimson", alpha=0.1)
            ax.plot(years, d["commoner_mean"], color="steelblue", linewidth=0.8, label="Commoner")
            ax.fill_between(years, d["commoner_mean"] - d["commoner_std"], d["commoner_mean"] + d["commoner_std"],
                            color="steelblue", alpha=0.1)
            ax.set_title(f"approval={a:.2f}", fontsize=9)
            ax.set_xlabel("Year", fontsize=8)
            ax.set_ylabel("Beauty", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, linestyle="--", alpha=0.3)
            if idx == 0:
                ax.legend(fontsize=7)

        for idx in range(n_plots, nrows * ncols):
            axes[idx // ncols][idx % ncols].set_visible(False)

        fig.suptitle(f"Beauty Evolution across Approvals — quota={fixed_quota}", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)
        print(f"Plot saved: {out_path}")
        return

    # No fixed parameters — overview plot: each line represents an (approval, quota)
    # To avoid clutter, plot only the mean noble beauty
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    cmap = plt.cm.viridis
    norm = plt.Normalize(vmin=min(k[0] for k in keys), vmax=max(k[0] for k in keys))

    for key in keys:
        d = data[key]
        color = cmap(norm(key[0]))
        ax1.plot(years, d["noble_mean"], color=color, linewidth=0.3, alpha=0.6)
        ax2.plot(years, d["commoner_mean"], color=color, linewidth=0.3, alpha=0.6)

    ax1.set_title("Noble Beauty Mean (all scenarios)")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Beauty Score")
    ax1.grid(True, linestyle="--", alpha=0.3)

    ax2.set_title("Commoner Beauty Mean (all scenarios)")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Beauty Score")
    ax2.grid(True, linestyle="--", alpha=0.3)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=[ax1, ax2], label="Approval Rate", shrink=0.8)

    fig.suptitle("Beauty Evolution Overview (color = approval rate)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Plot saved: {out_path}")


def main() -> None:
    # ===========================
    # Runtime parameters (edit here, then run)
    # ===========================

    # Specify the run directory; None selects the latest grid_* under results/
    RUN_DIR_NAME: Optional[str] = None

    # Fix approval value to analyze; None analyzes all approvals
    APPROVAL: Optional[float] = 0.5

    # Fix quota value to analyze; None analyzes all quotas
    QUOTA: Optional[int] = 50

    # Output directory; None defaults to <run_dir>/beauty_analysis/
    OUTPUT_DIR: Optional[str] = None

    # ===========================
    # No need to modify below
    # ===========================

    # Resolve run directory
    if RUN_DIR_NAME:
        run_dir = RESULTS_ROOT / RUN_DIR_NAME
    else:
        run_dir = _find_latest_grid_dir(RESULTS_ROOT)
    print(f"Using run directory: {run_dir}")

    meta = _load_run_metadata(run_dir)
    all_approvals: List[float] = meta["approvals"]
    all_quotas: List[int] = meta["quotas"]
    replicates: int = meta["replicates"]
    steps: int = meta["steps"]

    # Determine which (approval, quota) pairs to extract
    target_approvals = [APPROVAL] if APPROVAL is not None else all_approvals
    target_quotas = [QUOTA] if QUOTA is not None else all_quotas

    # Validate
    for a in target_approvals:
        if a not in all_approvals:
            print(f"Warning: approval={a} not in run metadata {all_approvals}")
    for q in target_quotas:
        if q not in all_quotas:
            print(f"Warning: quota={q} not in run metadata {all_quotas}")

    print(f"Extracting beauty data for {len(target_approvals)} approval(s) × {len(target_quotas)} quota(s) × {replicates} reps ...")
    data = collect_beauty_data(run_dir, target_approvals, target_quotas, replicates)
    print(f"Loaded {len(data)} (approval, quota) combinations.")

    if not data:
        print("No data found. Exiting.")
        return

    # Output directory
    if OUTPUT_DIR:
        out_dir = Path(OUTPUT_DIR)
    else:
        out_dir = run_dir / "beauty_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build a descriptive suffix
    suffix_parts = []
    if APPROVAL is not None:
        suffix_parts.append(f"a{_safe_float_tag(APPROVAL)}")
    if QUOTA is not None:
        suffix_parts.append(f"q{QUOTA:03d}")
    suffix = ("_" + "_".join(suffix_parts)) if suffix_parts else ""

    # Write CSV
    csv_path = out_dir / f"beauty_timeseries{suffix}.csv"
    write_csv(csv_path, data, steps)

    # Plot
    png_path = out_dir / f"beauty_evolution{suffix}.png"
    plot_beauty_evolution(
        png_path, data, steps,
        fixed_approval=APPROVAL,
        fixed_quota=QUOTA,
    )

    print("Done.")


if __name__ == "__main__":
    main()
