"""
Seed-wise analysis of RF-DROPO real-world TrunkPush rollouts.

Makes explicit whether the bimodal pooled error distribution arises from
occasional within-policy failures or from systematic differences across
independently inferred and trained policy instances.
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Circle

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

fontsize_title = 40
fontsize_label = 55
fontsize_ticks = 45
fontsize_legend = 30

THRESH_15_25 = 15.25
THRESH_21_57 = 21.57
N_ROLLOUTS_PER_POLICY = 5
N_POLICIES = 5

# Expected medians used as a sanity check on the Value1..Value25 grouping.
EXPECTED_MEDIANS = {
    1: 56.93,
    2: 14.19,
    3: 14.85,
    4: 58.66,
    5: 15.92,
}
MEDIAN_TOLERANCE_MM = 0.05

# Restrained, distinct colors per independently trained policy instance.
POLICY_COLORS = {
    1: "#C62828",
    2: "#1565C0",
    3: "#2E7D32",
    4: "#EF6C00",
    5: "#00838F",
}

# Final cube positions from real_exps_scatter_rollouts.py (same rollout order).
RF_DROPO_POSITIONS_XZ = np.array(
    [
        [33.41, 90.08],
        [30.54, 95.86],
        [30.46, 93.05],
        [22.5, 90.44],
        [33.75, 90.06],
        [67.07, 70.84],
        [69.97, 72.48],
        [89.89, 76.78],
        [60.06, 68.05],
        [67.45, 67.29],
        [75.71, 70.12],
        [66.45, 74.06],
        [68.07, 73.84],
        [68.97, 73.48],
        [64.45, 69.29],
        [29.57, 94.96],
        [30.87, 94.66],
        [28.12, 94.16],
        [30.22, 94.86],
        [25.28, 89.48],
        [64.16, 66.56],
        [72.26, 66.17],
        [72.94, 56.65],
        [58.55, 68.81],
        [65.32, 75.85],
    ],
    dtype=float,
)
GOAL_X, GOAL_Z = 80.0, 65.0
INITIAL_X, INITIAL_Z = 0.0, 100.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Seed-wise RF-DROPO real TrunkPush analysis for rebuttal/appendix."
    )
    parser.add_argument(
        "--csvfile",
        default="results_25_rollouts.csv",
        type=str,
        help="CSV file in real_data/ with Method + Value1..Value25 columns.",
    )
    parser.add_argument(
        "--savedir",
        default=".",
        type=str,
        help="Directory for PDF/PNG/CSV outputs.",
    )
    parser.add_argument(
        "--method",
        default="RF-DROPO",
        type=str,
        help="Method row to analyze.",
    )
    return parser.parse_args()


def load_method_distances(csv_path: str, method: str) -> np.ndarray:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file does not exist: {csv_path}")

    df_wide = pd.read_csv(csv_path)
    if df_wide.columns[0].lower() != "method":
        raise ValueError("First column must be 'Method' (case-insensitive).")

    method_rows = df_wide[df_wide.iloc[:, 0] == method]
    if len(method_rows) != 1:
        raise ValueError(
            f"Expected exactly one row for method={method!r}, found {len(method_rows)}."
        )

    distances = method_rows.iloc[0, 1:].astype(float).to_numpy()
    if distances.shape[0] != N_POLICIES * N_ROLLOUTS_PER_POLICY:
        raise ValueError(
            f"Expected {N_POLICIES * N_ROLLOUTS_PER_POLICY} rollouts for {method}, "
            f"found {distances.shape[0]}."
        )
    if np.isnan(distances).any():
        raise ValueError(f"Found NaN distances for method={method!r}.")
    return distances


def verify_consecutive_policy_grouping(distances: np.ndarray) -> None:
    """
    Verify that Value1..Value25 is organized as 5 consecutive physical rollouts
    per independently inferred and trained policy, matching the reviewer-response
    seed-wise values and expected medians.
    """
    expected_by_seed = {
        1: np.array(
            [52.91157246, 58.29778040, 56.92990515, 62.87641529, 52.60290962]
        ),
        2: np.array(
            [14.1876883, 12.5120462, 15.3811736, 20.1719136, 12.7572176]
        ),
        3: np.array(
            [6.679708077, 16.29988037, 14.84824906, 13.91299033, 16.13092062]
        ),
        4: np.array(
            [58.65821767, 57.38878375, 59.51335984, 58.04884150, 59.94621589]
        ),
        5: np.array(
            [15.91663281, 7.827930761, 10.93462848, 21.78574304, 18.25444877]
        ),
    }

    print("=" * 72)
    print("Grouping verification (5 consecutive rollouts per policy seed)")
    print("=" * 72)

    for seed in range(1, N_POLICIES + 1):
        start = (seed - 1) * N_ROLLOUTS_PER_POLICY
        stop = start + N_ROLLOUTS_PER_POLICY
        observed = distances[start:stop]
        expected = expected_by_seed[seed]
        max_abs = float(np.max(np.abs(observed - expected)))
        median = float(np.median(observed))
        expected_median = EXPECTED_MEDIANS[seed]
        median_ok = abs(median - expected_median) <= MEDIAN_TOLERANCE_MM

        print(
            f"Policy {seed}: Values{start + 1}-{stop} | "
            f"max|obs-expected|={max_abs:.3e} | "
            f"median={median:.5f} (expected ~{expected_median:.2f}) | "
            f"{'OK' if median_ok else 'MISMATCH'}"
        )

        if max_abs > 1e-6:
            raise RuntimeError(
                f"Policy {seed} values do not match the documented consecutive "
                f"grouping in the source CSV (max abs diff={max_abs})."
            )
        if not median_ok:
            raise RuntimeError(
                f"Policy {seed} median {median:.5f} differs materially from "
                f"expected {expected_median:.2f}. Stopping rather than plotting "
                f"a mis-grouped figure."
            )

    print(
        "Grouping confirmed: Value1-5=Policy1, Value6-10=Policy2, "
        "Value11-15=Policy3, Value16-20=Policy4, Value21-25=Policy5."
    )
    print(
        "Supporting repository evidence: default n_test_episodes=5 in "
        "real_deployment/policy/policy.py; No-DR/BayesSim rows in the same CSV "
        "also exhibit clear blocks of five evaluations."
    )


def distances_to_long_df(distances: np.ndarray) -> pd.DataFrame:
    rows = []
    for seed in range(1, N_POLICIES + 1):
        start = (seed - 1) * N_ROLLOUTS_PER_POLICY
        stop = start + N_ROLLOUTS_PER_POLICY
        for rollout_idx, distance in enumerate(distances[start:stop], start=1):
            rows.append(
                {
                    "policy_seed": seed,
                    "rollout_idx": rollout_idx,
                    "distance_mm": float(distance),
                    "policy_label": f"Policy {seed}",
                }
            )
    return pd.DataFrame(rows)


def compute_seedwise_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seed, group in df.groupby("policy_seed"):
        distances = group["distance_mm"].to_numpy()
        q1 = float(np.quantile(distances, 0.25))
        q3 = float(np.quantile(distances, 0.75))
        rows.append(
            {
                "policy_seed": int(seed),
                "n_rollouts": int(len(distances)),
                "mean_distance_mm": float(np.mean(distances)),
                "std_distance_mm": float(np.std(distances, ddof=1)),
                "median_distance_mm": float(np.median(distances)),
                "q1_distance_mm": q1,
                "q3_distance_mm": q3,
                "iqr_distance_mm": q3 - q1,
                "min_distance_mm": float(np.min(distances)),
                "max_distance_mm": float(np.max(distances)),
                "success_rate_15_25_mm": float(
                    np.mean(distances <= THRESH_15_25)
                ),
                "success_rate_21_57_mm": float(
                    np.mean(distances <= THRESH_21_57)
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("policy_seed").reset_index(drop=True)


def print_summary(summary: pd.DataFrame) -> None:
    print("\n" + "=" * 72)
    print("Seed-wise descriptive statistics (no inferential tests)")
    print("=" * 72)
    with pd.option_context("display.max_columns", None, "display.width", 160):
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    low_mode = summary.loc[
        summary["median_distance_mm"] < 30.0, "policy_seed"
    ].tolist()
    high_mode = summary.loc[
        summary["median_distance_mm"] >= 30.0, "policy_seed"
    ].tolist()
    print("\nMode attribution (descriptive):")
    print(f"  Low-error mode policies : {low_mode}")
    print(f"  High-error mode policies: {high_mode}")
    within_iqr = summary["iqr_distance_mm"].to_numpy()
    print(
        "  Within-policy IQRs are comparatively concentrated "
        f"(IQR range {within_iqr.min():.2f}-{within_iqr.max():.2f} mm)."
    )


def plot_seedwise_distances(df: pd.DataFrame, summary: pd.DataFrame, savedir: str) -> None:
    sns.set(font_scale=1.0)
    linewidth = 5
    figsize = (16, 7.5)
    fig, ax = plt.subplots(figsize=figsize)

    order = [f"Policy {s}" for s in range(1, N_POLICIES + 1)]
    palette = {f"Policy {s}": POLICY_COLORS[s] for s in range(1, N_POLICIES + 1)}

    sns.boxplot(
        data=df,
        x="policy_label",
        y="distance_mm",
        order=order,
        palette=palette,
        width=0.45,
        showfliers=False,
        boxprops={"linewidth": 2.5, "alpha": 0.85},
        whiskerprops={"linewidth": 2.5},
        capprops={"linewidth": 2.5},
        medianprops={"color": "black", "linewidth": 3.0},
        ax=ax,
    )

    # Overlay every physical rollout.
    rng = np.random.default_rng(0)
    for i, seed in enumerate(range(1, N_POLICIES + 1)):
        seed_distances = df.loc[df["policy_seed"] == seed, "distance_mm"].to_numpy()
        jitter = rng.uniform(-0.08, 0.08, size=len(seed_distances))
        ax.scatter(
            np.full(len(seed_distances), i) + jitter,
            seed_distances,
            s=180,
            color=POLICY_COLORS[seed],
            edgecolors="black",
            linewidths=1.5,
            zorder=5,
            alpha=0.95,
        )

    # Median annotations above each policy group (above the group maximum).
    y_max = float(df["distance_mm"].max())
    y_min = float(df["distance_mm"].min())
    y_span = y_max - y_min
    for i, seed in enumerate(range(1, N_POLICIES + 1)):
        seed_distances = df.loc[df["policy_seed"] == seed, "distance_mm"]
        median = float(
            summary.loc[summary["policy_seed"] == seed, "median_distance_mm"].iloc[0]
        )
        ax.text(
            i,
            float(seed_distances.max()) + 0.035 * y_span,
            f"{median:.2f}",
            ha="center",
            va="bottom",
            fontsize=fontsize_legend,
            fontweight="bold",
            color="black",
            zorder=6,
        )

    thr_15 = ax.axhline(
        THRESH_15_25,
        color="#E64A19",
        linestyle="--",
        linewidth=linewidth,
        alpha=0.85,
        label=f"{THRESH_15_25:.2f} mm",
    )
    thr_21 = ax.axhline(
        THRESH_21_57,
        color="#0288D1",
        linestyle="--",
        linewidth=linewidth,
        alpha=0.85,
        label=f"{THRESH_21_57:.2f} mm",
    )

    ax.set_xlabel("")
    ax.set_ylabel("Final cube-to-goal distance [mm]", fontsize=fontsize_label - 10)
    ax.tick_params(axis="y", labelsize=fontsize_ticks)
    ax.tick_params(axis="x", labelsize=fontsize_label - 10)
    ax.set_ylim(bottom=max(0.0, y_min - 0.08 * y_span), top=y_max + 0.42 * y_span)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    ax.legend(
        handles=[thr_15, thr_21],
        title="Success thresholds",
        fontsize=fontsize_legend - 4,
        title_fontsize=fontsize_legend - 2,
        loc="upper right",
        bbox_to_anchor=(0.995, 0.995),
        borderaxespad=0.0,
        frameon=True,
        fancybox=True,
        facecolor="white",
        edgecolor="black",
    )

    fig.tight_layout()
    pdf_path = os.path.join(savedir, "rfdropo_real_seedwise_distances.pdf")
    png_path = os.path.join(savedir, "rfdropo_real_seedwise_distances.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {pdf_path}")
    print(f"Saved: {png_path}")


def verify_positions_against_distances(distances: np.ndarray) -> None:
    if RF_DROPO_POSITIONS_XZ.shape[0] != distances.shape[0]:
        raise RuntimeError(
            "Position array length does not match distance array length; "
            "refusing to invent a policy-to-rollout mapping."
        )

    pos_dists = np.linalg.norm(
        RF_DROPO_POSITIONS_XZ - np.array([GOAL_X, GOAL_Z]), axis=1
    )
    abs_diff = np.abs(pos_dists - distances)
    print("\nPosition-source check (real_exps_scatter_rollouts.py RF-DROPO order):")
    print(f"  max |distance(CSV) - distance(x,z)| = {abs_diff.max():.4f} mm")
    if abs_diff.max() > 1.0:
        print(
            "  WARNING: some hardcoded scatter coordinates are rounded/approximate "
            "relative to the CSV distances; seed coloring still follows the same "
            "Value1..Value25 / 5-rollout block order."
        )

    # Mode membership from positions must agree with distance-based modes.
    for seed in range(1, N_POLICIES + 1):
        start = (seed - 1) * N_ROLLOUTS_PER_POLICY
        stop = start + N_ROLLOUTS_PER_POLICY
        median_csv = float(np.median(distances[start:stop]))
        median_pos = float(np.median(pos_dists[start:stop]))
        same_mode = (median_csv < 30.0) == (median_pos < 30.0)
        if not same_mode:
            raise RuntimeError(
                f"Policy {seed}: CSV median mode and position-derived median mode disagree."
            )


def plot_seedwise_positions(savedir: str) -> None:
    """RF-DROPO-only scatter, matching real_exps_scatter_rollouts.py layout."""
    # Same seaborn theme as the manuscript scatter (darkgrid: grey axes + white grid).
    sns.set(font_scale=1.0)
    figsize = (19, 7.5)
    plt.figure(figsize=figsize)
    ax = plt.gca()

    for seed in range(1, N_POLICIES + 1):
        start = (seed - 1) * N_ROLLOUTS_PER_POLICY
        stop = start + N_ROLLOUTS_PER_POLICY
        pts = RF_DROPO_POSITIONS_XZ[start:stop]
        plt.scatter(
            pts[:, 0],
            pts[:, 1],
            c=POLICY_COLORS[seed],
            label=f"Policy {seed}",
            alpha=0.75,
            s=300,
            edgecolors="black",
            linewidth=1.5,
            zorder=4,
        )

    plt.scatter(
        GOAL_X,
        GOAL_Z,
        c="green",
        s=500,
        marker="*",
        label="Goal Point",
        edgecolors="black",
        linewidth=1,
        zorder=5,
    )
    plt.scatter(
        INITIAL_X,
        INITIAL_Z,
        c="lightgray",
        s=300,
        marker="s",
        label="Initial Position",
        edgecolors="black",
        linewidth=1,
        zorder=5,
    )

    for radius, color, label in [
        (THRESH_15_25, "#E64A19", f"{THRESH_15_25:.2f} mm"),
        (THRESH_21_57, "#0288D1", f"{THRESH_21_57:.2f} mm"),
    ]:
        circle = Circle(
            (GOAL_X, GOAL_Z),
            radius,
            fill=False,
            color=color,
            linestyle="--",
            linewidth=3,
            alpha=0.9,
            label=label,
            zorder=3,
        )
        ax.add_patch(circle)

    # Same axis padding / aspect convention as real_exps_scatter_rollouts.py
    all_x = np.concatenate(
        [RF_DROPO_POSITIONS_XZ[:, 0], [GOAL_X, INITIAL_X]]
    )
    all_z = np.concatenate(
        [RF_DROPO_POSITIONS_XZ[:, 1], [GOAL_Z, INITIAL_Z]]
    )
    plt.xlim(all_x.min() - 5, all_x.max() + 5)
    plt.ylim(all_z.min() - 5, all_z.max() + 5)
    ax.invert_yaxis()

    # Scale bar: same placement as the manuscript scatter (0.65, 0.15)
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    scale_x_axis = 0.65
    scale_y_axis = 0.15
    scale_length_data = 30.5  # Cube side length (30.5 mm)
    scale_x_data = x_min + scale_x_axis * (x_max - x_min)
    scale_y_data = y_min + scale_y_axis * (y_max - y_min)
    cap_height = 2.0
    plt.plot(
        [scale_x_data, scale_x_data + scale_length_data],
        [scale_y_data, scale_y_data],
        color="black",
        linewidth=3,
        zorder=6,
    )
    plt.plot(
        [scale_x_data, scale_x_data],
        [scale_y_data - cap_height, scale_y_data + cap_height],
        color="black",
        linewidth=3,
        zorder=6,
    )
    plt.plot(
        [scale_x_data + scale_length_data, scale_x_data + scale_length_data],
        [scale_y_data - cap_height, scale_y_data + cap_height],
        color="black",
        linewidth=3,
        zorder=6,
    )
    plt.text(
        scale_x_data + scale_length_data / 2.0,
        scale_y_data - (y_max - y_min) * 0.02,
        f"{scale_length_data:g} mm",
        ha="center",
        va="top",
        fontsize=fontsize_ticks - 10,
    )

    plt.xlabel("X Coordinate", fontsize=fontsize_label - 10)
    plt.ylabel("Z Coordinate", fontsize=fontsize_label - 10)
    plt.tick_params(axis="both", labelsize=fontsize_ticks)
    # Seaborn darkgrid background + visible white grid (same look as manuscript scatter).
    ax.set_axisbelow(True)
    plt.grid(True, color="white", linewidth=1.2, alpha=0.9)
    plt.legend(
        fontsize=fontsize_legend,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=True,
        fancybox=True,
        shadow=True,
        facecolor="white",
        edgecolor="black",
    )

    plt.tight_layout()
    pdf_path = os.path.join(savedir, "rfdropo_real_seedwise_positions.pdf")
    png_path = os.path.join(savedir, "rfdropo_real_seedwise_positions.png")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")


def main():
    args = parse_args()
    os.makedirs(args.savedir, exist_ok=True)

    csv_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "real_data", args.csvfile
    )
    if not os.path.isabs(args.csvfile) and os.path.exists(
        os.path.join("real_data", args.csvfile)
    ):
        # Prefer CWD-relative real_data path when launched from visualizations/.
        csv_path = os.path.join("real_data", args.csvfile)
    elif os.path.isabs(args.csvfile):
        csv_path = args.csvfile

    print(f"Source CSV: {os.path.abspath(csv_path)}")
    distances = load_method_distances(csv_path, args.method)
    verify_consecutive_policy_grouping(distances)

    df = distances_to_long_df(distances)
    summary = compute_seedwise_summary(df)
    print_summary(summary)

    summary_path = os.path.join(args.savedir, "rfdropo_real_seedwise_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"\nSaved: {summary_path}")

    plot_seedwise_distances(df, summary, args.savedir)

    verify_positions_against_distances(distances)
    plot_seedwise_positions(args.savedir)

    print("\n" + "=" * 72)
    print("Interpretation constraints (for response letter / manuscript)")
    print("=" * 72)
    print(
        "- Bimodality is primarily policy-seed-level.\n"
        "- It is not caused by one isolated rollout.\n"
        "- It is not caused by only one policy.\n"
        "- Policies 2, 3, and 5 populate the low-error mode.\n"
        "- Policies 1 and 4 populate the high-error mode.\n"
        "- Within-policy results are comparatively concentrated.\n"
        "- These data alone cannot uniquely attribute failed transfers to "
        "parameter inference versus RL training."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
