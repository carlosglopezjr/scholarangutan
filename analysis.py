import json
from statistics import mean, stdev
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

def load_results(filepath:str) -> list[dict]:
    with open(filepath, "r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]
    
def summarize_results(results: list[dict]) -> dict:
    successful = [
        result for result in results
        if result["status"] == "success"
    ]

    total_experiments = len(results)
    successful_experiments = len(successful)
    failed_experiments = total_experiments - successful_experiments

    #Extracted paired grounding rates
    grounding_pairs =[]

    for result in successful:
        original = result["original_metrics"]["full_support_rate"]
        final = result["final_metrics"]["full_support_rate"]

        if original is not None and final is not None:
            grounding_pairs.append((original,final))

    original_rates = [original for original, final in grounding_pairs]
    final_rates = [final for original, final in grounding_pairs]

    improvements = [
        final - original
        for original, final in grounding_pairs
    ]

    execution_times = [
        result["execution_time"] for result in successful
    ]

    revisions = [
        result["revisions"] for result in successful
    ]

    revision_count = sum(1 for count in revisions if count >0)

    return {
    "total_experiments": total_experiments,
    "successful_experiments": successful_experiments,
    "failed_experiments": failed_experiments,

    "success_rate": (
        successful_experiments / total_experiments
        if total_experiments else None
    ),

    "evaluable_experiments": len(grounding_pairs),

    "mean_original_grounding": (
        mean(original_rates) if original_rates else None
    ),

    "mean_final_grounding": (
        mean(final_rates) if final_rates else None
    ),

    "mean_grounding_improvement": (
        mean(improvements) if improvements else None
    ),

    "mean_execution_time": (
        mean(execution_times) if execution_times else None
    ),

    "mean_revisions": (
        mean(revisions) if revisions else None
    ),

    "revision_frequency": (
        revision_count / successful_experiments
        if successful_experiments else None
    ),

    "std_original_grounding": (
    stdev(original_rates)
    if len(original_rates) > 1 else None
    ),

    "std_final_grounding": (
        stdev(final_rates)
        if len(final_rates) > 1 else None
    ),

    "std_grounding_improvement": (
        stdev(improvements)
        if len(improvements) > 1 else None
    ),

    "std_execution_time": (
        stdev(execution_times)
        if len(execution_times) > 1 else None
    ),
    }

def plot_grounding(results: list[dict], filepath: str) -> None:

    successful = [
        result for result in results
        if result["status"] == "success"
        and result["original_metrics"]["full_support_rate"] is not None
        and result["final_metrics"]["full_support_rate"] is not None
    ]

    if not successful:
        raise ValueError("No evaluable grounding results.")

    labels = [
        f"{result['id']}  ·  {result['category']}"
        for result in successful
    ]

    original = np.array([
        result["original_metrics"]["full_support_rate"] * 100
        for result in successful
    ])

    final = np.array([
        result["final_metrics"]["full_support_rate"] * 100
        for result in successful
    ])

    improvements = final - original

    # Color palette
    background = "#15120F"
    foreground = "#F5EDE4"
    muted = "#A89B8E"
    original_color = "#75604D"
    final_color = "#F59E0B"
    grid_color = "#302820"

    fig, ax = plt.subplots(figsize=(12, 6))

    fig.patch.set_facecolor(background)
    ax.set_facecolor(background)

    y = np.arange(len(labels))
    height = 0.30

    ax.barh(
        y - 0.17,
        original,
        height=height,
        color=original_color,
        label="Original answer",
        zorder=3
    )

    ax.barh(
        y + 0.17,
        final,
        height=height,
        color=final_color,
        label="Final answer",
        zorder=3
    )

    # Direct value annotations
    for i, (before, after, improvement) in enumerate(
        zip(original, final, improvements)
    ):

        ax.text(
            before + 1,
            i - 0.17,
            f"{before:.1f}%",
            color=muted,
            va="center",
            fontsize=10
        )

        ax.text(
            after + 1,
            i + 0.17,
            f"{after:.1f}%",
            color=final_color,
            va="center",
            fontsize=10,
            fontweight="bold"
        )

        ax.text(
            127,
            i,
            f"{improvement:+.1f} pp",
            color=final_color if improvement > 0 else muted,
            va="center",
            ha="right",
            fontweight="bold",
            fontsize=10
        )

    # Axis styling
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=foreground, fontsize=11)
    ax.invert_yaxis()

    ax.set_xlim(0, 130)
    ax.set_xticks(np.arange(0, 101, 20))

    ax.tick_params(
        axis="both",
        colors=muted,
        length=0
    )

    ax.grid(
        axis="x",
        color=grid_color,
        linewidth=0.8
    )

    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xlabel(
        "Scientific claim support (%)",
        color=muted,
        labelpad=12
    )

    # Header
    fig.text(
        0.055, 0.93,
        "Scientific Grounding",
        fontsize=24,
        fontweight="bold",
        color=foreground
    )

    fig.text(
        0.055, 0.875,
        f"Scholarangutan  ·  Pilot benchmark (n={len(labels)})"
        f"  ·  Mean improvement: {mean(improvements):+.2f} pp",
        fontsize=11,
        color=muted
    )

    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        ncol=2,
        frameon=False,
        labelcolor=foreground
    )

    # Methodological qualification
    fig.text(
        0.055, 0.035,
        "Grounding assessed by an LLM verifier against publication abstracts.",
        color=muted,
        fontsize=9
    )

    fig.subplots_adjust(
        left=0.25,
        right=0.95,
        top=0.76,
        bottom=0.15
    )

    fig.savefig(
        filepath,
        dpi=300,
        bbox_inches="tight",
        facecolor=background
    )

    plt.close(fig)

from matplotlib.patches import Patch


def plot_execution_time(results: list[dict], filepath: str) -> None:

    successful = [
        result for result in results
        if result["status"] == "success"
    ]

    if not successful:
        raise ValueError("No successful experiments.")

    labels = [
        f"{result['id']}  ·  {result['category']}"
        for result in successful
    ]

    execution_times = [
        result["execution_time"]
        for result in successful
    ]

    revisions = [
        result["revisions"]
        for result in successful
    ]

    average_time = mean(execution_times)

    # Color palette
    background = "#15120F"
    foreground = "#F5EDE4"
    muted = "#A89B8E"
    grid_color = "#302820"

    revision_colors = {
        0: "#75604D",
        1: "#C2410C",
        2: "#F59E0B"
    }

    colors = [
        revision_colors.get(count, "#2DD4BF")
        for count in revisions
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    fig.patch.set_facecolor(background)
    ax.set_facecolor(background)

    y = np.arange(len(labels))

    bars = ax.barh(
        y,
        execution_times,
        height=0.55,
        color=colors,
        zorder=3
    )

    # Runtime annotations
    ax.bar_label(
        bars,
        fmt="%.1f s",
        padding=8,
        color=foreground,
        fontsize=11
    )

    # Mean execution time
    mean_line = ax.axvline(
        average_time,
        color="#FBBF24",
        linestyle="--",
        linewidth=1.8,
        label=f"Mean: {average_time:.1f} s",
        zorder=4
    )

    # Axis styling
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=foreground, fontsize=11)
    ax.invert_yaxis()

    ax.set_xlim(0, max(execution_times) * 1.20)

    ax.tick_params(
        axis="both",
        colors=muted,
        length=0
    )

    ax.grid(axis="x", color=grid_color, linewidth=0.8)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xlabel(
        "End-to-end execution time (seconds)",
        color=muted,
        labelpad=12
    )

    # Figure header
    fig.text(
        0.055, 0.93,
        "Computational Performance",
        fontsize=24,
        fontweight="bold",
        color=foreground
    )

    fig.text(
        0.055, 0.875,
        f"Scholarangutan  ·  Pilot benchmark (n={len(labels)})"
        f"  ·  Mean latency: {average_time:.2f} s",
        fontsize=11,
        color=muted
    )

    # Custom legend
    legend_elements = [
        Patch(
            facecolor=revision_colors.get(count, "#2DD4BF"),
            label=f"{count} revision{'s' if count != 1 else ''}"
        )
        for count in sorted(set(revisions))
    ]

    legend_elements.append(mean_line)

    ax.legend(
        handles=legend_elements,
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        ncol=4,
        frameon=False,
        labelcolor=foreground
    )

    fig.text(
        0.055, 0.035,
        "Runtime includes retrieval, ranking, generation, verification and revision.",
        color=muted,
        fontsize=9
    )

    fig.subplots_adjust(
        left=0.25,
        right=0.95,
        top=0.76,
        bottom=0.15
    )

    fig.savefig(
        filepath,
        dpi=300,
        bbox_inches="tight",
        facecolor=background
    )

    plt.close(fig)

from matplotlib.ticker import MaxNLocator


def plot_claim_correction(results: list[dict], filepath: str) -> None:

    successful = [
        result for result in results
        if result["status"] == "success"
        and result["original_metrics"]["total_claims"] > 0
        and result["final_metrics"]["total_claims"] > 0
    ]

    if not successful:
        raise ValueError("No evaluable claim results.")

    categories = [
        "partially_supported",
        "unsupported",
        "contradicted"
    ]

    labels = [
        "Partially supported",
        "Unsupported",
        "Contradicted"
    ]

    original = [
        sum(result["original_metrics"][category]
            for result in successful)
        for category in categories
    ]

    final = [
        sum(result["final_metrics"][category]
            for result in successful)
        for category in categories
    ]

    # Scholarangutan color palette
    background = "#15120F"
    foreground = "#F5EDE4"
    muted = "#A89B8E"
    original_color = "#75604D"
    final_color = "#F59E0B"
    grid_color = "#302820"

    fig, ax = plt.subplots(figsize=(12, 5))

    fig.patch.set_facecolor(background)
    ax.set_facecolor(background)

    y = np.arange(len(labels))
    height = 0.30

    original_bars = ax.barh(
        y - 0.17,
        original,
        height=height,
        color=original_color,
        label="Original answer",
        zorder=3
    )

    final_bars = ax.barh(
        y + 0.17,
        final,
        height=height,
        color=final_color,
        label="Final answer",
        zorder=3
    )

    ax.bar_label(
        original_bars,
        fmt="%d",
        padding=8,
        color=foreground,
        fontsize=11
    )

    ax.bar_label(
        final_bars,
        fmt="%d",
        padding=8,
        color=final_color,
        fontsize=11,
        fontweight="bold"
    )

    # Axis styling
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=foreground, fontsize=12)
    ax.invert_yaxis()

    ax.set_xlim(0, max(1, *original, *final) * 1.25)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax.tick_params(axis="both", colors=muted, length=0)
    ax.grid(axis="x", color=grid_color, linewidth=0.8)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xlabel(
        "Number of claims",
        color=muted,
        labelpad=12
    )

    # Header
    fig.text(
        0.055, 0.93,
        "Claim-Level Correction",
        fontsize=24,
        fontweight="bold",
        color=foreground
    )

    fig.text(
        0.055, 0.865,
        f"Scholarangutan  ·  Pilot benchmark (n={len(successful)})"
        f"  ·  Insufficiently supported claims: {sum(original)} → {sum(final)}",
        fontsize=11,
        color=muted
    )

    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        ncol=2,
        frameon=False,
        labelcolor=foreground
    )

    fig.text(
        0.055, 0.035,
        "Claim classifications are based on LLM verification "
        "against publication abstracts.",
        color=muted,
        fontsize=9
    )

    fig.subplots_adjust(
        left=0.25,
        right=0.95,
        top=0.74,
        bottom=0.17
    )

    fig.savefig(
        filepath,
        dpi=300,
        bbox_inches="tight",
        facecolor=background
    )

    plt.close(fig)