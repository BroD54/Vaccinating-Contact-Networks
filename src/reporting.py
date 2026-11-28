"""Persist sweep results to disk: a per-strategy CSV, a plot, and a run log.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RUN_LOG_PATH = RESULTS_DIR / "runs.log"


@dataclass
class RunMetadata:
    dataset: str
    transmissibility: float
    trials: int
    seed: int | None
    n_nodes: int
    n_edges: int
    strategies: list[str]
    timestamp: str


def _run_dir_name(meta: RunMetadata) -> str:
    """Name the run by its parameters
    """
    strategies = "-".join(sorted(meta.strategies)) or "none"
    return (
        f"{meta.dataset}_T{meta.transmissibility}_trials{meta.trials}"
        f"_seed{meta.seed}_{strategies}"
    )


def save_run(df: pd.DataFrame, meta: RunMetadata) -> Path:
    """Write `sweep.csv`, `sweep.png`, and `run.json` under a folder in
    `results/` named for this run's parameters, and append a one-line
    summary to `results/runs.log`. Returns the run's folder.
    """
    run_dir = RESULTS_DIR / _run_dir_name(meta)
    run_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(run_dir / "sweep.csv", index=False)
    (run_dir / "run.json").write_text(json.dumps(asdict(meta), indent=2))
    _plot(df, meta, run_dir / "sweep.png")

    with RUN_LOG_PATH.open("a") as f:
        f.write(
            f"{meta.timestamp}  dataset={meta.dataset} T={meta.transmissibility} "
            f"trials={meta.trials} seed={meta.seed} strategies={meta.strategies} -> {run_dir}\n"
        )

    return run_dir


def _plot(df: pd.DataFrame, meta: RunMetadata, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, group in df.groupby("strategy"):
        group = group.sort_values("coverage")
        ax.plot(
            group["coverage"] * 100,
            group["mean_fraction_infected"] * 100,
            marker="o",
            markersize=4,
            label=name,
        )
    ax.set_xlabel("Vaccination coverage (%)")
    ax.set_ylabel("Mean outbreak size (% infected)")
    ax.set_title(f"{meta.dataset}  (T={meta.transmissibility}, {meta.trials} trials)")
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def timestamp_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
