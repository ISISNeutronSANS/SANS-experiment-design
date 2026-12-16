"""Data serialization and provenance reporting for SANS simulation and design."""

from __future__ import annotations

import datetime
import json
from typing import Any, Dict, Sequence

import numpy as np

from sans_experiment_design.core.config import InstrumentConfig, MeasurementConfig


def format_header_comments(metadata: Dict[str, Any]) -> str:
    """Format metadata dictionary into standard commented ASCII header lines."""
    lines = ["# SANS Simulation / Experiment Design Data Output"]
    for key, val in metadata.items():
        lines.append(f"# {key}: {val}")
    return "\n".join(lines)


def save_ascii_sans(
    output_path: str,
    q: np.ndarray,
    i_obs: np.ndarray,
    di_obs: np.ndarray,
    i_theory: np.ndarray,
    incident: np.ndarray,
    metadata: Dict[str, Any] | None = None,
) -> None:
    """Save simulated SANS dataset as an ASCII table with metadata provenance."""
    meta = metadata or {}
    meta.setdefault("timestamp", datetime.datetime.now(datetime.timezone.utc).isoformat())
    meta.setdefault("columns", "q_A^-1 I_cm^-1 dI_cm^-1 I_theory_cm^-1 incident_counts")

    header_text = format_header_comments(meta)
    table = np.column_stack([q, i_obs, di_obs, i_theory, incident])
    np.savetxt(output_path, table, header=header_text)


def write_matrix(path: str, matrix: np.ndarray, names: Sequence[str]) -> None:
    """Write labelled square matrix with human-readable column headers."""
    header = " ".join(names)
    np.savetxt(path, matrix, header=header)


def write_summary_table(
    output_prefix: str,
    rows: Sequence[dict],
    configs: Sequence[MeasurementConfig],
    param_names: Sequence[str],
) -> None:
    """Write tested allocation candidates and uncertainties to summary file."""
    table_rows = []
    for row in rows:
        flat_row = [row["score"]]
        flat_row.extend(row["seconds"])
        flat_row.extend(row["uncertainties"])
        table_rows.append(flat_row)

    header = ["score"]
    header.extend(f"seconds_{config.name}" for config in configs)
    header.extend(f"sigma_{name}" for name in param_names)
    np.savetxt(f"{output_prefix}_allocation_summary.dat", np.asarray(table_rows), header=" ".join(header))


def write_design_report(
    output_prefix: str,
    payload: Dict[str, Any],
) -> None:
    """Persist optimal design results and metadata as JSON."""
    with open(f"{output_prefix}_best_design.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
