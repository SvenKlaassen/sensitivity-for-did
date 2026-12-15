"""Persist coverage results and run metadata.

CSV writing is pinned to ``lineterminator="\\n"`` so reruns produce byte-identical
files on every platform (the determinism contract). The wall-clock run tag lives
only in ``metadata.yml`` -- never in the determinism-checked CSVs.
"""

from __future__ import annotations

from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd
import yaml

__all__ = ["save_results"]


def _package_version() -> str:
    try:
        return version("did-sensitivity")
    except PackageNotFoundError:  # editable / unbuilt checkout
        return "unknown"


def save_results(
    results: dict[str, pd.DataFrame],
    out_dir: str | Path,
    *,
    config: dict,
) -> dict[str, Path]:
    """Write each result frame to ``<out_dir>/<name>.csv`` plus a ``metadata.yml``.

    Parameters
    ----------
    results : dict
        ``{name: DataFrame}`` (e.g. from
        :func:`~did_sensitivity.simulation.coverage.run_simulation`).
    out_dir : str or pathlib.Path
        Output directory; created if missing.
    config : dict
        The parsed YAML config, recorded in the metadata together with
        ``seed_master``, the package version and the UTC run tag.

    Returns
    -------
    dict
        ``{name: Path}`` for every file written (including ``"metadata"``).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    for name, frame in results.items():
        path = out / f"{name}.csv"
        frame.to_csv(path, index=False, lineterminator="\n")
        written[name] = path

    metadata = {
        "seed_master": int(config["base"]["seed_master"]),
        "package_version": _package_version(),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "n_rows": {name: int(len(frame)) for name, frame in results.items()},
    }
    meta_path = out / "metadata.yml"
    with meta_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(metadata, fh, sort_keys=True, default_flow_style=False)
    written["metadata"] = meta_path
    return written
