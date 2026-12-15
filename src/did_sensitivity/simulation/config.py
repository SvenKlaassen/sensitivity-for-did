"""Resolve simulation configs against the shared design declaration.

The production design -- ``mu2``, ``gamma``, ``seed_master``, ``eps_scale``,
``level``, the posited scalars, the estimand tuple, the panel size -- lives in
exactly one place, ``simulations/config/design.yaml``. Every sweep config
declares ``extends: design.yaml`` and carries only what is genuinely
run-specific (``n_rep``, ``n_jobs``, ``output_dir``, its tuned-learner cache and
its own grid axes). :func:`load_config` performs the merge, so the scripts, the
runner and the notebooks all read one resolved mapping and the design values are
never transcribed by hand.

The merge is **one level deep per top-level section**: a child's ``base`` and
``grid`` entries update the parent's key by key, and any nested mapping (e.g.
``base.posited``) is replaced wholesale rather than merged, so a child that
posits its own scalars must state all of them. Merging happens before
``run_simulation`` is called, so ``save_results`` records the *resolved* config
in ``metadata.yml`` -- provenance improves rather than degrades.

Grid key order is load-bearing: ``coverage._expand_grid`` iterates ``list(grid)``
to build the scenario product, so the key order fixes the scenario enumeration
order and hence the row order of the written CSVs. A merged grid is therefore
re-emitted in the canonical :data:`GRID_KEY_ORDER` rather than in whatever order
the merge happened to produce (determinism contract).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

__all__ = ["load_config", "oracle_stem", "posited_to_scalars"]

# Canonical grid axis order -- the scenario enumeration order, and therefore the
# CSV row order, of every sweep. Matches the `grid` keys `run_simulation`
# honours; unknown keys sort after these (alphabetically) so a typo cannot
# silently reshuffle committed output.
GRID_KEY_ORDER = (
    "dgp_type",
    "assignment_method",
    "control_group",
    "nuisance",
    "n_obs",
    "sensitivity_input",
    "r2_alpha_source",
)

# Required keys of the `posited` scalar block, and their downstream names in the
# `normalize_sensitivity` scalar contract (`cf_y` is the config-facing spelling
# of the outcome-side share `R2_y`).
POSITED_KEYS = ("mu2", "rho", "cf_y")
_POSITED_RENAME = {"mu2": "mu2", "rho": "rho", "cf_y": "R2_y"}

# File-stem tokens for the committed per-design artifacts under `results/oracle/`
# (`oracle_params_`, `true_effects_`, `agg_weights_` all share the stem). Kept in
# code rather than in the design YAML: the tokens are a naming *convention* that
# the committed filenames and the `\input`/`\includegraphics` references in
# docs/ depend on, not a tunable design parameter. `simultaneous` maps to the
# empty token so today's committed `..._nt` / `..._seq_nt` names are reproduced
# exactly; `not_yet_treated` is reserved for when the oracle supports it.
_STEM_ASSIGNMENT_TOKEN = {"simultaneous": "", "sequential": "seq_"}
_STEM_CONTROL_TOKEN = {"never_treated": "nt", "not_yet_treated": "nyt"}


def _merge_section(parent: Any, child: Any) -> Any:
    """One-level merge of a single top-level section; the child wins per key."""
    if isinstance(parent, Mapping) and isinstance(child, Mapping):
        return {**parent, **child}
    return child


def _ordered_grid(grid: Mapping[str, Any]) -> dict[str, Any]:
    """Re-emit a grid in :data:`GRID_KEY_ORDER` (scenario/row order is fixed)."""
    known = [k for k in GRID_KEY_ORDER if k in grid]
    extra = sorted(k for k in grid if k not in GRID_KEY_ORDER)
    return {k: grid[k] for k in [*known, *extra]}


def load_config(path: str | Path) -> dict:
    """Parse a YAML config and resolve its ``extends:`` chain.

    ``extends`` names a sibling config (resolved relative to *this* config's own
    directory) whose sections this one updates -- see the module docstring for
    the merge depth. Returns the fully resolved mapping with ``extends``
    removed, so callers cannot tell a merged config from a self-contained one.
    """
    path = Path(path)
    child = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent_spec = child.pop("extends", None)

    resolved = child
    if parent_spec is not None:
        resolved = load_config(path.parent / parent_spec)
        for key, value in child.items():
            resolved[key] = _merge_section(resolved.get(key), value)

    if "grid" in resolved:
        resolved["grid"] = _ordered_grid(resolved["grid"])
    return resolved


def oracle_stem(
    dgp_type: int, assignment_method: str, control_group: str = "never_treated"
) -> str:
    """Shared file stem of one design's committed artifacts, e.g. ``dgp1_seq_nt``.

    Callers prefix the artifact family: ``oracle_params_{stem}.csv``,
    ``true_effects_{stem}.csv``, ``agg_weights_{stem}_{aggregation}.csv``.
    """
    try:
        assign = _STEM_ASSIGNMENT_TOKEN[assignment_method]
    except KeyError:
        raise ValueError(
            f"unknown assignment_method {assignment_method!r}; expected one of "
            f"{sorted(_STEM_ASSIGNMENT_TOKEN)}."
        ) from None
    try:
        control = _STEM_CONTROL_TOKEN[control_group]
    except KeyError:
        raise ValueError(
            f"unknown control_group {control_group!r}; expected one of "
            f"{sorted(_STEM_CONTROL_TOKEN)}."
        ) from None
    return f"dgp{int(dgp_type)}_{assign}{control}"


def posited_to_scalars(posited: Mapping | None) -> dict[str, float]:
    """Validate the posited block and rename it to the downstream contract.

    Takes the config-facing ``{mu2, rho, cf_y}`` (exactly those keys) and returns
    the ``{mu2, rho, R2_y}`` scalars :func:`normalize_sensitivity` consumes.
    """
    if not isinstance(posited, Mapping):
        raise ValueError(
            "sensitivity_input='posited' requires a `posited` mapping with keys "
            f"{POSITED_KEYS}, got {posited!r}."
        )
    missing = set(POSITED_KEYS) - set(posited)
    extra = set(posited) - set(POSITED_KEYS)
    if missing or extra:
        raise ValueError(
            f"`posited` must have exactly the keys {POSITED_KEYS} "
            f"(missing={sorted(missing)}, unexpected={sorted(extra)})."
        )
    return {_POSITED_RENAME[k]: float(posited[k]) for k in POSITED_KEYS}
