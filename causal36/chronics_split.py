"""Deterministic, month-stratified Chronics split utilities.

For the NeurIPS 2020 small dataset, scenario IDs have the form
``Scenario_april_000``. We keep every month represented in both train and test,
while ensuring that individual Chronics IDs never overlap.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def resolve_chronics_dir(env_path: str | Path, chronics_dir: str | Path | None = None) -> Path:
    """Resolve the Chronics directory from an explicit path or Grid2Op env path."""
    if chronics_dir is not None:
        path = Path(chronics_dir).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Chronics directory does not exist: {path}")
        return path

    root = Path(env_path).expanduser()
    candidates = [root / "chronics"]
    # Some downloaded Grid2Op archives contain an additional environment-name folder.
    candidates.extend(root.glob("*/chronics") if root.is_dir() else [])
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Cannot find a 'chronics' folder under --env={root}. "
        "Pass --chronics-dir with the exact folder containing Scenario_* directories."
    )


def discover_chronics_ids(chronics_dir: str | Path) -> list[str]:
    path = Path(chronics_dir)
    if not path.is_dir():
        raise FileNotFoundError(path)
    ids = sorted(p.name for p in path.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not ids:
        raise RuntimeError(f"No Chronics scenario subdirectories found in {path}")
    return ids


def _stratum_id(chronics_id: str) -> str:
    """Return the month/group prefix before the trailing numeric scenario index."""
    match = re.match(r"^(?P<group>.+)_\d+$", str(chronics_id))
    return match.group("group") if match else str(chronics_id)


def make_month_stratified_split(
    env_path: str | Path,
    out_path: str | Path,
    *,
    chronics_dir: str | Path | None = None,
    seed: int = 2026,
    test_per_group: int = 10,
) -> dict[str, Any]:
    """Create a reproducible split by sampling ``test_per_group`` IDs per month.

    For the user's 576 scenarios (12 months x 48 scenarios), the default
    produces 456 training IDs and 120 test IDs.
    """
    source_dir = resolve_chronics_dir(env_path, chronics_dir)
    ids = discover_chronics_ids(source_dir)
    groups: dict[str, list[str]] = defaultdict(list)
    for scenario_id in ids:
        groups[_stratum_id(scenario_id)].append(scenario_id)

    if test_per_group < 1:
        raise ValueError("test_per_group must be at least 1")
    too_small = {k: len(v) for k, v in groups.items() if len(v) <= test_per_group}
    if too_small:
        raise ValueError(
            "Each Chronics group must contain more scenarios than test_per_group; "
            f"invalid groups: {too_small}"
        )

    import numpy as np
    rng = np.random.default_rng(int(seed))
    train_ids: list[str] = []
    test_ids: list[str] = []
    group_counts: dict[str, dict[str, int]] = {}
    for group_name in sorted(groups):
        members = sorted(groups[group_name])
        chosen = set(rng.choice(members, size=int(test_per_group), replace=False).tolist())
        group_test = sorted(chosen)
        group_train = [x for x in members if x not in chosen]
        train_ids.extend(group_train)
        test_ids.extend(group_test)
        group_counts[group_name] = {
            "total": len(members),
            "train": len(group_train),
            "test": len(group_test),
        }

    train_ids = sorted(train_ids)
    test_ids = sorted(test_ids)
    if set(train_ids) & set(test_ids):
        raise AssertionError("Internal error: train/test Chronics overlap")
    if len(train_ids) + len(test_ids) != len(ids):
        raise AssertionError("Internal error: split does not cover all discovered IDs")

    payload: dict[str, Any] = {
        "schema_version": 1,
        "strategy": "month_stratified_random_by_chronics_id",
        "seed": int(seed),
        "test_per_group": int(test_per_group),
        "source_chronics_dir": str(source_dir),
        "n_total": len(ids),
        "n_train": len(train_ids),
        "n_test": len(test_ids),
        "group_counts": group_counts,
        "train_ids": train_ids,
        "test_ids": test_ids,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def expand_month_stratified_test_split(
    source_split_path: str | Path,
    out_path: str | Path,
    *,
    additional_test_per_group: int = 6,
    seed: int = 2027,
) -> dict[str, Any]:
    """Expand an existing held-out test split without moving old test IDs to train.

    The existing test Chronics remain test-only.  Additional test IDs are
    sampled from the existing training IDs, stratified by the same month/group
    prefix.  The caller must regenerate the controlled training dataset from
    the returned reduced train ID list before using the expanded test set.
    """
    import numpy as np

    source_path = Path(source_split_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Source Chronics split not found: {source_path}")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    train_ids = source.get("train_ids")
    test_ids = source.get("test_ids")
    if not isinstance(train_ids, list) or not isinstance(test_ids, list):
        raise ValueError("Source split must contain train_ids and test_ids lists")
    if len(set(train_ids)) != len(train_ids) or len(set(test_ids)) != len(test_ids):
        raise ValueError("Source split contains duplicate Chronics IDs")
    if set(train_ids) & set(test_ids):
        raise ValueError("Source split contains overlapping train/test Chronics IDs")
    if additional_test_per_group < 1:
        raise ValueError("additional_test_per_group must be at least 1")

    train_by_group: dict[str, list[str]] = defaultdict(list)
    test_by_group: dict[str, list[str]] = defaultdict(list)
    for scenario_id in train_ids:
        train_by_group[_stratum_id(str(scenario_id))].append(str(scenario_id))
    for scenario_id in test_ids:
        test_by_group[_stratum_id(str(scenario_id))].append(str(scenario_id))

    if set(train_by_group) != set(test_by_group):
        raise ValueError("Source split does not contain the same Chronics groups in train and test")
    too_small = {
        group: len(members)
        for group, members in train_by_group.items()
        if len(members) < additional_test_per_group
    }
    if too_small:
        raise ValueError(
            "Not enough training Chronics to expand the test split in every group: "
            f"{too_small}"
        )

    rng = np.random.default_rng(int(seed))
    new_train: list[str] = []
    new_test: list[str] = []
    group_counts: dict[str, dict[str, int]] = {}
    added_ids: list[str] = []
    for group in sorted(train_by_group):
        members = sorted(train_by_group[group])
        old_test = sorted(test_by_group[group])
        chosen = set(
            rng.choice(members, size=int(additional_test_per_group), replace=False).tolist()
        )
        added = sorted(chosen)
        remain = [item for item in members if item not in chosen]
        new_train.extend(remain)
        new_test.extend(old_test)
        new_test.extend(added)
        added_ids.extend(added)
        group_counts[group] = {
            "total": len(members) + len(old_test),
            "train": len(remain),
            "test_previous": len(old_test),
            "test_added": len(added),
            "test": len(old_test) + len(added),
        }

    new_train = sorted(new_train)
    new_test = sorted(new_test)
    if set(new_train) & set(new_test):
        raise AssertionError("Internal error: expanded train/test split overlaps")
    if set(new_test) < set(test_ids):
        raise AssertionError("Internal error: original test Chronics were not preserved")
    if len(new_train) + len(new_test) != len(train_ids) + len(test_ids):
        raise AssertionError("Internal error: expanded split does not cover original IDs")

    payload: dict[str, Any] = {
        "schema_version": 2,
        "strategy": "preserve_original_test_and_add_month_stratified_test_ids",
        "seed": int(seed),
        "source_split_file": str(source_path),
        "source_strategy": source.get("strategy"),
        "source_seed": source.get("seed"),
        "source_chronics_dir": source.get("source_chronics_dir"),
        "source_n_train": len(train_ids),
        "source_n_test": len(test_ids),
        "additional_test_per_group": int(additional_test_per_group),
        "n_total": len(new_train) + len(new_test),
        "n_train": len(new_train),
        "n_test": len(new_test),
        "n_test_added": len(added_ids),
        "group_counts": group_counts,
        "train_ids": new_train,
        "test_ids": new_test,
        "added_test_ids": added_ids,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_chronics_split(split_path: str | Path, split_name: str) -> tuple[list[str], dict[str, Any]]:
    """Load and validate exact Chronics IDs for ``train`` or ``test``."""
    if split_name not in {"train", "test"}:
        raise ValueError("split_name must be 'train' or 'test'")
    path = Path(split_path)
    if not path.is_file():
        raise FileNotFoundError(f"Chronics split file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    train_ids = payload.get("train_ids")
    test_ids = payload.get("test_ids")
    if not isinstance(train_ids, list) or not isinstance(test_ids, list):
        raise ValueError("Split JSON must contain list fields 'train_ids' and 'test_ids'")
    if not all(isinstance(x, str) and x for x in train_ids + test_ids):
        raise ValueError("All Chronics IDs in split JSON must be non-empty strings")
    if len(set(train_ids)) != len(train_ids) or len(set(test_ids)) != len(test_ids):
        raise ValueError("Duplicate Chronics IDs found in split JSON")
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise ValueError(f"Train/test Chronics overlap in split JSON: {sorted(overlap)[:10]}")
    selected = train_ids if split_name == "train" else test_ids
    if not selected:
        raise ValueError(f"The '{split_name}' split is empty")
    return list(selected), payload
