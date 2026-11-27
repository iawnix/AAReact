#!/usr/bin/env python3
"""Read the single active experiment configuration for shell and Python entrypoints."""
from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "active_experiment.toml"


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with path.open("rb") as handle:
        config = tomllib.load(handle)
    if config["dataset"]["train_batches"] != [0] or config["dataset"]["extra_batches"] != [1]:
        raise ValueError("当前实验要求 train_batches=[0]、extra_batches=[1]")
    if not set(config["train"]["search_methods"]) <= set(config["hyper"]["methods"]):
        raise ValueError("训练方法必须包含在超参数方法中")
    return config


def split_name(seed: int, test_size: float) -> str:
    return f"seed_{seed}_test_{str(test_size).replace('.', '-')}"


def get_field(config: dict[str, Any], field: str) -> Any:
    if field in config.get("paths", {}):
        return str((ROOT / config["paths"][field]).resolve())
    if field == "dataset_root":
        return str((ROOT / config["dataset"]["root"]).resolve())
    if field == "source_csv":
        return str((ROOT / config["dataset"]["root"] / config["dataset"]["source_csv"]).resolve())
    for section in ("primary", "features"):
        if field.startswith(section + "_") and field[len(section)+1:] in config.get(section, {}):
            return config[section][field[len(section)+1:]]
    if field == "n_cpu":
        return config["train"].get("n_cpu", 5)
    if field == "primary_seed":
        return config["splits"]["primary_seed"]
    if field == "primary_test_size":
        return config["splits"]["primary_test_size"]
    aliases = {
        "dataset_targets": ("dataset", "targets"),
        "targets": ("train", "targets"),
        "models": ("train", "models"),
        "descriptors": ("train", "descriptors"),
        "train_methods": ("train", "search_methods"),
        "seeds": ("splits", "seeds"),
        "test_sizes": ("splits", "test_sizes"),
        "hyper_methods": ("hyper", "methods"),
        "train_batches": ("dataset", "train_batches"),
        "extra_batches": ("dataset", "extra_batches"),
    }
    if field == "reference_split":
        return split_name(config["hyper"]["reference_seed"], config["hyper"]["reference_test_size"])
    if field == "reference_seed":
        return config["hyper"]["reference_seed"]
    if field == "reference_test_size":
        return config["hyper"]["reference_test_size"]
    if field == "hyper_cv":
        return config["hyper"]["cv"]
    if field == "hyper_n_trials":
        return config["hyper"]["n_trials"]
    if field == "hyper_n_startup_trials":
        return config["hyper"]["n_startup_trials"]
    if field == "objective_std_penalty":
        return config["hyper"]["objective_std_penalty"]
    if field == "train_gap_penalty":
        return config["hyper"]["train_gap_penalty"]
    if field == "primary_split":
        return split_name(config["splits"]["primary_seed"], config["splits"]["primary_test_size"])
    if field in aliases:
        section, key = aliases[field]
        return config[section][key]
    raise KeyError(field)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--field", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    value = get_field(load_config(args.config), args.field)
    if args.json:
        print(json.dumps(value, ensure_ascii=False))
    elif isinstance(value, list):
        for item in value:
            print(item)
    else:
        print(value)


if __name__ == "__main__":
    main()
