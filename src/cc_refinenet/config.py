"""Configuration loading with YAML inheritance, dot-path CLI overrides, and validation."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

from .contours import CONTOUR_METHODS
from .utils import canonical_sha256

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

VALID_MODES = {"cc_refinenet", "patchcore_baseline"}
VALID_EVAL_CHECKPOINTS = {"last", "best_train_loss"}
VALID_PU_MODES = {"base_threshold", "self_trim"}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_yaml_with_inheritance(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    visited = set() if seen is None else set(seen)
    if resolved in visited:
        raise ValueError(f"Cyclic base_config inheritance detected at {resolved}")
    visited.add(resolved)
    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a YAML mapping: {resolved}")
    base_rel = raw.pop("base_config", None)
    if base_rel is None:
        return raw
    base_path = (resolved.parent / base_rel).resolve()
    base_cfg = _load_yaml_with_inheritance(base_path, visited)
    return _deep_merge(base_cfg, raw)


def apply_overrides(cfg: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """Apply dot-notation CLI overrides such as 'model.use_self_attention=false'."""
    updated = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'; expected KEY=VALUE")
        dotted_key, raw_value = item.split("=", 1)
        parts = [part.strip() for part in dotted_key.split(".") if part.strip()]
        if not parts:
            raise ValueError(f"Empty key in override '{item}'")
        parsed_value = yaml.safe_load(raw_value)
        cursor: Any = updated
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                raise KeyError(f"Unknown config section '{part}' in override '{item}'")
            cursor = cursor[part]
        leaf = parts[-1]
        if leaf not in cursor:
            raise KeyError(f"Unknown config key '{dotted_key}' in override '{item}'")
        cursor[leaf] = parsed_value
    return updated


def validate_config(cfg: dict[str, Any]) -> None:
    if cfg["mode"] not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{cfg['mode']}'; expected one of {sorted(VALID_MODES)}")
    if cfg["contour"]["method"] not in CONTOUR_METHODS:
        raise ValueError(
            f"Unsupported contour.method '{cfg['contour']['method']}'; "
            f"expected one of {sorted(CONTOUR_METHODS)}"
        )
    if cfg["train"]["eval_checkpoint"] not in VALID_EVAL_CHECKPOINTS:
        raise ValueError(f"Invalid train.eval_checkpoint: {cfg['train']['eval_checkpoint']}")
    if cfg["train"]["pu_mode"] not in VALID_PU_MODES:
        raise ValueError(f"Invalid train.pu_mode: {cfg['train']['pu_mode']}")
    if int(cfg["model"]["token_dim"]) % 2 != 0:
        raise ValueError("model.token_dim must be even")
    if int(cfg["model"]["num_prototypes"]) < 1:
        raise ValueError("model.num_prototypes must be >= 1")


def _resolve_relative_paths(cfg: dict[str, Any]) -> dict[str, Any]:
    resolved = copy.deepcopy(cfg)
    for key in ("cache_dir", "output_dir"):
        raw = Path(resolved["paths"][key])
        if not raw.is_absolute():
            resolved["paths"][key] = str((PROJECT_ROOT / raw).resolve())
    return resolved


def load_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    overrides: Iterable[str] = (),
) -> dict[str, Any]:
    path = Path(config_path)
    cfg = _load_yaml_with_inheritance(path)
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    cfg = _resolve_relative_paths(cfg)
    validate_config(cfg)
    cfg["config_sha256"] = canonical_sha256(cfg)
    return cfg
