from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .errors import ConfigError


MODES = {"USER_TABLE", "AUTO_CFD"}
MESH_LEVELS = {"preview", "coarse", "nominal", "fine"}


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    try:
        data = yaml.safe_load(config_path.read_text())
    except FileNotFoundError as exc:
        raise ConfigError(f"Configuration not found: {config_path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("Top-level YAML value must be a mapping")
    data["_config_dir"] = str(config_path.parent)
    validate_config(data)
    return data


def _required(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"Missing required setting: {where}.{key}")
    return mapping[key]


def validate_config(cfg: dict[str, Any]) -> None:
    aircraft = _required(cfg, "aircraft", "root")
    if not isinstance(aircraft, dict) or not str(aircraft.get("name", "")).strip():
        raise ConfigError("aircraft.name must be a non-empty string")
    mass = _required(cfg, "mass", "root")
    if float(_required(mass, "total_kg", "mass")) <= 0:
        raise ConfigError("mass.total_kg must be positive")
    aero = _required(cfg, "aero", "root")
    mode = str(_required(aero, "mode", "aero")).upper()
    if mode not in MODES:
        raise ConfigError(f"aero.mode must be one of {sorted(MODES)}")
    aero["mode"] = mode
    ref = cfg.get("reference")
    if mode == "USER_TABLE":
        if not isinstance(ref, dict):
            raise ConfigError("Missing required setting: root.reference")
        reference_source = str(ref.get("source", "user")).lower()
        if reference_source != "user":
            raise ConfigError("USER_TABLE requires reference.source: user")
        for key in ("area_m2", "span_m", "chord_m"):
            if float(_required(ref, key, "reference")) <= 0:
                raise ConfigError(f"reference.{key} must be positive")
    else:
        if ref is None:
            ref = {"source": "geometry"}
            cfg["reference"] = ref
        if not isinstance(ref, dict):
            raise ConfigError("reference must be a mapping")
        reference_source = str(ref.get("source", "geometry")).lower()
        if reference_source not in {"geometry", "user"}:
            raise ConfigError("reference.source must be geometry or user")
        ref["source"] = reference_source
        if reference_source == "user":
            for key in ("area_m2", "span_m", "chord_m"):
                if float(_required(ref, key, "reference")) <= 0:
                    raise ConfigError(f"reference.{key} must be positive")
    if mode == "USER_TABLE":
        table = _required(cfg, "aero_table", "root")
        arrays = [table.get(k) for k in ("alpha_deg", "CL", "CD", "Cm")]
        if any(not isinstance(a, list) for a in arrays):
            raise ConfigError("aero_table alpha_deg, CL, CD, and Cm must be lists")
        if len({len(a) for a in arrays}) != 1 or len(arrays[0]) < 2:
            raise ConfigError("aero_table arrays must have equal lengths of at least two")
        duplicates = len(set(map(float, arrays[0]))) != len(arrays[0])
        if duplicates and not bool(aero.get("average_duplicate_alpha", False)):
            raise ConfigError(
                "Duplicate alpha entries are rejected; set aero.average_duplicate_alpha: true to average them"
            )
    else:
        cfd = _required(cfg, "cfd", "root")
        if len(_required(cfd, "aoa_deg", "cfd")) < 2:
            raise ConfigError("cfd.aoa_deg must contain at least two values")
        for key in ("velocity_mps", "density_kg_m3", "dynamic_viscosity_pa_s"):
            if float(_required(cfd, key, "cfd")) <= 0:
                raise ConfigError(f"cfd.{key} must be positive")
        mesh_level = str(cfd.get("mesh_level", "nominal")).lower()
        if mesh_level not in MESH_LEVELS:
            raise ConfigError(f"cfd.mesh_level must be one of {sorted(MESH_LEVELS)}")
        cfd["mesh_level"] = mesh_level
        geometry = _required(cfg, "geometry", "root")
        for key in ("body_stl", "wing_stl", "tail_stl", "misc_stl"):
            _required(geometry, key, "geometry")
    propulsion = _required(cfg, "propulsion", "root")
    if "propeller" not in propulsion and not (
        "prop_diameter_in" in propulsion and "prop_pitch_in" in propulsion
    ):
        raise ConfigError("propulsion requires propeller (for example '13x7') or diameter/pitch fields")
    if float(propulsion.get("prop_count", 1)) <= 0:
        raise ConfigError("propulsion.prop_count must be positive")
    flightgear = cfg.get("flightgear", {})
    if not isinstance(flightgear, dict):
        raise ConfigError("flightgear must be a mapping")
    initial_throttle = float(flightgear.get("initial_throttle", 0.0))
    if not 0.0 <= initial_throttle <= 1.0:
        raise ConfigError("flightgear.initial_throttle must be between 0 and 1")
    controller = cfg.get("flight_controller", {})
    if not isinstance(controller, dict):
        raise ConfigError("flight_controller must be a mapping")
    if bool(controller.get("enabled", False)):
        if str(controller.get("type", "automaton_aero")) != "automaton_aero":
            raise ConfigError("flight_controller.type must be automaton_aero")
        _required(controller, "source_dir", "flight_controller")
        loop_hz = float(controller.get("loop_hz", 100.0))
        if not 10.0 <= loop_hz <= 500.0:
            raise ConfigError("flight_controller.loop_hz must be between 10 and 500")
        max_attitude = float(controller.get("max_setpoint_deg", 30.0))
        if not 0.0 < max_attitude <= 60.0:
            raise ConfigError("flight_controller.max_setpoint_deg must be between 0 and 60")
        for key in ("roll_output_sign", "pitch_output_sign"):
            if float(controller.get(key, 1.0 if key == "roll_output_sign" else -1.0)) not in (-1.0, 1.0):
                raise ConfigError(f"flight_controller.{key} must be -1 or 1")


def resolve_path(cfg: dict[str, Any], value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(cfg["_config_dir"]) / path
    return path.resolve()
