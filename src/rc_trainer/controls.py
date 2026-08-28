from __future__ import annotations

import math
from dataclasses import dataclass


DEFAULT_EFFECTIVENESS = {"elevator": 2.8, "aileron": 2.4, "rudder": 2.0}
DEFAULT_DRAG_FACTOR = 0.8


@dataclass
class ControlDerivatives:
    name: str
    control_type: str
    effectiveness_per_rad: float
    effectiveness_source: str
    dcl: float = 0.0
    dcd_quadratic: float = 0.0
    dcy: float = 0.0
    dcl_roll: float = 0.0
    dcm: float = 0.0
    dcn: float = 0.0


def derive_controls(cfg: dict) -> list[ControlDerivatives]:
    ref = cfg["reference"]
    s_ref, chord, span = map(float, (ref["area_m2"], ref["chord_m"], ref["span_m"]))
    result = []
    for name, control in cfg.get("controls", {}).items():
        kind = str(control.get("type", name)).lower()
        if kind not in DEFAULT_EFFECTIVENESS:
            raise ValueError(f"Unsupported control type for {name}: {kind}")
        supplied = "effectiveness_per_rad" in control
        effectiveness = float(control.get("effectiveness_per_rad", DEFAULT_EFFECTIVENESS[kind]))
        area = float(control["area_m2"])
        ratio = area / s_ref
        arm = control.get("lever_arm_m", {})
        x, y, z = (float(arm.get(k, 0.0)) for k in ("x", "y", "z"))
        drag_k = float(control.get("drag_factor", DEFAULT_DRAG_FACTOR))
        d = ControlDerivatives(name, kind, effectiveness, "USER PROVIDED" if supplied else "ANALYTICALLY ESTIMATED")
        d.dcd_quadratic = drag_k * ratio
        if kind in ("elevator", "aileron"):
            d.dcl = ratio * effectiveness
            d.dcm = x * ratio * effectiveness / chord
            d.dcl_roll = -y * ratio * effectiveness / span
        elif kind == "rudder":
            d.dcy = ratio * effectiveness
            d.dcn = x * ratio * effectiveness / span
            d.dcl_roll = -z * ratio * effectiveness / span
        result.append(d)
    return result


def command_to_deflection_rad(command: float, control: dict) -> float:
    command = max(-1.0, min(1.0, float(command)))
    limit = float(control["max_positive_deg"] if command >= 0 else abs(control["max_negative_deg"]))
    return math.radians(command * limit)


def default_stability_derivatives(cfg: dict) -> dict[str, tuple[float, str]]:
    supplied = cfg.get("stability_derivatives", {})
    defaults = {"Cl_beta": -0.08, "Cn_beta": 0.12, "CY_beta": -0.35, "Cl_p": -0.45, "Cm_q": -8.0, "Cn_r": -0.20}
    return {
        key: (float(supplied.get(key, value)), "USER PROVIDED" if key in supplied else "ANALYTICALLY ESTIMATED")
        for key, value in defaults.items()
    }
