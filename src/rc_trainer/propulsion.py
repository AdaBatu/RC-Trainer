from __future__ import annotations

import math
import re

from scipy.optimize import brentq

from .aero import AeroPolar
from .errors import ConfigError
from .models import PerformancePoint, PerformanceResult, TaggedValue


PROP_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*[xX×]\s*(\d+(?:\.\d+)?)\s*$")
INCH_M = 0.0254
G = 9.80665


def parse_propeller(propulsion: dict) -> tuple[str, float, float]:
    if "propeller" in propulsion:
        designation = str(propulsion["propeller"])
        match = PROP_RE.match(designation)
        if not match:
            raise ConfigError(f"Invalid propeller notation {designation!r}; expected diameter x pitch, e.g. 13x7")
        diameter_in, pitch_in = map(float, match.groups())
    else:
        diameter_in = float(propulsion["prop_diameter_in"])
        pitch_in = float(propulsion["prop_pitch_in"])
        designation = f"{diameter_in:g}x{pitch_in:g}"
    if diameter_in <= 0 or pitch_in <= 0:
        raise ConfigError("Propeller diameter and pitch must be positive")
    return designation, diameter_in * INCH_M, pitch_in * INCH_M


class PropulsionModel:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        p = cfg["propulsion"]
        self.p = p
        self.designation, self.diameter_m, self.pitch_m = parse_propeller(p)
        self.prop_count = int(p.get("prop_count", 1))
        self.rpm_efficiency = float(p.get("rpm_efficiency", 0.85))
        self.pitch_efficiency = float(p.get("pitch_speed_efficiency", 0.80))
        self.exponent = float(p.get("thrust_curve_exponent", 1.5))
        if not 0 < self.rpm_efficiency <= 1 or not 0 < self.pitch_efficiency <= 1 or self.exponent <= 0:
            raise ConfigError("RPM/pitch efficiencies must be in (0,1] and thrust exponent positive")
        if "measured_rpm" in p:
            self.rpm = TaggedValue(float(p["measured_rpm"]), "MEASURED / USER PROVIDED")
        else:
            motor = p.get("motor", {})
            kv = motor.get("kv_rpm_per_v", p.get("kv_rpm_per_v"))
            voltage = motor.get("battery_voltage_loaded_v", p.get("battery_voltage_loaded_v"))
            if kv is None or voltage is None:
                raise ConfigError("Supply measured_rpm or motor KV and loaded battery voltage")
            self.rpm = TaggedValue(float(kv) * float(voltage) * self.rpm_efficiency, "ESTIMATED")
        self.ideal_pitch_speed = TaggedValue(self.pitch_m * self.rpm.value / 60.0, "CALCULATED")
        self.zero_thrust_speed = TaggedValue(self.ideal_pitch_speed.value * self.pitch_efficiency, "ESTIMATED")
        if "measured_static_thrust_N" in p:
            static = float(p["measured_static_thrust_N"])
            source = "MEASURED / USER PROVIDED"
        elif "static_thrust_N" in p:
            static = float(p["static_thrust_N"])
            source = "USER PROVIDED"
        else:
            rho = float(cfg.get("cfd", {}).get("density_kg_m3", cfg.get("environment", {}).get("density_kg_m3", 1.225)))
            ct0 = float(p.get("static_thrust_coefficient", 0.10))
            static = ct0 * rho * (self.rpm.value / 60.0) ** 2 * self.diameter_m ** 4
            source = "ESTIMATED (static CT model)"
            p.setdefault("static_thrust_scope", "PER_PROP")
        thrust_scope = str(p.get("static_thrust_scope", "TOTAL")).upper()
        self.static_thrust = TaggedValue(static * self.prop_count if thrust_scope == "PER_PROP" else static, source)
        if thrust_scope not in {"TOTAL", "PER_PROP"}:
            raise ConfigError("static_thrust_scope must be TOTAL or PER_PROP")
        power = p.get("max_electrical_power_W", p.get("max_power_W"))
        power_scope = str(p.get("power_scope", "TOTAL")).upper()
        if power is None:
            voltage = p.get("battery_voltage_loaded_v", p.get("motor", {}).get("battery_voltage_loaded_v"))
            current = p.get("max_current_A")
            power = float(voltage) * float(current) if voltage is not None and current is not None else None
        if power is not None and power_scope == "PER_PROP":
            power = float(power) * self.prop_count
        if power_scope not in {"TOTAL", "PER_PROP"}:
            raise ConfigError("power_scope must be TOTAL or PER_PROP")
        self.electrical_power = TaggedValue(float(power), "USER PROVIDED" if "max_electrical_power_W" in p or "max_power_W" in p else "ESTIMATED") if power is not None else None
        motor_eff = float(p.get("motor_efficiency", 0.85))
        esc_eff = float(p.get("esc_efficiency", 0.97))
        self.shaft_power = TaggedValue(self.electrical_power.value * motor_eff * esc_eff, "ESTIMATED") if self.electrical_power else None

    def thrust_at(self, velocity_mps: float) -> tuple[float, bool]:
        ratio = max(0.0, velocity_mps / self.zero_thrust_speed.value)
        model = self.static_thrust.value * max(0.0, 1.0 - ratio ** self.exponent)
        limited = False
        if velocity_mps > 0 and self.shaft_power is not None:
            limit = self.shaft_power.value / velocity_mps
            if limit < model:
                model, limited = limit, True
        return max(0.0, model), limited


def solve_performance(cfg: dict, polar: AeroPolar) -> PerformanceResult:
    prop = PropulsionModel(cfg)
    rho = float(cfg.get("cfd", {}).get("density_kg_m3", cfg.get("environment", {}).get("density_kg_m3", 1.225)))
    mass = float(cfg["mass"]["total_kg"])
    weight = mass * G
    area = float(cfg["reference"]["area_m2"])
    clmax = polar.cl_max
    stall = math.sqrt(2 * weight / (rho * area * clmax))
    warnings = []
    approximate_clmax = int(max(range(len(polar.cl_values)), key=lambda i: polar.cl_values[i])) == len(polar.cl_values) - 1
    if approximate_clmax:
        warnings.append("Polar does not show a lift peak; highest reliable CL used as approximate CLmax.")

    def point(v: float) -> PerformancePoint:
        required_cl = 2 * weight / (rho * v * v * area)
        alpha, alpha_source = polar.alpha_for_cl(required_cl)
        _, cd, _, _ = polar.coefficients(alpha)
        drag = 0.5 * rho * v * v * area * cd
        thrust, limited = prop.thrust_at(v)
        return PerformancePoint(v, required_cl, alpha, cd, drag, thrust, thrust - drag, alpha_source, limited)

    low = stall * 1.0001
    high = prop.zero_thrust_speed.value * 0.9999
    sweep = []
    vmax = None
    equilibrium = None
    status = "VALID"
    if high <= low:
        warnings.append("Estimated zero-thrust speed is not above stall speed; no level-flight solution interval.")
        status = "QUESTIONABLE"
    else:
        count = int(cfg.get("analysis", {}).get("speed_sweep_points", 160))
        for i in range(count):
            v = low + (high - low) * i / (count - 1)
            try:
                sweep.append(point(v))
            except ValueError:
                continue
        brackets = [(a.velocity_mps, b.velocity_mps) for a, b in zip(sweep, sweep[1:]) if a.excess_thrust_n * b.excess_thrust_n <= 0]
        if brackets:
            a, b = brackets[-1]
            root = brentq(lambda v: point(v).excess_thrust_n, a, b, xtol=1e-8)
            equilibrium = point(root)
            vmax = TaggedValue(root, "CALCULATED")
            sweep.append(equilibrium)
            sweep.sort(key=lambda item: item.velocity_mps)
        else:
            warnings.append("No thrust/drag equilibrium found between stall and zero-thrust speed.")
            status = "QUESTIONABLE"
            if sweep:
                fallback = max(sweep, key=lambda item: item.velocity_mps)
                vmax = TaggedValue(fallback.velocity_mps, "ESTIMATED FROM HIGHEST VALID SWEEP SPEED")
                warnings.append("Using the highest valid speed in the sweep as an estimated maximum speed.")
    if equilibrium:
        tol = max(0.02, 1e-3 * equilibrium.drag_n)
        checks = [
            equilibrium.velocity_mps > stall,
            equilibrium.velocity_mps < prop.zero_thrust_speed.value,
            abs(equilibrium.thrust_n - equilibrium.drag_n) <= tol,
            polar.cl_bounds[0] <= equilibrium.required_cl <= polar.cl_bounds[1],
            polar.reliable_bounds[0] <= equilibrium.alpha_deg <= polar.reliable_bounds[1],
        ]
        if not all(checks):
            status = "QUESTIONABLE"
            warnings.append("One or more maximum-speed physical validation checks failed.")
    return PerformanceResult(
        prop.designation, prop.diameter_m, prop.pitch_m, prop.rpm, prop.ideal_pitch_speed,
        prop.zero_thrust_speed, prop.static_thrust, prop.electrical_power, prop.shaft_power,
        TaggedValue(stall, "ESTIMATED" if approximate_clmax else "CALCULATED"), vmax, equilibrium,
        status, warnings, sweep,
    )
