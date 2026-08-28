from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TaggedValue:
    value: Any
    source: str


@dataclass
class PolarPoint:
    alpha_deg: float
    cl: float
    cd: float
    cm: float
    source: str
    status: str = "CONVERGED"


@dataclass
class PerformancePoint:
    velocity_mps: float
    required_cl: float
    alpha_deg: float
    cd: float
    drag_n: float
    thrust_n: float
    excess_thrust_n: float
    alpha_source: str
    power_limited: bool = False


@dataclass
class PerformanceResult:
    prop_designation: str
    diameter_m: float
    pitch_m: float
    rpm: TaggedValue
    ideal_pitch_speed_mps: TaggedValue
    zero_thrust_speed_mps: TaggedValue
    static_thrust_n: TaggedValue
    electrical_power_w: TaggedValue | None
    shaft_power_w: TaggedValue | None
    stall_speed_mps: TaggedValue
    vmax_mps: TaggedValue | None
    equilibrium: PerformancePoint | None
    status: str
    warnings: list[str] = field(default_factory=list)
    sweep: list[PerformancePoint] = field(default_factory=list)


@dataclass
class GeometryComponent:
    role: str
    path: Path
    bounds: list[list[float]]
    vertices: int
    faces: int
    watertight: bool
    volume_m3: float
    repair_actions: list[str] = field(default_factory=list)


@dataclass
class GenerationContext:
    config_path: Path
    output_dir: Path
    config: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

