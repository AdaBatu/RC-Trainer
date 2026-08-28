from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from .errors import ConfigError
from .models import PolarPoint


class AeroPolar:
    """Final accepted polar with shape-preserving interpolation."""

    def __init__(self, points: list[PolarPoint], reliable_bounds: tuple[float, float] | None = None):
        accepted = [p for p in points if p.status == "CONVERGED"]
        if len(accepted) < 2:
            raise ConfigError("At least two CONVERGED aerodynamic points are required")
        accepted.sort(key=lambda p: p.alpha_deg)
        self.points = accepted
        self.alpha = np.asarray([p.alpha_deg for p in accepted], dtype=float)
        self.cl_values = np.asarray([p.cl for p in accepted], dtype=float)
        self.cd_values = np.asarray([p.cd for p in accepted], dtype=float)
        self.cm_values = np.asarray([p.cm for p in accepted], dtype=float)
        self.reliable_bounds = reliable_bounds or (float(self.alpha[0]), float(self.alpha[-1]))
        self._cl = PchipInterpolator(self.alpha, self.cl_values, extrapolate=False)
        self._cd = PchipInterpolator(self.alpha, self.cd_values, extrapolate=False)
        self._cm = PchipInterpolator(self.alpha, self.cm_values, extrapolate=False)

    @classmethod
    def from_user_table(cls, cfg: dict) -> "AeroPolar":
        table = cfg["aero_table"]
        rows: dict[float, list[tuple[float, float, float]]] = defaultdict(list)
        for a, cl, cd, cm in zip(table["alpha_deg"], table["CL"], table["CD"], table["Cm"]):
            rows[float(a)].append((float(cl), float(cd), float(cm)))
        points = []
        for alpha, vals in rows.items():
            count = len(vals)
            points.append(
                PolarPoint(
                    alpha,
                    sum(v[0] for v in vals) / count,
                    sum(v[1] for v in vals) / count,
                    sum(v[2] for v in vals) / count,
                    "USER",
                )
            )
        return cls(points)

    @classmethod
    def from_cfd_csv(
        cls,
        path: Path,
        include_questionable: bool = False,
        max_gap_deg: float = 4.0,
        poststall: dict | None = None,
    ) -> "AeroPolar":
        points = []
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                status = row.get("status", "CONVERGED").upper()
                if status == "FAILED" or (status == "QUESTIONABLE" and not include_questionable):
                    continue
                points.append(
                    PolarPoint(
                        float(row["alpha_deg"]), float(row["CL"]), float(row["CD"]),
                        float(row["Cm"]), "CFD", "CONVERGED" if status == "QUESTIONABLE" else status,
                    )
                )
        points.sort(key=lambda p: p.alpha_deg)
        gaps = [b.alpha_deg - a.alpha_deg for a, b in zip(points, points[1:])]
        if gaps and max(gaps) > max_gap_deg:
            raise ConfigError(
                f"Accepted CFD polar contains a {max(gaps):.3g} deg gap, exceeding "
                f"cfd.max_interpolation_gap_deg={max_gap_deg}; failed points will not be silently bridged"
            )
        reliable = (points[0].alpha_deg, points[-1].alpha_deg) if points else None
        model = poststall or {}
        if points and bool(model.get("enabled", False)):
            end = float(model.get("alpha_end_deg", 30.0))
            step = float(model.get("step_deg", 2.0))
            cd90 = float(model.get("cd_at_90_deg", 1.8))
            last = points[-1]
            alpha = last.alpha_deg + step
            while alpha <= end + 1e-9:
                blend = min(1.0, (alpha - last.alpha_deg) / max(1e-6, end - last.alpha_deg))
                radians = math.radians(alpha)
                cl_plate = math.sin(2 * radians)
                cd_plate = cd90 * math.sin(radians) ** 2
                points.append(PolarPoint(alpha, (1-blend)*last.cl + blend*cl_plate,
                                         (1-blend)*last.cd + blend*cd_plate,
                                         (1-blend)*last.cm, "ESTIMATED_POSTSTALL"))
                alpha += step
        return cls(points, reliable)

    @property
    def alpha_bounds(self) -> tuple[float, float]:
        return float(self.alpha[0]), float(self.alpha[-1])

    @property
    def cl_bounds(self) -> tuple[float, float]:
        return float(np.min(self.cl_values)), float(np.max(self.cl_values))

    @property
    def cl_max(self) -> float:
        return float(np.max(self.cl_values))

    @property
    def alpha_at_cl_max(self) -> float:
        return float(self.alpha[int(np.argmax(self.cl_values))])

    def coefficients(self, alpha_deg: float) -> tuple[float, float, float, str]:
        lo, hi = self.alpha_bounds
        if not lo <= alpha_deg <= hi:
            raise ValueError(f"alpha {alpha_deg:.3f} deg outside polar [{lo:.3f}, {hi:.3f}]")
        source = "USER PROVIDED" if any(abs(p.alpha_deg - alpha_deg) < 1e-9 and p.source == "USER" for p in self.points) else (
            "CFD DERIVED" if any(abs(p.alpha_deg - alpha_deg) < 1e-9 for p in self.points) else "INTERPOLATED"
        )
        return float(self._cl(alpha_deg)), float(self._cd(alpha_deg)), float(self._cm(alpha_deg)), source

    def alpha_for_cl(self, required_cl: float) -> tuple[float, str]:
        # Level-flight speed work uses the pre-stall, rising CL branch only.
        peak = int(np.argmax(self.cl_values))
        branch_cl = self.cl_values[: peak + 1]
        branch_alpha = self.alpha[: peak + 1]
        order = np.argsort(branch_cl)
        cl_sorted = branch_cl[order]
        alpha_sorted = branch_alpha[order]
        unique_cl, indices = np.unique(cl_sorted, return_index=True)
        if required_cl < unique_cl[0] - 1e-9 or required_cl > unique_cl[-1] + 1e-9:
            raise ValueError(
                f"required CL {required_cl:.4f} outside reliable rising branch "
                f"[{unique_cl[0]:.4f}, {unique_cl[-1]:.4f}]"
            )
        alpha = float(PchipInterpolator(unique_cl, alpha_sorted[indices])(required_cl))
        direct = any(abs(p.cl - required_cl) < 1e-9 for p in self.points)
        return alpha, "CFD DERIVED" if direct and self.points[0].source == "CFD" else (
            "USER PROVIDED" if direct else "INTERPOLATED"
        )

    def dense_points(self, step_deg: float = 0.25) -> list[PolarPoint]:
        lo, hi = self.alpha_bounds
        alphas = np.arange(lo, hi + step_deg * 0.5, step_deg)
        source_at = {round(p.alpha_deg, 9): p.source for p in self.points}
        result = []
        for alpha in alphas:
            cl, cd, cm, _ = self.coefficients(float(alpha))
            source = source_at.get(round(float(alpha), 9), "INTERPOLATED")
            result.append(PolarPoint(float(alpha), cl, cd, cm, source))
        return result


def write_polar_csv(polar: AeroPolar, path: Path, step_deg: float = 0.25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["alpha_deg", "CL", "CD", "Cm", "source"])
        for p in polar.dense_points(step_deg):
            writer.writerow([f"{p.alpha_deg:.4f}", f"{p.cl:.7f}", f"{p.cd:.7f}", f"{p.cm:.7f}", p.source])


def atmospheric_metrics(cfg: dict) -> tuple[float, float]:
    cfd = cfg.get("cfd", {})
    rho = float(cfd.get("density_kg_m3", cfg.get("environment", {}).get("density_kg_m3", 1.225)))
    velocity = float(cfd.get("velocity_mps", cfg.get("analysis", {}).get("reference_velocity_mps", 18.0)))
    mu = float(cfd.get("dynamic_viscosity_pa_s", cfg.get("environment", {}).get("dynamic_viscosity_pa_s", 1.81e-5)))
    sound = float(cfg.get("environment", {}).get("speed_of_sound_mps", 343.0))
    chord = float(cfg["reference"]["chord_m"])
    return rho * velocity * chord / mu, velocity / sound
