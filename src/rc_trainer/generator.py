from __future__ import annotations

import json
import csv
from pathlib import Path

import trimesh

from .aero import AeroPolar, write_polar_csv
from .cfd import create_case, probe_openfoam, run_aoa_sweep
from .config import load_config
from .controls import default_stability_derivatives, derive_controls
from .errors import GenerationError
from .geometry import estimate_inertia, inspect_and_combine
from .outputs import generate_flightgear, generate_jsbsim, write_performance_plots, write_report, write_speed_sweep
from .propulsion import solve_performance


def generate(
    config_path: str | Path,
    output_dir: str | Path = "output",
    run_cfd: bool = False,
    resume_cfd: bool = False,
) -> dict:
    cfg = load_config(config_path)
    if "inertia_kg_m2" in cfg["mass"]:
        cfg["mass"]["_inertia_source"] = "USER PROVIDED"
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    geometry, geometry_notes, combined_path = None, None, None
    if cfg["aero"]["mode"] == "AUTO_CFD" or "geometry" in cfg:
        geometry, geometry_notes, combined_path = inspect_and_combine(cfg, output)
        if "inertia_kg_m2" not in cfg["mass"]:
            cfg["mass"]["inertia_kg_m2"], inertia_notes = estimate_inertia(cfg)
            cfg["mass"]["_inertia_source"] = "GEOMETRY DERIVED / ANALYTICALLY ESTIMATED"
            geometry_notes.extend(inertia_notes)
    if cfg["aero"]["mode"] == "USER_TABLE":
        polar = AeroPolar.from_user_table(cfg)
    else:
        if combined_path is None:
            raise GenerationError("AUTO_CFD requires combined geometry")
        mesh = trimesh.load_mesh(combined_path, force="mesh")
        case_dir = output / "cfd" / "case"
        create_case(cfg, case_dir, mesh.bounds.tolist())
        results = output / "cfd" / "aoa_results.csv"
        if run_cfd:
            environment = probe_openfoam()
            (output / "cfd" / "openfoam_environment.txt").write_text(environment + "\n")
            run_aoa_sweep(cfg, case_dir, results, resume=resume_cfd)
        elif not results.exists():
            raise GenerationError(
                f"AUTO_CFD case generated at {case_dir}, but no results exist. "
                "Run again with --run-cfd, or place aoa_results.csv under output/cfd."
            )
        cfd_cfg = cfg.get("cfd", {})
        polar = AeroPolar.from_cfd_csv(
            results,
            bool(cfd_cfg.get("include_questionable", False)),
            float(cfd_cfg.get("max_interpolation_gap_deg", 4.0)),
            cfd_cfg.get("poststall"),
        )
        with results.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        counts: dict[str, int] = {}
        for row in rows:
            status = row.get("status", "UNKNOWN")
            counts[status] = counts.get(status, 0) + 1
        cfg["_cfd_stats"] = {
            "status_counts": counts,
            "iterations_total": sum(int(float(row.get("iterations", 0))) for row in rows),
        }
    write_polar_csv(polar, output / "aero" / "aero_polar.csv", float(cfg.get("aero", {}).get("interpolation_step_deg", .25)))
    controls = derive_controls(cfg)
    stability = default_stability_derivatives(cfg)
    performance = solve_performance(cfg, polar)
    if cfg["aero"]["mode"] == "AUTO_CFD" and polar.alpha_bounds[0] <= 0 <= polar.alpha_bounds[1]:
        delta = min(1.0, polar.alpha_bounds[1], -polar.alpha_bounds[0])
        if delta > 0:
            cm_slope = (polar.coefficients(delta)[2] - polar.coefficients(-delta)[2]) / (2 * delta)
            if cm_slope >= 0:
                performance.status = "QUESTIONABLE"
                performance.warnings.append(
                    f"Longitudinal static stability is unfavorable: dCm/dalpha={cm_slope:.6g} per degree. "
                    "Verify the transformed CG; it may be too far aft."
                )
    write_speed_sweep(performance, output / "propulsion" / "speed_sweep.csv")
    write_performance_plots(performance, output / "propulsion" / "plots")
    jsbsim = output / "jsbsim" / f"{cfg['aircraft']['name']}.xml"
    generate_jsbsim(cfg, polar, controls, stability, performance, jsbsim)
    launcher = generate_flightgear(cfg, jsbsim, output / "flightgear", combined_path)
    report = output / "reports" / "aircraft_report.txt"
    write_report(cfg, polar, controls, stability, performance, report, geometry, geometry_notes)
    summary = {
        "aircraft": cfg["aircraft"]["name"], "aero_mode": cfg["aero"]["mode"],
        "reference": {
            "area_m2": cfg["reference"]["area_m2"], "span_m": cfg["reference"]["span_m"],
            "chord_m": cfg["reference"]["chord_m"], "source": cfg["reference"].get("source", "user"),
        },
        "mesh_level": cfg.get("cfd", {}).get("mesh_level") if cfg["aero"]["mode"] == "AUTO_CFD" else None,
        "status": performance.status, "stall_speed_mps": performance.stall_speed_mps.value,
        "zero_thrust_speed_mps": performance.zero_thrust_speed_mps.value,
        "vmax_equilibrium_mps": performance.vmax_mps.value if performance.vmax_mps else None,
        "vmax_equilibrium_kmh": performance.vmax_mps.value * 3.6 if performance.vmax_mps else None,
        "report": str(report), "jsbsim": str(jsbsim), "flightgear_launcher": str(launcher),
        "warnings": performance.warnings,
    }
    controller_launcher = output / "flightgear" / "launch_with_controller.sh"
    if controller_launcher.exists():
        summary["flight_controller_launcher"] = str(controller_launcher)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
