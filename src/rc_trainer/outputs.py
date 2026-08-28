from __future__ import annotations

import csv
import json
import math
import os
import stat
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh

from .aero import AeroPolar, atmospheric_metrics
from .controls import ControlDerivatives
from .models import GeometryComponent, PerformanceResult


def write_speed_sweep(result: PerformanceResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["velocity_mps", "required_CL", "alpha_deg", "CD", "drag_N", "thrust_N", "excess_thrust_N"])
        for p in result.sweep:
            writer.writerow([f"{p.velocity_mps:.7f}", f"{p.required_cl:.7f}", f"{p.alpha_deg:.7f}", f"{p.cd:.7f}", f"{p.drag_n:.7f}", f"{p.thrust_n:.7f}", f"{p.excess_thrust_n:.7f}"])


def write_performance_plots(result: PerformanceResult, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if not result.sweep:
        return
    v = [p.velocity_mps for p in result.sweep]
    thrust = [p.thrust_n for p in result.sweep]
    drag = [p.drag_n for p in result.sweep]
    excess = [p.excess_thrust_n for p in result.sweep]
    cl = [p.required_cl for p in result.sweep]
    alpha = [p.alpha_deg for p in result.sweep]

    def single(y, label, title, filename, zero=False):
        fig, ax = plt.subplots(figsize=(8, 5)); ax.plot(v, y, linewidth=2, label=label)
        if zero: ax.axhline(0, color="black", linewidth=.8)
        if result.vmax_mps: ax.axvline(result.vmax_mps.value, color="tab:red", linestyle="--", label=f"Vmax {result.vmax_mps.value:.2f} m/s")
        ax.set(xlabel="Airspeed (m/s)", ylabel=label, title=title); ax.grid(True, alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(directory / filename, dpi=150); plt.close(fig)

    single(thrust, "Thrust (N)", "Available thrust vs airspeed", "thrust_vs_airspeed.png")
    single(drag, "Drag (N)", "Aircraft drag vs airspeed", "drag_vs_airspeed.png")
    fig, ax = plt.subplots(figsize=(8, 5)); ax.plot(v, thrust, label="Available thrust", linewidth=2); ax.plot(v, drag, label="Aircraft drag", linewidth=2)
    if result.equilibrium:
        e = result.equilibrium; ax.plot(e.velocity_mps, e.thrust_n, "o", color="tab:red", label=f"Equilibrium Vmax {e.velocity_mps:.2f} m/s")
    ax.set(xlabel="Airspeed (m/s)", ylabel="Force (N)", title="Thrust and drag equilibrium"); ax.grid(True, alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(directory / "thrust_drag_intersection.png", dpi=150); plt.close(fig)
    single(excess, "Excess thrust (N)", "Excess thrust vs airspeed", "excess_thrust_vs_airspeed.png", True)
    single(cl, "Required CL", "Required lift coefficient vs airspeed", "required_cl_vs_airspeed.png")
    single(alpha, "Required AoA (deg)", "Required angle of attack vs airspeed", "required_aoa_vs_airspeed.png")


def _add_polar_force(axis: ET.Element, name: str, polar: AeroPolar, field: str, moment_arm: str | None = None, offset: float = 0.0) -> None:
    fn = ET.SubElement(axis, "function", name=name)
    product = ET.SubElement(fn, "product")
    ET.SubElement(product, "property").text = "aero/qbar-psf"
    ET.SubElement(product, "property").text = "metrics/Sw-sqft"
    if moment_arm:
        ET.SubElement(product, "property").text = moment_arm
    table = ET.SubElement(product, "table")
    ET.SubElement(table, "independentVar", lookup="row").text = "aero/alpha-rad"
    data = ET.SubElement(table, "tableData")
    values = [v - offset for v in {"CL": polar.cl_values, "CD": polar.cd_values, "Cm": polar.cm_values}[field]]
    points = list(zip(polar.alpha, values))
    if field == "CL":
        points = [(-90.0, 0.0), (-60.0, -0.8), (-30.0, -0.9), (-15.0, -0.1)] + points
        if points[-1][0] < 90:
            points += [(45.0, 0.8), (60.0, 0.5), (90.0, 0.0)]
    elif field == "CD":
        points = [(-90.0, 1.8), (-60.0, 1.4), (-30.0, 0.7), (-15.0, 0.25)] + points
        if points[-1][0] < 90:
            points += [(45.0, 1.0), (60.0, 1.5), (90.0, 1.8)]
    elif field == "Cm":
        # A single-sided AoA sweep cannot supply a safe post-stall moment
        # envelope. Use at least a trainer-class stable slope and saturate it.
        delta = min(4.0, polar.alpha_bounds[1], -polar.alpha_bounds[0])
        local_slope = ((polar.coefficients(delta)[2] - polar.coefficients(-delta)[2]) /
                       math.radians(2 * delta)) if delta > 0 else -1.0
        stable_slope = min(local_slope, -1.0)
        cm = lambda degrees: max(-0.8, min(0.8, stable_slope * math.radians(degrees)))
        points = [(a, cm(a)) for a in (-90.0, -60.0, -30.0, -15.0, 0.0, 15.0, 30.0, 60.0, 90.0)]
    points = sorted({float(a): float(v) for a, v in points}.items())
    data.text = "\n" + "\n".join(f"{math.radians(a):.9f} {v:.9f}" for a, v in points) + "\n"


def _add_control_force(axis: ET.Element, name: str, command: str, control_cfg: dict, derivative: float, moment_arm: str | None = None, quadratic: bool = False) -> None:
    if abs(derivative) < 1e-14:
        return
    fn = ET.SubElement(axis, "function", name=name)
    product = ET.SubElement(fn, "product")
    ET.SubElement(product, "property").text = "aero/qbar-psf"
    ET.SubElement(product, "property").text = "metrics/Sw-sqft"
    if moment_arm:
        ET.SubElement(product, "property").text = moment_arm
    ET.SubElement(product, "value").text = f"{derivative:.12g}"
    deflection = ET.SubElement(product, "table")
    ET.SubElement(deflection, "independentVar", lookup="row").text = command
    neg = math.radians(float(control_cfg["max_negative_deg"]))
    pos = math.radians(float(control_cfg["max_positive_deg"]))
    ET.SubElement(deflection, "tableData").text = f"\n-1 {neg:.12g}\n0 0\n1 {pos:.12g}\n"
    if quadratic:
        deflection2 = ET.SubElement(product, "table")
        ET.SubElement(deflection2, "independentVar", lookup="row").text = command
        ET.SubElement(deflection2, "tableData").text = f"\n-1 {neg:.12g}\n0 0\n1 {pos:.12g}\n"


def _add_stability_force(axis: ET.Element, name: str, derivative: float, state_property: str, moment_arm: str | None = None) -> None:
    fn = ET.SubElement(axis, "function", name=name); product = ET.SubElement(fn, "product")
    for prop in ("aero/qbar-psf", "metrics/Sw-sqft"):
        ET.SubElement(product, "property").text = prop
    if moment_arm: ET.SubElement(product, "property").text = moment_arm
    ET.SubElement(product, "value").text = f"{derivative:.12g}"
    ET.SubElement(product, "property").text = state_property


def _add_rate_damping_moment(
    axis: ET.Element, name: str, derivative: float, rate_property: str, reference_length: str
) -> None:
    """Add a moment using the nondimensional body rate rate*length/(2*V)."""
    fn = ET.SubElement(axis, "function", name=name)
    product = ET.SubElement(fn, "product")
    for prop in ("aero/qbar-psf", "metrics/Sw-sqft", reference_length):
        ET.SubElement(product, "property").text = prop
    ET.SubElement(product, "value").text = f"{derivative:.12g}"
    rate = ET.SubElement(product, "quotient")
    numerator = ET.SubElement(rate, "product")
    ET.SubElement(numerator, "property").text = rate_property
    ET.SubElement(numerator, "property").text = reference_length
    denominator = ET.SubElement(rate, "product")
    ET.SubElement(denominator, "value").text = "2"
    safe_speed = ET.SubElement(denominator, "max")
    ET.SubElement(safe_speed, "value").text = "1"
    ET.SubElement(safe_speed, "property").text = "velocities/vtrue-fps"


def generate_jsbsim(cfg: dict, polar: AeroPolar, controls: list[ControlDerivatives], stability: dict, performance: PerformanceResult, path: Path) -> None:
    name = str(cfg["aircraft"]["name"])
    ref = cfg["reference"]; mass_kg = float(cfg["mass"]["total_kg"]); cg = cfg.get("cg_m", {})
    kg_slug = 0.0685217659; m_ft = 3.280839895; m2_ft2 = 10.763910417
    root = ET.Element("fdm_config", name=name, version="2.0", release="ALPHA")
    ET.SubElement(root, "fileheader")
    metrics = ET.SubElement(root, "metrics")
    for tag, value, unit in (("wingarea", float(ref["area_m2"])*m2_ft2, "FT2"), ("wingspan", float(ref["span_m"])*m_ft, "FT"), ("chord", float(ref["chord_m"])*m_ft, "FT")):
        ET.SubElement(metrics, tag, unit=unit).text = f"{value:.8f}"
    for tag in ("aerorp", "eyepoint", "vrp"):
        loc = ET.SubElement(metrics, "location", name=tag, unit="M")
        for axis in ("x", "y", "z"): ET.SubElement(loc, axis).text = str(cg.get(axis, 0.0))
    mb = ET.SubElement(root, "mass_balance")
    inertia = cfg.get("mass", {}).get("inertia_kg_m2", {})
    # Conservative box/ellipsoid approximation when not explicitly supplied.
    defaults = {"ixx": mass_kg*(float(ref["span_m"])**2 + float(ref["chord_m"])**2)/12,
                "iyy": mass_kg*(float(ref["chord_m"])**2 + .12**2)/12,
                "izz": mass_kg*(float(ref["span_m"])**2 + .12**2)/12, "ixy": 0, "ixz": 0, "iyz": 0}
    for key in defaults: ET.SubElement(mb, key, unit="KG*M2").text = str(float(inertia.get(key, defaults[key])))
    ET.SubElement(mb, "emptywt", unit="KG").text = str(mass_kg)
    loc = ET.SubElement(mb, "location", name="CG", unit="M")
    for axis in ("x", "y", "z"): ET.SubElement(loc, axis).text = str(cg.get(axis, 0.0))
    ground = ET.SubElement(root, "ground_reactions")
    gear = cfg.get("landing_gear", {})
    # Size the suspension for roughly 15 mm static sag, shared by three wheels.
    # JSBSim's native coefficients are lbf/ft and lbf/(ft*s).
    newton_per_m_per_lbf_per_ft = 14.59390294
    spring_lbf_ft = mass_kg * 9.80665 / (0.015 * 3 * newton_per_m_per_lbf_per_ft)
    sprung_mass_per_wheel = mass_kg / 3
    spring_n_m = spring_lbf_ft * newton_per_m_per_lbf_per_ft
    damping_lbf_ft_s = 0.8 * 2 * (spring_n_m * sprung_mass_per_wheel) ** 0.5 / newton_per_m_per_lbf_per_ft
    for gear_name, xyz in (("LEFT_MAIN", gear.get("left_main_m", {"x":0,"y":-.3,"z":-.15})), ("RIGHT_MAIN", gear.get("right_main_m", {"x":0,"y":.3,"z":-.15})), ("NOSE", gear.get("nose_m", {"x":-.35,"y":0,"z":-.12}))):
        contact = ET.SubElement(ground, "contact", type="BOGEY", name=gear_name); l = ET.SubElement(contact, "location", unit="M")
        for axis in ("x","y","z"): ET.SubElement(l, axis).text = str(xyz.get(axis,0));
        for tag,val in (("static_friction",.8),("dynamic_friction",.5),("rolling_friction",.02)): ET.SubElement(contact,tag).text=str(val)
        ET.SubElement(contact, "spring_coeff", unit="LBS/FT").text = f"{spring_lbf_ft:.6g}"
        ET.SubElement(contact, "damping_coeff", unit="LBS/FT/SEC").text = f"{damping_lbf_ft_s:.6g}"
        ET.SubElement(contact, "max_steer", unit="DEG").text = "25" if gear_name == "NOSE" else "0"
        ET.SubElement(contact, "brake_group").text = {"LEFT_MAIN": "LEFT", "RIGHT_MAIN": "RIGHT", "NOSE": "NONE"}[gear_name]
        ET.SubElement(contact, "retractable").text = "0"
    fcs = ET.SubElement(root, "flight_control", name="RC controls")
    ET.SubElement(fcs, "property", value="0.0").text = "fcs/throttle-cmd-norm"
    for surface, command, gain in (("throttle","fcs/throttle-cmd-norm",1),("elevator","fcs/elevator-cmd-norm",1),("left-aileron","fcs/aileron-cmd-norm",1),("right-aileron","fcs/aileron-cmd-norm",-1),("rudder","fcs/rudder-cmd-norm",1)):
        ch = ET.SubElement(fcs,"channel",name=surface); component=ET.SubElement(ch,"pure_gain",name=f"fcs/{surface}-cmd"); ET.SubElement(component,"input").text=command; ET.SubElement(component,"gain").text=str(gain); clip=ET.SubElement(component,"clipto"); ET.SubElement(clip,"min").text="0" if surface == "throttle" else "-1"; ET.SubElement(clip,"max").text="1"
    aero = ET.SubElement(root, "aerodynamics")
    axes = {name: ET.SubElement(aero, "axis", name=name) for name in ("LIFT", "DRAG", "SIDE", "ROLL", "PITCH", "YAW")}
    _add_polar_force(axes["LIFT"], "aero/force/lift-base", polar, "CL")
    _add_polar_force(axes["DRAG"], "aero/force/drag-base", polar, "CD")
    cm_trim = polar.coefficients(0.0)[2] if polar.alpha_bounds[0] <= 0 <= polar.alpha_bounds[1] else polar.cm_values[0]
    _add_polar_force(axes["PITCH"], "aero/moment/pitch-base", polar, "Cm", "metrics/cbarw-ft", cm_trim)
    # FlightGear 2024.1's bundled JSBSim predates the electric motor model.
    # Apply the calculated propeller thrust curve directly as negative drag,
    # avoiding a numerically unstable piston-engine stand-in.
    thrust = ET.SubElement(axes["DRAG"], "function", name="propulsion/electric-thrust-lbs")
    thrust_product = ET.SubElement(thrust, "product")
    ET.SubElement(thrust_product, "value").text = f"{-performance.static_thrust_n.value / 4.4482216152605:.12g}"
    ET.SubElement(thrust_product, "property").text = "fcs/throttle-cmd"
    thrust_table = ET.SubElement(thrust_product, "table")
    ET.SubElement(thrust_table, "independentVar", lookup="row").text = "velocities/vtrue-fps"
    zero_fps = max(1.0, performance.zero_thrust_speed_mps.value * m_ft)
    exponent = float(cfg["propulsion"].get("thrust_curve_exponent", 1.5))
    thrust_rows = []
    for index in range(11):
        fraction = index / 10
        thrust_rows.append(f"{zero_fps * fraction:.9g} {max(0.0, 1.0 - fraction ** exponent):.9g}")
    thrust_rows.append(f"{zero_fps * 2:.9g} 0")
    ET.SubElement(thrust_table, "tableData").text = "\n" + "\n".join(thrust_rows) + "\n"
    command_for = {"elevator":"fcs/elevator-cmd", "aileron":None, "rudder":"fcs/rudder-cmd"}
    for d in controls:
        command = command_for[d.control_type] or f"fcs/{d.name.replace('_','-')}-cmd"
        control_cfg = cfg["controls"][d.name]
        _add_control_force(axes["LIFT"], f"aero/control/{d.name}/lift", command, control_cfg, d.dcl)
        _add_control_force(axes["DRAG"], f"aero/control/{d.name}/drag", command, control_cfg, d.dcd_quadratic, quadratic=True)
        _add_control_force(axes["SIDE"], f"aero/control/{d.name}/side", command, control_cfg, d.dcy)
        _add_control_force(axes["ROLL"], f"aero/control/{d.name}/roll", command, control_cfg, d.dcl_roll, "metrics/bw-ft")
        _add_control_force(axes["PITCH"], f"aero/control/{d.name}/pitch", command, control_cfg, d.dcm, "metrics/cbarw-ft")
        _add_control_force(axes["YAW"], f"aero/control/{d.name}/yaw", command, control_cfg, d.dcn, "metrics/bw-ft")
    _add_stability_force(axes["SIDE"], "aero/stability/CY_beta", stability["CY_beta"][0], "aero/beta-rad")
    _add_stability_force(axes["ROLL"], "aero/stability/Cl_beta", stability["Cl_beta"][0], "aero/beta-rad", "metrics/bw-ft")
    _add_stability_force(axes["YAW"], "aero/stability/Cn_beta", stability["Cn_beta"][0], "aero/beta-rad", "metrics/bw-ft")
    _add_rate_damping_moment(axes["ROLL"], "aero/stability/Cl_p", stability["Cl_p"][0], "velocities/p-aero-rad_sec", "metrics/bw-ft")
    _add_rate_damping_moment(axes["PITCH"], "aero/stability/Cm_q", stability["Cm_q"][0], "velocities/q-aero-rad_sec", "metrics/cbarw-ft")
    _add_rate_damping_moment(axes["YAW"], "aero/stability/Cn_r", stability["Cn_r"][0], "velocities/r-aero-rad_sec", "metrics/bw-ft")
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root); ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    engine_dir = path.parent / "Engines"
    engine_dir.mkdir(exist_ok=True)
    for obsolete in ("electric_rc.xml", "propeller_rc.xml"):
        stale = engine_dir / obsolete
        if stale.exists():
            stale.unlink()


def _write_ac3d(model_path: Path, target: Path, cfg: dict | None = None) -> dict[str, dict]:
    """Write the CFD surface as named AC3D objects, including movable controls."""
    mesh = trimesh.load_mesh(model_path, force="mesh", process=False)
    groups: dict[str, np.ndarray] = {}
    pivots: dict[str, dict] = {}
    if cfg and cfg.get("controls") and cfg.get("reference"):
        centers = mesh.triangles_center
        normals = mesh.face_normals
        span = float(cfg["reference"]["span_m"])
        chord = float(cfg["reference"]["chord_m"])
        # Identify the outer wing first, then use its chord bounds to locate
        # trailing-edge ailerons. Tail controls are separated by face normal.
        outer_wing = np.abs(centers[:, 1]) > 0.20 * span
        outer_wing &= centers[:, 0] > mesh.bounds[0, 0] + 0.20 * mesh.extents[0]
        if np.any(outer_wing):
            wing_x_min = float(np.min(centers[outer_wing, 0]))
            wing_x_max = float(np.max(centers[outer_wing, 0]))
            aileron_hinge = wing_x_min + 0.48 * (wing_x_max - wing_x_min)
            ailerons = outer_wing & (centers[:, 0] <= aileron_hinge)
            ailerons &= np.abs(centers[:, 1]) > 0.38 * (span / 2.0)
            groups["left_aileron"] = ailerons & (centers[:, 1] < 0)
            groups["right_aileron"] = ailerons & (centers[:, 1] > 0)
            tail = centers[:, 0] < wing_x_min - max(0.02, 0.08 * chord)
            groups["elevator"] = tail & (np.abs(normals[:, 2]) > 0.45)
            groups["elevator"] &= np.abs(centers[:, 1]) > 0.015 * span
            groups["rudder"] = tail & (np.abs(normals[:, 1]) > 0.45)
            groups["rudder"] &= np.abs(centers[:, 1]) < 0.06 * span
            groups["rudder"] &= centers[:, 2] > mesh.bounds[0, 2] + 0.10 * mesh.extents[2]

    # Ensure every face belongs to at most one moving object.
    claimed = np.zeros(len(mesh.faces), dtype=bool)
    for key in ("rudder", "elevator", "left_aileron", "right_aileron"):
        mask = groups.get(key, np.zeros(len(mesh.faces), dtype=bool)) & ~claimed
        if int(np.count_nonzero(mask)) < 8:
            groups.pop(key, None)
            continue
        groups[key] = mask
        claimed |= mask
        vertices = mesh.vertices[np.unique(mesh.faces[mask])]
        hinge_x = float(np.max(vertices[:, 0]))
        pivots[key] = {
            "center": (-hinge_x, float(np.mean(vertices[:, 2])), float(np.mean(vertices[:, 1]))),
            "axis": (0, 1, 0) if key == "rudder" else (0, 0, 1),
        }

    face_groups: list[tuple[str, np.ndarray, int]] = [("aircraft", ~claimed, 0)]
    face_groups.extend((name, groups[name], 1) for name in pivots)
    lines = [
        "AC3Db",
        'MATERIAL "aircraft" rgb 0.72 0.72 0.76 amb 0.20 0.20 0.20 emis 0 0 0 spec 0.25 0.25 0.25 shi 32 trans 0',
        'MATERIAL "control-surfaces" rgb 0.95 0.28 0.08 amb 0.25 0.08 0.02 emis 0 0 0 spec 0.35 0.35 0.35 shi 48 trans 0',
        "OBJECT world", f"kids {len(face_groups)}",
    ]
    for object_name, face_mask, material in face_groups:
        faces = mesh.faces[face_mask]
        used, inverse = np.unique(faces, return_inverse=True)
        local_faces = inverse.reshape((-1, 3))
        lines.extend(("OBJECT poly", f'name "{object_name}"', "loc 0 0 0", f"numvert {len(used)}"))
        # Geometry uses engineering axes (x forward, y right/span, z up).
        # FlightGear's AC3D aircraft convention is x aft, y up, z right.
        lines.extend(f"{-x:.9g} {z:.9g} {y:.9g}" for x, y, z in mesh.vertices[used])
        lines.append(f"numsurf {len(local_faces)}")
        for face in local_faces:
            lines.extend(("SURF 0x30", f"mat {material}", "refs 3"))
            lines.extend(f"{int(index)} 0 0" for index in face)
        lines.append("kids 0")
    target.write_text("\n".join(lines) + "\n")
    return pivots


def _write_flightgear_model(target: Path, ac_name: str, pivots: dict[str, dict], cfg: dict) -> None:
    properties = {
        "left_aileron": "/fdm/jsbsim/fcs/left-aileron-cmd",
        "right_aileron": "/fdm/jsbsim/fcs/right-aileron-cmd",
        "elevator": "/fdm/jsbsim/fcs/elevator-cmd",
        "rudder": "/fdm/jsbsim/fcs/rudder-cmd",
    }
    config_names = {"left_aileron": "left_aileron", "right_aileron": "right_aileron", "elevator": "elevator", "rudder": "rudder"}
    root = ET.Element("PropertyList")
    ET.SubElement(root, "path").text = ac_name
    for name, pivot in pivots.items():
        animation = ET.SubElement(root, "animation")
        ET.SubElement(animation, "type").text = "rotate"
        ET.SubElement(animation, "object-name").text = name
        ET.SubElement(animation, "property").text = properties[name]
        control = cfg["controls"].get(config_names[name], {})
        factor = max(abs(float(control.get("max_negative_deg", -20))), abs(float(control.get("max_positive_deg", 20))))
        ET.SubElement(animation, "factor").text = f"{factor:.6g}"
        center = ET.SubElement(animation, "center")
        for axis_name, value in zip(("x-m", "y-m", "z-m"), pivot["center"]):
            ET.SubElement(center, axis_name).text = f"{value:.9g}"
        axis = ET.SubElement(animation, "axis")
        for axis_name, value in zip(("x", "y", "z"), pivot["axis"]):
            ET.SubElement(axis, axis_name).text = str(value)
    ET.indent(root)
    ET.ElementTree(root).write(target, encoding="utf-8", xml_declaration=True)


def generate_flightgear(cfg: dict, jsbsim_path: Path, directory: Path, model_path: Path | None = None) -> Path:
    name = str(cfg["aircraft"]["name"]); directory.mkdir(parents=True, exist_ok=True)
    initial_throttle = float(cfg.get("flightgear", {}).get("initial_throttle", 0.0))
    controller_cfg = cfg.get("flight_controller", {})
    controller_available = bool(controller_cfg.get("enabled", False))
    max_setpoint_deg = float(controller_cfg.get("max_setpoint_deg", 30.0))
    aircraft_dir = directory / name; aircraft_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in ("aircraft.obj",):
        stale = aircraft_dir / stale_name
        if stale.exists():
            stale.unlink()
    target = aircraft_dir / f"{name}.xml"; target.write_bytes(jsbsim_path.read_bytes())
    model_name = ""
    if model_path and model_path.exists():
        ac_name = "aircraft.ac"
        pivots = _write_ac3d(model_path, aircraft_dir / ac_name, cfg)
        model_name = "aircraft-model.xml"
        _write_flightgear_model(aircraft_dir / model_name, ac_name, pivots, cfg)
    engine_src = jsbsim_path.parent / "Engines"; engine_dst = aircraft_dir / "Engines"; engine_dst.mkdir(exist_ok=True)
    for p in engine_src.glob("*.xml"): (engine_dst / p.name).write_bytes(p.read_bytes())
    set_xml = f'''<?xml version="1.0"?>
<PropertyList>
  <sim>
    <description>{name} generated RC aircraft</description><author>RC Trainer Generator</author><minimum-fg-version>2024.1</minimum-fg-version><flight-model>jsb</flight-model><aero>{name}</aero><model><path>{model_name}</path></model>
    <rc-trainer><initial-throttle type="double">{initial_throttle:.6g}</initial-throttle></rc-trainer>
    <rc-trainer><controller><enabled type="bool">false</enabled><max-setpoint-deg type="double">{max_setpoint_deg:.6g}</max-setpoint-deg><roll-setpoint-deg type="double">0</roll-setpoint-deg><pitch-setpoint-deg type="double">0</pitch-setpoint-deg><roll-output type="double">0</roll-output><pitch-output type="double">0</pitch-output></controller></rc-trainer>
    <current-view><view-number type="int">2</view-number></current-view>
    <view n="2"><config><y-offset-m type="double">1.5</y-offset-m><z-offset-m type="double">-7.0</z-offset-m></config></view>
  </sim>
  <input><keyboard include="{name}-keyboard.xml"/></input>
  <nasal><rc_trainer><file>{name}.nas</file></rc_trainer></nasal>
  <help><title>{name} controls</title><key><name>Arrow keys / mouse</name><desc>Elevator and aileron</desc></key><key><name>A / D</name><desc>Roll left / right</desc></key><key><name>Q / E</name><desc>Rudder left / right</desc></key><key><name>W / S</name><desc>Throttle up / down</desc></key></help>
</PropertyList>\n'''
    (aircraft_dir / f"{name}-set.xml").write_text(set_xml)
    keyboard_xml = '''<?xml version="1.0"?>
<PropertyList>
  <key n="119"><name>w</name><desc>Increase throttle</desc><repeatable type="bool">true</repeatable><binding><command>nasal</command><script>rc_trainer.adjust_throttle(0.10)</script></binding></key>
  <key n="115"><name>s</name><desc>Decrease throttle</desc><repeatable type="bool">true</repeatable><binding><command>nasal</command><script>rc_trainer.adjust_throttle(-0.10)</script></binding></key>
  <key n="97"><name>a</name><desc>Roll left</desc><binding><command>nasal</command><script>rc_trainer.set_aileron(-0.65)</script></binding><mod-up><binding><command>nasal</command><script>rc_trainer.set_aileron(0.0)</script></binding></mod-up></key>
  <key n="100"><name>d</name><desc>Roll right</desc><binding><command>nasal</command><script>rc_trainer.set_aileron(0.65)</script></binding><mod-up><binding><command>nasal</command><script>rc_trainer.set_aileron(0.0)</script></binding></mod-up></key>
  <key n="113"><name>q</name><desc>Rudder left</desc><binding><command>nasal</command><script>rc_trainer.set_rudder(-0.65)</script></binding><mod-up><binding><command>nasal</command><script>rc_trainer.set_rudder(0.0)</script></binding></mod-up></key>
  <key n="101"><name>e</name><desc>Rudder right</desc><binding><command>nasal</command><script>rc_trainer.set_rudder(0.65)</script></binding><mod-up><binding><command>nasal</command><script>rc_trainer.set_rudder(0.0)</script></binding></mod-up></key>
  <key n="356"><name>Left</name><desc>Hold roll left</desc><binding><command>nasal</command><script>rc_trainer.set_aileron(-0.65)</script></binding><mod-up><binding><command>nasal</command><script>rc_trainer.set_aileron(0.0)</script></binding></mod-up></key>
  <key n="357"><name>Up</name><desc>Hold nose down</desc><binding><command>nasal</command><script>rc_trainer.set_elevator(0.55)</script></binding><mod-up><binding><command>nasal</command><script>rc_trainer.set_elevator(0.0)</script></binding></mod-up></key>
  <key n="358"><name>Right</name><desc>Hold roll right</desc><binding><command>nasal</command><script>rc_trainer.set_aileron(0.65)</script></binding><mod-up><binding><command>nasal</command><script>rc_trainer.set_aileron(0.0)</script></binding></mod-up></key>
  <key n="359"><name>Down</name><desc>Hold nose up</desc><binding><command>nasal</command><script>rc_trainer.set_elevator(-0.55)</script></binding><mod-up><binding><command>nasal</command><script>rc_trainer.set_elevator(0.0)</script></binding></mod-up></key>
</PropertyList>
'''
    (aircraft_dir / f"{name}-keyboard.xml").write_text(keyboard_xml)
    startup_nasal = '''# Drive the compatible electric-thrust force directly.
var set_throttle = func(value) {
    value = math.max(0.0, math.min(1.0, value));
    setprop("/controls/engines/engine[0]/throttle", value);
    setprop("/fdm/jsbsim/fcs/throttle-cmd-norm", value);
}

var adjust_throttle = func(delta) {
    var value = getprop("/fdm/jsbsim/fcs/throttle-cmd-norm");
    if (value == nil) value = 0.0;
    set_throttle(value + delta);
}

var set_aileron = func(value) {
    setprop("/controls/flight/aileron", value);
    if (getprop("/sim/rc-trainer/controller/enabled")) {
        var maximum = getprop("/sim/rc-trainer/controller/max-setpoint-deg");
        setprop("/sim/rc-trainer/controller/roll-setpoint-deg", value * maximum);
    } else {
        setprop("/fdm/jsbsim/fcs/aileron-cmd-norm", value);
    }
}

var set_elevator = func(value) {
    setprop("/controls/flight/elevator", value);
    if (getprop("/sim/rc-trainer/controller/enabled")) {
        var maximum = getprop("/sim/rc-trainer/controller/max-setpoint-deg");
        setprop("/sim/rc-trainer/controller/pitch-setpoint-deg", -value * maximum);
    } else {
        setprop("/fdm/jsbsim/fcs/elevator-cmd-norm", value);
    }
}

var set_rudder = func(value) {
    setprop("/controls/flight/rudder", value);
    setprop("/fdm/jsbsim/fcs/rudder-cmd-norm", value);
}

setlistener("/sim/signals/fdm-initialized", func {
    var initialize_throttle = func(remaining) {
        var initial = getprop("/sim/rc-trainer/initial-throttle");
        if (initial == nil) initial = 0.0;
        set_throttle(initial);
        if (remaining > 0) settimer(func { initialize_throttle(remaining - 1); }, 0.1);
    }
    initialize_throttle(20);
    settimer(func { view.setView(2); }, 0.5);
    print("RC Trainer: electric thrust ready; initial throttle=" ~ getprop("/sim/rc-trainer/initial-throttle"));
});
'''
    (aircraft_dir / f"{name}.nas").write_text(startup_nasal)
    launcher = directory / "launch_flightgear.sh"
    launcher.write_text(f'''#!/bin/zsh
set -eu
FG_BIN="${{FG_BIN:-/Applications/FlightGear.app/Contents/MacOS/FlightGear}}"
RC_INITIAL_THROTTLE="${{RC_INITIAL_THROTTLE:-{initial_throttle:.6g}}}"
exec "$FG_BIN" --fg-aircraft="${{0:A:h}}" --aircraft={name} --fdm=jsb --timeofday=noon --airport=BIKF --runway=02 --on-ground --vc=0 --disable-terrasync "--prop:/sim/rc-trainer/initial-throttle=$RC_INITIAL_THROTTLE" "$@"
''')
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    controller_launcher = directory / "launch_with_controller.sh"
    if controller_available:
        source_dir = Path(str(controller_cfg["source_dir"])).expanduser()
        if not source_dir.is_absolute():
            source_dir = Path(cfg["_config_dir"]) / source_dir
        source_dir = source_dir.resolve()
        if not (source_dir / "Core" / "Src" / "pid.c").exists():
            raise ValueError(f"AutomatonAero source directory is invalid: {source_dir}")
        manifest = {
            "type": "automaton_aero", "source_dir": str(source_dir),
            "build_dir": str((directory / ".controller-build").resolve()),
            "loop_hz": float(controller_cfg.get("loop_hz", 100.0)),
            "roll_output_sign": float(controller_cfg.get("roll_output_sign", 1.0)),
            "pitch_output_sign": float(controller_cfg.get("pitch_output_sign", -1.0)),
            "max_setpoint_deg": max_setpoint_deg,
        }
        manifest_path = directory / "controller_config.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        controller_launcher.write_text(f'''#!/bin/zsh
set -eu
SCRIPT_DIR="${{0:A:h}}"
PYTHON_BIN="${{PYTHON_BIN:-{sys.executable}}}"
CONTROLLER_PORT="${{CONTROLLER_PORT:-5501}}"
"$SCRIPT_DIR/launch_flightgear.sh" "--telnet=$CONTROLLER_PORT" "--prop:/sim/rc-trainer/controller/enabled=true" "$@" &
fg_pid=$!
cleanup() {{
  kill "$fg_pid" 2>/dev/null || true
  wait "$fg_pid" 2>/dev/null || true
}}
trap cleanup EXIT INT TERM
"$PYTHON_BIN" -m rc_trainer.automaton "$SCRIPT_DIR/controller_config.json" --port "$CONTROLLER_PORT"
''')
        controller_launcher.chmod(controller_launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    elif controller_launcher.exists():
        controller_launcher.unlink()
    return launcher


def write_report(cfg: dict, polar: AeroPolar, controls: list[ControlDerivatives], stability: dict, performance: PerformanceResult, path: Path, geometry: list[GeometryComponent] | None = None, geometry_notes: list[str] | None = None) -> None:
    mass=float(cfg["mass"]["total_kg"]); ref=cfg["reference"]; area=float(ref["area_m2"]); span=float(ref["span_m"]); chord=float(ref["chord_m"]); re,mach=atmospheric_metrics(cfg)
    source_aero = "USER PROVIDED" if cfg["aero"]["mode"] == "USER_TABLE" else "CFD DERIVED"
    reference_source = ref.get("_source", "USER PROVIDED")
    inertia = cfg["mass"].get("inertia_kg_m2")
    inertia_source = cfg["mass"].get("_inertia_source", "ANALYTICALLY ESTIMATED from reference dimensions")
    lines = [f"AIRCRAFT ENGINEERING REPORT — {cfg['aircraft']['name']}", "="*72, "", "CLASSIFIED AIRCRAFT VALUES", f"mass: {mass:.6g} kg [USER PROVIDED]", f"reference area: {area:.6g} m^2 [{reference_source}]", f"span: {span:.6g} m [{reference_source}]", f"chord: {chord:.6g} m [{reference_source}]", f"wing loading: {mass*9.80665/area:.6g} N/m^2 [CALCULATED]", f"aspect ratio: {span*span/area:.6g} [CALCULATED]", f"Reynolds number: {re:.6g} [CALCULATED from user/environment inputs]", f"Mach number: {mach:.6g} [CALCULATED]", f"accepted aerodynamic polar: {len(polar.points)} points [{source_aero}]", f"CG: {cfg.get('cg_m', {'x':0,'y':0,'z':0})} [USER PROVIDED]", f"inertia tensor: {inertia if inertia else 'generated box approximation in JSBSim'} [{inertia_source}]", "", "PROPULSION / PERFORMANCE", f"result status: {performance.status}", f"propeller designation: {performance.prop_designation} [USER PROVIDED]", f"propeller diameter: {performance.diameter_m:.6g} m [CALCULATED]", f"propeller pitch: {performance.pitch_m:.6g} m/rev [CALCULATED]", f"loaded RPM: {performance.rpm.value:.6g} [{performance.rpm.source}]", f"static thrust: {performance.static_thrust_n.value:.6g} N [{performance.static_thrust_n.source}]", f"ideal pitch speed: {performance.ideal_pitch_speed_mps.value:.6g} m/s [{performance.ideal_pitch_speed_mps.source}]", f"estimated zero-thrust speed: {performance.zero_thrust_speed_mps.value:.6g} m/s [{performance.zero_thrust_speed_mps.source}]", f"max electrical power: {performance.electrical_power_w.value:.6g} W [{performance.electrical_power_w.source}]" if performance.electrical_power_w else "max electrical power: NOT SUPPLIED", f"estimated shaft power: {performance.shaft_power_w.value:.6g} W [{performance.shaft_power_w.source}]" if performance.shaft_power_w else "estimated shaft power: NOT AVAILABLE", f"stall speed: {performance.stall_speed_mps.value:.6g} m/s, {performance.stall_speed_mps.value*3.6:.6g} km/h [{performance.stall_speed_mps.source}]", f"takeoff speed estimate (1.2 Vstall): {performance.stall_speed_mps.value*1.2:.6g} m/s [ANALYTICALLY ESTIMATED]", f"thrust-to-weight: {performance.static_thrust_n.value/(mass*9.80665):.6g} [CALCULATED]"]
    motor=cfg["propulsion"].get("motor", {}); lines += [f"motor KV: {motor.get('kv_rpm_per_v', cfg['propulsion'].get('kv_rpm_per_v', 'NOT SUPPLIED'))} rpm/V [USER PROVIDED]", f"loaded battery voltage: {motor.get('battery_voltage_loaded_v', cfg['propulsion'].get('battery_voltage_loaded_v', 'NOT SUPPLIED'))} V [USER PROVIDED]"]
    if performance.equilibrium:
        e=performance.equilibrium; lines += [f"equilibrium maximum level-flight speed: {e.velocity_mps:.6g} m/s, {e.velocity_mps*3.6:.6g} km/h [CALCULATED]", f"propeller thrust at maximum speed: {e.thrust_n:.6g} N [ESTIMATED]", f"aircraft drag at maximum speed: {e.drag_n:.6g} N [CALCULATED]", f"required CL at maximum speed: {e.required_cl:.6g} [CALCULATED]", f"required AoA at maximum speed: {e.alpha_deg:.6g} deg [{e.alpha_source}]", f"CD at maximum speed: {e.cd:.6g} [INTERPOLATED]"]
    elif performance.vmax_mps:
        lines.append(f"estimated maximum level-flight speed: {performance.vmax_mps.value:.6g} m/s, {performance.vmax_mps.value*3.6:.6g} km/h [{performance.vmax_mps.source}]")
    else: lines.append("equilibrium maximum level-flight speed: NO VALID SPEED")
    lines += ["", "CONTROLS"]
    for d in controls:
        c=cfg["controls"][d.name]; lines += [f"{d.name}: type={d.control_type}; area={c['area_m2']} m^2; lever={c['lever_arm_m']}; limits={c['max_negative_deg']}..{c['max_positive_deg']} deg [USER PROVIDED]", f"  effectiveness={d.effectiveness_per_rad:.6g}/rad [{d.effectiveness_source}]; dCL/dδ={d.dcl:.6g}; dCm/dδ={d.dcm:.6g}; dCl/dδ={d.dcl_roll:.6g}; dCY/dδ={d.dcy:.6g}; dCn/dδ={d.dcn:.6g}; drag K={d.dcd_quadratic:.6g}"]
    lines += ["", "LATERAL / DYNAMIC STABILITY (not measured by AoA sweep)"] + [f"{k}: {v:.6g} [{source}]" for k,(v,source) in stability.items()]
    if geometry:
        lines += ["", "GEOMETRY / OWNERSHIP (BODY > WING > TAIL > MISC)"]
        for c in geometry: lines += [f"{c.role}: {c.path}", f"  bounds={c.bounds}; vertices={c.vertices}; faces={c.faces}; watertight={c.watertight}; volume={c.volume_m3:.6g} m^3 [GEOMETRY DERIVED]", *[f"  repair: {a}" for a in c.repair_actions]]
        lines += geometry_notes or []
    if cfg["aero"]["mode"] == "AUTO_CFD":
        conv=cfg.get("convergence",{}); stats=cfg.get("_cfd_stats",{}); lines += ["", "CFD CONVERGENCE", f"mesh level={cfg.get('cfd',{}).get('mesh_level','nominal')}; max iterations={conv.get('max_iterations',1500)}; window={conv.get('coefficient_window',100)}; thresholds CL={conv.get('CL_range_max',.003)}, CD={conv.get('CD_range_max',.0015)}, Cm={conv.get('Cm_range_max',.003)}, residual={conv.get('residual_max',.05)}", f"point status counts: {stats.get('status_counts','not available')}; total solver iterations: {stats.get('iterations_total','not available')} [CFD DERIVED]"]
    if re < 500000: lines += ["", "WARNING: Reynolds number is below 500,000; transition/low-Re effects may strongly affect steady RANS results."]
    lines += ["", "WARNINGS"] + ([f"- {w}" for w in performance.warnings] or ["- none"])
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text("\n".join(lines)+"\n")
