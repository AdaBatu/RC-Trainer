from __future__ import annotations

import csv
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

from .errors import GenerationError


IMAGE = "opencfd/openfoam-default"

MESH_REFINEMENT = {
    # base cells, surface min/max, near-aircraft box level, distance levels,
    # global safety cap. Nominal is calibrated against the example aircraft for
    # approximately 190k cells; exact totals vary with STL complexity.
    "preview": ((18, 14, 14), (3, 4), 1, ((0.08, 4), (0.25, 3)), 90000),
    "coarse": ((22, 16, 16), (3, 4), 1, ((0.08, 4), (0.25, 3)), 140000),
    "nominal": ((32, 22, 22), (4, 5), 1, ((0.06, 5), (0.25, 4)), 190000),
    "fine": ((40, 28, 28), (5, 6), 2, ((0.10, 6), (0.35, 5)), 750000),
}


def docker_command(case_dir: Path, command: str) -> list[str]:
    init = (
        "for f in /opt/openfoam*/etc/bashrc /usr/lib/openfoam/openfoam*/etc/bashrc; do "
        "if [ -f \"$f\" ]; then . \"$f\"; break; fi; done; "
        "command -v simpleFoam >/dev/null || { echo 'OpenFOAM environment not found' >&2; exit 127; }; cd /case; "
    )
    return ["docker", "run", "--rm", "-v", f"{case_dir.resolve()}:/case", "-w", "/case", IMAGE, "bash", "-lc", init + command]


def probe_openfoam() -> str:
    command = [
        "docker", "run", "--rm", IMAGE, "bash", "-lc",
        "for f in /opt/openfoam*/etc/bashrc /usr/lib/openfoam/openfoam*/etc/bashrc; do "
        "if [ -f \"$f\" ]; then . \"$f\"; echo INIT=$f; "
        "echo OPENFOAM_VERSION=${WM_PROJECT_VERSION:-unknown}; command -v simpleFoam; exit; fi; done; "
        "echo OPENFOAM_VERSION=${WM_PROJECT_VERSION:-unknown}; command -v simpleFoam || exit 127",
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise GenerationError(f"Could not initialize OpenFOAM in {IMAGE}: {result.stderr.strip()}")
    return result.stdout.strip()


def _foam_header(kind: str, obj: str) -> str:
    return f"""FoamFile
{{
    format ascii;
    class {kind};
    object {obj};
}}
"""


def create_case(cfg: dict, case_dir: Path, combined_bounds: list[list[float]]) -> None:
    for folder in ("0", "constant", "system"):
        (case_dir / folder).mkdir(parents=True, exist_ok=True)
    lo, hi = combined_bounds
    length = max(hi[i] - lo[i] for i in range(3))
    center = [(lo[i] + hi[i]) / 2 for i in range(3)]
    cfd_cfg = cfg.get("cfd", {})
    mesh_level = str(cfd_cfg.get("mesh_level", "nominal")).lower()
    block_cells, surface_levels, box_level, distance_levels, max_global_cells = MESH_REFINEMENT.get(
        mesh_level, MESH_REFINEMENT["nominal"]
    )
    domain_cfg = cfd_cfg.get("domain_lengths", {})
    up, down = float(domain_cfg.get("upstream", 5)), float(domain_cfg.get("downstream", 10))
    side = float(domain_cfg.get("side", 5)); top = float(domain_cfg.get("top", 5)); bottom = float(domain_cfg.get("bottom", 5))
    # Relative flow is toward -x: +x is upstream and -x is downstream.
    xmin, xmax = lo[0] - down * length, hi[0] + up * length
    ymin, ymax = center[1] - side * length, center[1] + side * length
    zmin, zmax = center[2] - bottom * length, center[2] + top * length
    vertices = [(x,y,z) for z in (zmin,zmax) for y in (ymin,ymax) for x in (xmin,xmax)]
    block = _foam_header("dictionary", "blockMeshDict") + "convertToMeters 1;\nvertices\n(\n" + "".join(f" ({x} {y} {z})\n" for x,y,z in vertices) + \
        f");\nblocks ( hex (0 1 3 2 4 5 7 6) ({' '.join(map(str, block_cells))}) simpleGrading (1 1 1) );\nedges ();\nboundary\n(\n" \
        " outlet { type patch; faces ((0 2 6 4)); }\n inlet { type patch; faces ((1 5 7 3)); }\n" \
        " sides { type patch; faces ((0 4 5 1)(2 3 7 6)(0 1 3 2)(4 6 7 5)); }\n);\nmergePatchPairs ();\n"
    (case_dir / "system" / "blockMeshDict").write_text(block)
    location = (xmin + 0.02 * length, ymax - 0.02 * length, zmax - 0.02 * length)
    chord = float(cfg["reference"]["chord_m"])
    near_lo = (lo[0] - chord, lo[1] - 0.5 * chord, lo[2] - chord)
    near_hi = (hi[0] + chord, hi[1] + 0.5 * chord, hi[2] + chord)
    snappy = _foam_header("dictionary", "snappyHexMeshDict") + f"""castellatedMesh true;
snap true;
addLayers false;
geometry {{
aircraft.obj {{ type triSurfaceMesh; name aircraft; }}
nearAircraft {{ type searchableBox; min ({near_lo[0]} {near_lo[1]} {near_lo[2]}); max ({near_hi[0]} {near_hi[1]} {near_hi[2]}); }}
}}
castellatedMeshControls {{ maxLocalCells {max_global_cells}; maxGlobalCells {max_global_cells}; minRefinementCells 0;
nCellsBetweenLevels 3; features (); refinementSurfaces {{ aircraft {{ level ({surface_levels[0]} {surface_levels[1]}); patchInfo {{ type wall; }} }} }}
resolveFeatureAngle 30; refinementRegions {{
nearAircraft {{ mode inside; levels ((1e15 {box_level})); }}
aircraft {{ mode distance; levels (({distance_levels[0][0]} {distance_levels[0][1]})({distance_levels[1][0]} {distance_levels[1][1]})); }}
}}
locationInMesh ({location[0]} {location[1]} {location[2]}); allowFreeStandingZoneFaces true; }}
snapControls {{ nSmoothPatch 5; tolerance 2.0; nSolveIter 50; nRelaxIter 8; nFeatureSnapIter 10; implicitFeatureSnap true; explicitFeatureSnap false; multiRegionFeatureSnap false; }}
addLayersControls {{ relativeSizes true; layers {{}} }}
meshQualityControls {{
maxNonOrtho 65; maxBoundarySkewness 4; maxInternalSkewness 4; maxConcave 80;
minVol 1e-13; minTetQuality 1e-15; minArea -1; minTwist 0.02;
minDeterminant 0.001; minFaceWeight 0.05; minVolRatio 0.01;
minTriangleTwist -1; minEdgeLength -1; nSmoothScale 4; errorReduction 0.75;
}}
mergeTolerance 1e-6;
"""
    (case_dir / "system" / "snappyHexMeshDict").write_text(snappy)
    (case_dir / "system" / "surfaceFeatureExtractDict").write_text(_foam_header("dictionary", "surfaceFeatureExtractDict") + "aircraft.obj { extractionMethod extractFromSurface; extractFromSurfaceCoeffs { includedAngle 150; } writeObj yes; }\n")
    convergence_cfg = cfg.get("convergence", {})
    max_iterations = int(convergence_cfg.get("max_iterations", 1500))
    check_interval = int(convergence_cfg.get("check_interval", convergence_cfg.get("coefficient_window", 100)))
    (case_dir / "system" / "controlDict").write_text(_foam_header("dictionary", "controlDict") + f"application simpleFoam; startFrom latestTime; startTime 0; stopAt endTime; endTime {max_iterations}; deltaT 1; writeControl timeStep; writeInterval {check_interval}; purgeWrite 2; runTimeModifiable true;\n")
    (case_dir / "system" / "fvSchemes").write_text(_foam_header("dictionary", "fvSchemes") + "ddtSchemes { default steadyState; } gradSchemes { default cellLimited Gauss linear 1; } divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U); div(phi,k) bounded Gauss upwind; div(phi,omega) bounded Gauss upwind; div((nuEff*dev2(T(grad(U))))) Gauss linear; } laplacianSchemes { default Gauss linear limited 0.5; } interpolationSchemes { default linear; } snGradSchemes { default limited 0.5; } wallDist { method meshWave; }\n")
    (case_dir / "system" / "fvSolution").write_text(_foam_header("dictionary", "fvSolution") + "solvers { p { solver GAMG; tolerance 1e-7; relTol 0.05; smoother GaussSeidel; } \"(U|k|omega)\" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0.05; } } SIMPLE { nNonOrthogonalCorrectors 1; residualControl { p 1e-5; U 1e-5; \"(k|omega)\" 1e-5; } } relaxationFactors { fields { p 0.3; } equations { U 0.7; k 0.7; omega 0.7; } }\n")
    processors = int(cfg.get("cfd", {}).get("processors", 4))
    (case_dir / "system" / "decomposeParDict").write_text(
        _foam_header("dictionary", "decomposeParDict")
        + f"numberOfSubdomains {processors}; method scotch;\n"
    )
    (case_dir / "system" / "meshQualityDict").write_text(_foam_header("dictionary", "meshQualityDict") + "#includeEtc \"caseDicts/meshQualityDict\"\n")
    _write_case_fields(cfg, case_dir, 0.0)


def _write_case_fields(cfg: dict, case_dir: Path, alpha_deg: float) -> None:
    cfd, ref = cfg["cfd"], cfg["reference"]
    velocity = float(cfd["velocity_mps"])
    alpha = math.radians(alpha_deg)
    # +x is aircraft-forward and +z is up. Flow through a stationary aircraft is
    # -x; positive aircraft AoA adds +z to the relative freestream.
    ux, uz = -velocity * math.cos(alpha), velocity * math.sin(alpha)
    boundary_u = f"inlet {{ type fixedValue; value uniform ({ux} 0 {uz}); }} outlet {{ type inletOutlet; inletValue uniform (0 0 0); value uniform ({ux} 0 {uz}); }} sides {{ type freestream; freestreamValue uniform ({ux} 0 {uz}); }} aircraft {{ type noSlip; }}"
    (case_dir / "0" / "U").write_text(_foam_header("volVectorField", "U") + f"dimensions [0 1 -1 0 0 0 0]; internalField uniform ({ux} 0 {uz}); boundaryField {{ {boundary_u} }}\n")
    intensity = float(cfd.get("turbulence_intensity", 0.01))
    turbulent_k = 1.5 * (velocity * intensity) ** 2
    length_scale = float(cfd.get("turbulence_length_scale_m", 0.019 * float(ref["chord_m"])))
    turbulent_omega = math.sqrt(turbulent_k) / (0.09 ** 0.25 * max(length_scale, 1e-6))
    (case_dir / "0" / "p").write_text(_foam_header("volScalarField", "p") + "dimensions [0 2 -2 0 0 0 0]; internalField uniform 0; boundaryField { inlet { type zeroGradient; } outlet { type fixedValue; value uniform 0; } sides { type zeroGradient; } aircraft { type zeroGradient; } }\n")
    for name, dim, internal, wall_type in (("k", "[0 2 -2 0 0 0 0]", turbulent_k, "kqRWallFunction"), ("omega", "[0 0 -1 0 0 0 0]", turbulent_omega, "omegaWallFunction")):
        (case_dir / "0" / name).write_text(_foam_header("volScalarField", name) + f"dimensions {dim}; internalField uniform {internal}; boundaryField {{ inlet {{ type fixedValue; value uniform {internal}; }} outlet {{ type inletOutlet; inletValue uniform {internal}; value uniform {internal}; }} sides {{ type inletOutlet; inletValue uniform {internal}; value uniform {internal}; }} aircraft {{ type {wall_type}; value uniform {internal}; }} }}\n")
    (case_dir / "0" / "nut").write_text(_foam_header("volScalarField", "nut") + "dimensions [0 2 -1 0 0 0 0]; internalField uniform 0; boundaryField { inlet { type calculated; value uniform 0; } outlet { type calculated; value uniform 0; } sides { type calculated; value uniform 0; } aircraft { type nutkWallFunction; value uniform 0; } }\n")
    (case_dir / "constant" / "turbulenceProperties").write_text(_foam_header("dictionary", "turbulenceProperties") + "simulationType RAS; RAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }\n")
    nu = float(cfd["dynamic_viscosity_pa_s"]) / float(cfd["density_kg_m3"])
    (case_dir / "constant" / "transportProperties").write_text(_foam_header("dictionary", "transportProperties") + f"transportModel Newtonian; nu {nu};\n")
    cg = cfg.get("cg_m", {"x": 0, "y": 0, "z": 0})
    lift_x, lift_z = math.sin(alpha), math.cos(alpha)
    drag_x, drag_z = -math.cos(alpha), math.sin(alpha)
    forces = _foam_header("dictionary", "forceCoeffs") + f"""functions {{ forceCoeffs {{ type forceCoeffs; libs (forces); patches (aircraft); rho rhoInf; rhoInf {cfd['density_kg_m3']}; CofR ({cg.get('x',0)} {cg.get('y',0)} {cg.get('z',0)}); liftDir ({lift_x} 0 {lift_z}); dragDir ({drag_x} 0 {drag_z}); pitchAxis (0 -1 0); magUInf {velocity}; lRef {ref['chord_m']}; Aref {ref['area_m2']}; writeControl timeStep; writeInterval 1; }} }}
"""
    (case_dir / "system" / "forceCoeffs").write_text(forces)
    control = (case_dir / "system" / "controlDict").read_text()
    if "#include \"forceCoeffs\"" not in control:
        (case_dir / "system" / "controlDict").write_text(control + '#include "forceCoeffs"\n')


def run_mesh(case_dir: Path) -> None:
    # snappyHexMesh follows controlDict's latestTime setting. Old reconstructed
    # solution directories would otherwise be mistaken for the new background
    # mesh, making a changed mesh preset silently operate on stale cells.
    for child in case_dir.iterdir():
        if child.is_dir() and child.name != "0":
            try:
                float(child.name)
            except ValueError:
                continue
            shutil.rmtree(child)
    for processor_dir in case_dir.glob("processor[0-9]*"):
        if processor_dir.is_dir():
            shutil.rmtree(processor_dir)
    post = case_dir / "postProcessing"
    if post.exists():
        shutil.rmtree(post)
    cmd = "surfaceCheck constant/triSurface/aircraft.obj && blockMesh && surfaceFeatureExtract && snappyHexMesh -overwrite && checkMesh"
    result = subprocess.run(docker_command(case_dir, cmd), text=True, capture_output=True)
    log = result.stdout + result.stderr
    (case_dir / "log.mesh.txt").write_text(log)
    if result.returncode or "Surface is closed. All edges connected to two faces." not in log or "Mesh OK." not in log:
        raise GenerationError(f"OpenFOAM geometry/mesh pipeline failed; see {case_dir / 'log.mesh.txt'}")
    cell_matches = re.findall(r"^\s*cells:\s+(\d+)\s*$", log, flags=re.MULTILINE)
    non_ortho = re.findall(r"Mesh non-orthogonality Max:\s*([0-9.eE+-]+)", log)
    skewness = re.findall(r"Max skewness =\s*([0-9.eE+-]+)", log)
    stats = {
        "cells": int(cell_matches[-1]) if cell_matches else None,
        "max_non_orthogonality": float(non_ortho[-1]) if non_ortho else None,
        "max_skewness": float(skewness[-1]) if skewness else None,
        "mesh_ok": True,
    }
    (case_dir / "mesh_stats.json").write_text(json.dumps(stats, indent=2) + "\n")


def classify_coefficients(path: Path | list[Path], convergence: dict) -> tuple[str, float, float, float, int]:
    rows = []
    columns: dict[str, int] = {}
    paths = [path] if isinstance(path, Path) else list(path)
    if not paths or not all(item.exists() for item in paths):
        return "FAILED", math.nan, math.nan, math.nan, 0
    for current_path in paths:
        for line in current_path.read_text(errors="replace").splitlines():
            stripped = line.strip()
            if stripped.startswith("# Time"):
                names = stripped.lstrip("# ").split()
                columns = {name: i for i, name in enumerate(names)}
                continue
            if not stripped or stripped.startswith("#"):
                continue
            nums = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)]
            if len(nums) >= 4:
                rows.append(nums)
    window = int(convergence.get("coefficient_window", 100))
    if len(rows) < window:
        return "FAILED", math.nan, math.nan, math.nan, len(rows)
    recent = rows[-window:]
    try:
        cd_index = columns["Cd"]
        cl_index = columns["Cl"]
        cm_index = columns["CmPitch"]
    except KeyError:
        return "FAILED", math.nan, math.nan, math.nan, len(rows)
    cm = [r[cm_index] for r in recent]; cd = [r[cd_index] for r in recent]; cl = [r[cl_index] for r in recent]
    converged = max(cl)-min(cl) <= float(convergence.get("CL_range_max", .003)) and max(cd)-min(cd) <= float(convergence.get("CD_range_max", .0015)) and max(cm)-min(cm) <= float(convergence.get("Cm_range_max", .003))
    status = "CONVERGED" if converged else "QUESTIONABLE"
    return status, sum(cl)/window, sum(cd)/window, sum(cm)/window, len(rows)


def residuals_converged(log_text: str, convergence: dict) -> bool:
    if "solution converged in" in log_text.lower():
        return True
    threshold = float(convergence.get("residual_max", 0.05))
    latest: dict[str, float] = {}
    pattern = re.compile(
        r"Solving for\s+(Ux|Uy|Uz|p|k|omega),\s+Initial residual =\s*"
        r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
    )
    for field, value in pattern.findall(log_text):
        latest[field] = float(value)
    required = {"Ux", "Uy", "Uz", "p", "k", "omega"}
    return required.issubset(latest) and all(latest[field] <= threshold for field in required)


def run_aoa_sweep(cfg: dict, case_dir: Path, result_csv: Path, resume: bool = False) -> None:
    if not resume or not (case_dir / "constant" / "polyMesh").exists():
        run_mesh(case_dir)
    rows_by_alpha: dict[float, tuple] = {}
    if resume and result_csv.exists():
        with result_csv.open(newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    alpha = float(row["alpha_deg"])
                    rows_by_alpha[alpha] = (
                        alpha, float(row["CL"]), float(row["CD"]), float(row["Cm"]),
                        row["status"], int(float(row.get("iterations", 0))),
                    )
                except (KeyError, TypeError, ValueError):
                    continue
    result_csv.parent.mkdir(parents=True, exist_ok=True)
    convergence = cfg.get("convergence", {})
    processors = int(cfg.get("cfd", {}).get("processors", 4))
    max_iterations = int(convergence.get("max_iterations", 1500))
    check_interval = int(convergence.get("check_interval", convergence.get("coefficient_window", 100)))

    def coefficient_paths() -> list[Path]:
        paths = list(case_dir.glob("postProcessing/forceCoeffs/*/coefficient.dat"))
        return sorted(paths, key=lambda item: float(item.parent.name))

    def set_end_time(value: int) -> None:
        path = case_dir / "system" / "controlDict"
        content = path.read_text()
        content, count = re.subn(r"\bendTime\s+\d+\s*;", f"endTime {value};", content, count=1)
        if count != 1:
            raise GenerationError("Could not update endTime in controlDict")
        path.write_text(content)

    for alpha in cfg["cfd"]["aoa_deg"]:
        alpha = float(alpha)
        existing = rows_by_alpha.get(alpha)
        if resume and existing and existing[4] in {"CONVERGED", "QUESTIONABLE"}:
            continue
        for child in case_dir.iterdir():
            if child.is_dir() and child.name != "0":
                try:
                    float(child.name)
                except ValueError:
                    continue
                shutil.rmtree(child)
        post = case_dir / "postProcessing"
        if post.exists():
            shutil.rmtree(post)
        for processor_dir in case_dir.glob("processor[0-9]*"):
            if processor_dir.is_dir():
                shutil.rmtree(processor_dir)
        _write_case_fields(cfg, case_dir, alpha)
        log_path = result_csv.parent / f"log.alpha_{float(alpha):+07.2f}.txt"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        all_logs = []
        failed = False
        if processors > 1:
            decomposed = subprocess.run(docker_command(case_dir, "decomposePar -force"), text=True, capture_output=True)
            all_logs.append(decomposed.stdout + decomposed.stderr)
            failed = decomposed.returncode != 0
        status, cl, cd, cm, iterations = "FAILED", math.nan, math.nan, math.nan, 0
        for target in range(check_interval, max_iterations + check_interval, check_interval):
            if failed:
                break
            target = min(target, max_iterations)
            set_end_time(target)
            command = f"mpirun --allow-run-as-root -np {processors} simpleFoam -parallel" if processors > 1 else "simpleFoam"
            completed = subprocess.run(docker_command(case_dir, command), text=True, capture_output=True)
            chunk_log = completed.stdout + completed.stderr
            all_logs.append(chunk_log)
            if completed.returncode != 0:
                failed = True
                break
            candidates = coefficient_paths()
            status, cl, cd, cm, _ = classify_coefficients(candidates, convergence)
            iterations = target
            if status == "CONVERGED" and residuals_converged(chunk_log, convergence):
                break
            if target >= max_iterations:
                if status == "CONVERGED":
                    status = "QUESTIONABLE"
                break
        if processors > 1 and not failed:
            reconstructed = subprocess.run(docker_command(case_dir, "reconstructPar -latestTime"), text=True, capture_output=True)
            all_logs.append(reconstructed.stdout + reconstructed.stderr)
        log_text = "\n".join(all_logs)
        log_path.write_text(log_text)
        if failed:
            status = "FAILED"
        rows_by_alpha[alpha] = (alpha, cl, cd, cm, status, iterations)
        with result_csv.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["alpha_deg", "CL", "CD", "Cm", "status", "iterations"])
            writer.writerows(rows_by_alpha.values())
    rows = [rows_by_alpha[float(alpha)] for alpha in cfg["cfd"]["aoa_deg"] if float(alpha) in rows_by_alpha]
    with result_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["alpha_deg", "CL", "CD", "Cm", "status", "iterations"])
        writer.writerows(rows)
