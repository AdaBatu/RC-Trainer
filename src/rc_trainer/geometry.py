from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import trimesh
import manifold3d

from .config import resolve_path
from .errors import GenerationError
from .models import GeometryComponent


ROLES = ("body", "wing", "tail", "misc")
DEFAULT_MASS_FRACTIONS = {"body": 0.35, "wing": 0.45, "tail": 0.12, "misc": 0.08}


def _bounds_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a[0] <= b[1]) and np.all(b[0] <= a[1]))


def derive_wing_reference(mesh: trimesh.Trimesh) -> dict[str, float]:
    """Derive horizontal wing planform reference quantities from a closed shell.

    Each planform element occurs on both the upper and lower wing skins, hence
    the factor of one half applied to the sum of face areas projected onto x-y.
    The resulting chord is the standard-area mean chord S / b.
    """
    span = float(mesh.extents[1])
    if span <= 0:
        raise GenerationError("Cannot derive wing reference: wing STL has zero span")
    projected_twice = float(np.sum(mesh.area_faces * np.abs(mesh.face_normals[:, 2])))
    area = projected_twice / 2.0
    if not np.isfinite(area) or area <= 0:
        raise GenerationError("Cannot derive wing reference area from the wing STL")
    return {"area_m2": area, "span_m": span, "chord_m": area / span}


def inspect_and_combine(cfg: dict, output_dir: Path) -> tuple[list[GeometryComponent], list[str], Path]:
    """Repair inputs without discarding them and construct a labeled combined surface.

    Boolean union is attempted first. If no robust backend is installed, the fallback
    preserves the repaired component shells as named regions in one STL; snappyHexMesh
    is configured to resolve the exterior and remove enclosed/internal cells.
    """
    meshes: dict[str, trimesh.Trimesh] = {}
    base_meshes: dict[str, trimesh.Trimesh] = {}
    components = []
    geometry_cfg = cfg["geometry"]
    scale = float(geometry_cfg.get("scale_to_m", 1.0))
    mirror_roles = {str(role).lower() for role in geometry_cfg.get("mirror_y_components", [])}
    flip_x = bool(geometry_cfg.get("flip_x", False))
    for role in ROLES:
        path = resolve_path(cfg, cfg["geometry"][f"{role}_stl"])
        if not path.exists():
            raise GenerationError(f"Missing {role} STL: {path}")
        loaded = trimesh.load_mesh(path, force="mesh", process=False)
        if not isinstance(loaded, trimesh.Trimesh):
            raise GenerationError(f"{role} STL is not a triangular mesh: {path}")
        actions = []
        if scale != 1.0:
            loaded.apply_scale(scale)
            actions.append(f"scaled coordinates by {scale:g} to metres")
        if flip_x:
            transform = np.eye(4)
            transform[0, 0] = -1.0
            loaded.apply_transform(transform)
            actions.append("reflected source x axis so aerodynamic +x points forward")
        before = (len(loaded.vertices), len(loaded.faces))
        loaded.remove_unreferenced_vertices()
        loaded.merge_vertices()
        trimesh.repair.fix_normals(loaded, multibody=True)
        if role in mirror_roles:
            mirrored = loaded.copy()
            transform = np.eye(4)
            transform[1, 1] = -1.0
            mirrored.apply_transform(transform)
            trimesh.repair.fix_normals(mirrored, multibody=True)
            try:
                mirrored_union = trimesh.boolean.union((loaded, mirrored), engine="manifold", check_volume=False)
                if mirrored_union is None or len(mirrored_union.faces) == 0:
                    raise ValueError("empty mirrored union")
                loaded = mirrored_union
                actions.append("mirrored half-model across y=0 and removed center cap by manifold union")
            except BaseException as exc:
                loaded = trimesh.util.concatenate((loaded, mirrored))
                actions.append(
                    "mirrored half-model across y=0 as two closed shells; "
                    f"center-cap union failed: {type(exc).__name__}: {exc}"
                )
        after = (len(loaded.vertices), len(loaded.faces))
        if after != before:
            actions.append(f"merged duplicate/unreferenced vertices: {before} -> {after}")
        actions.append("repaired face winding and normals")
        base_meshes[role] = loaded.copy()
        meshes[role] = loaded
        components.append(
            GeometryComponent(role, path, loaded.bounds.tolist(), len(loaded.vertices), len(loaded.faces),
                              bool(loaded.is_watertight), float(abs(loaded.volume)), actions)
        )
    diagnostics = []
    derived_reference = derive_wing_reference(meshes["wing"])
    reference = cfg.get("reference", {"source": "geometry"})
    reference_source = str(reference.get("source", "geometry")).lower()
    if reference_source == "geometry":
        cfg["reference"] = {
            **reference,
            **derived_reference,
            "source": "geometry",
            "_source": "GEOMETRY DERIVED from wing STL planform projection",
        }
        diagnostics.append(
            "Wing reference automatically derived from transformed STL: "
            f"area={derived_reference['area_m2']:.6g} m^2, "
            f"span={derived_reference['span_m']:.6g} m, "
            f"mean chord={derived_reference['chord_m']:.6g} m."
        )
        if not meshes["wing"].is_watertight:
            diagnostics.append(
                "WARNING: wing STL is not watertight; projected-area derivation assumes distinct upper and lower skins."
            )
    else:
        reference["_source"] = "USER PROVIDED override"
        for label, key in (("area", "area_m2"), ("span", "span_m"), ("mean chord", "chord_m")):
            specified = float(reference[key])
            derived = derived_reference[key]
            if abs(derived - specified) / specified > .20:
                diagnostics.append(
                    f"WARNING: user {label}={specified:.6g} differs from wing-STL value={derived:.6g} "
                    "by more than 20%; user override retained."
                )
    for high, low in combinations(ROLES, 2):
        if _bounds_overlap(meshes[high].bounds, meshes[low].bounds):
            diagnostics.append(
                f"Intersection candidate: {high.upper()} owns overlap ahead of {low.upper()} "
                f"(priority BODY > WING > TAIL > MISC)."
            )
    combined = None
    direct_manifold = False
    try:
        manifolds = []
        for role in ROLES:
            source = base_meshes[role]
            manifold = manifold3d.Manifold(
                manifold3d.Mesh(
                    np.asarray(source.vertices, dtype=np.float32),
                    np.asarray(source.faces, dtype=np.uint32),
                )
            )
            if role in mirror_roles:
                manifold = manifold + manifold.mirror([0, 1, 0])
            manifolds.append(manifold)
        result = manifolds[0]
        for manifold in manifolds[1:]:
            result = result + manifold
        result = result.set_tolerance(1e-7).simplify(1e-7)
        if result.is_empty():
            raise ValueError(f"manifold union is empty; status={result.status()}")
        manifold_mesh = result.to_mesh64()
        combined = trimesh.Trimesh(
            vertices=np.asarray(manifold_mesh.vert_properties)[:, :3],
            faces=np.asarray(manifold_mesh.tri_verts),
            process=False,
        )
        direct_manifold = True
        diagnostics.append(
            "External surface: single-pass manifold union succeeded; mirrored center caps and internal overlap faces removed."
        )
    except BaseException as exc:
        combined = trimesh.util.concatenate(list(meshes.values()))
        combined.merge_vertices()
        combined.remove_unreferenced_vertices()
        diagnostics.append(
            "External surface fallback: repaired component shells concatenated without discarding geometry; "
            "snappyHexMesh outside-point classification will retain the exterior. "
            f"Boolean reason: {type(exc).__name__}: {exc}"
        )
    cleanup_before = (len(combined.vertices), len(combined.faces))
    if not direct_manifold:
        combined.merge_vertices(digits_vertex=7)
        combined.update_faces(combined.unique_faces())
        combined.update_faces(combined.nondegenerate_faces(height=1e-8))
        combined.remove_unreferenced_vertices()
        trimesh.repair.fix_normals(combined, multibody=True)
    cleanup_after = (len(combined.vertices), len(combined.faces))
    diagnostics.append(
        f"Final surface cleanup: vertices/faces {cleanup_before} -> {cleanup_after}; "
        f"watertight={bool(combined.is_watertight)}."
    )
    tri_dir = output_dir / "cfd" / "case" / "constant" / "triSurface"
    tri_dir.mkdir(parents=True, exist_ok=True)
    # OBJ preserves the boolean engine's double-precision center-plane vertices;
    # binary STL quantization created near-duplicate edges on this real model.
    combined_path = tri_dir / "aircraft.obj"
    combined.export(combined_path)
    bounds = combined.bounds.tolist()
    diagnostics.append(f"Final combined bounds: min={bounds[0]}, max={bounds[1]}")
    return components, diagnostics, combined_path


def estimate_inertia(cfg: dict) -> tuple[dict[str, float], list[str]]:
    total_mass = float(cfg["mass"]["total_kg"])
    supplied = cfg.get("component_mass", {})
    all_supplied = all(supplied.get(f"{role}_kg") is not None for role in ROLES)
    masses = ({role: float(supplied[f"{role}_kg"]) for role in ROLES} if all_supplied else
              {role: total_mass * DEFAULT_MASS_FRACTIONS[role] for role in ROLES})
    if all_supplied and abs(sum(masses.values()) - total_mass) > max(.001, .01 * total_mass):
        raise GenerationError("component_mass values must sum to mass.total_kg within 1%")
    cg_cfg = cfg.get("cg_m", {})
    reference_cg = np.array([float(cg_cfg.get(k, 0.0)) for k in ("x", "y", "z")])
    tensor = np.zeros((3, 3), dtype=float)
    centroids = {}
    for role in ROLES:
        mesh = trimesh.load_mesh(resolve_path(cfg, cfg["geometry"][f"{role}_stl"]), force="mesh")
        mesh.apply_scale(float(cfg["geometry"].get("scale_to_m", 1.0)))
        if bool(cfg["geometry"].get("flip_x", False)):
            transform = np.eye(4); transform[0, 0] = -1.0; mesh.apply_transform(transform)
        if role in {str(r).lower() for r in cfg["geometry"].get("mirror_y_components", [])}:
            mirrored = mesh.copy(); transform = np.eye(4); transform[1, 1] = -1.0; mirrored.apply_transform(transform)
            mesh = trimesh.util.concatenate((mesh, mirrored)); mesh.merge_vertices()
        centroid = np.asarray(mesh.center_mass if mesh.is_volume else mesh.vertices.mean(axis=0), dtype=float)
        centroids[role] = centroid
        volume = abs(float(mesh.volume))
        if volume > 1e-12 and np.all(np.isfinite(mesh.moment_inertia)):
            intrinsic = np.asarray(mesh.moment_inertia) * (masses[role] / volume)
        else:
            extents = np.maximum(np.asarray(mesh.extents), 1e-6)
            x, y, z = extents
            intrinsic = np.diag([masses[role]*(y*y+z*z)/12, masses[role]*(x*x+z*z)/12, masses[role]*(x*x+y*y)/12])
        r = centroid - reference_cg
        tensor += intrinsic + masses[role] * ((np.dot(r, r) * np.eye(3)) - np.outer(r, r))
    source = "USER PROVIDED component masses" if all_supplied else "ANALYTICALLY ESTIMATED mass fractions"
    notes = [f"component masses ({source}): " + ", ".join(f"{r}={masses[r]:.6g} kg" for r in ROLES)]
    notes += [f"component centroid {r}: {centroids[r].tolist()} [GEOMETRY DERIVED]" for r in ROLES]
    return {
        "ixx": float(tensor[0, 0]), "iyy": float(tensor[1, 1]), "izz": float(tensor[2, 2]),
        "ixy": float(tensor[0, 1]), "ixz": float(tensor[0, 2]), "iyz": float(tensor[1, 2]),
    }, notes
