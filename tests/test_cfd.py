from pathlib import Path

import pytest

from rc_trainer.cfd import classify_coefficients, create_case, residuals_converged


def _coeff(path: Path, start: int, cl: float, cd: float, cm: float, count: int = 60):
    rows = ["# Time Cd Cd(f) Cd(r) Cl Cl(f) Cl(r) CmPitch CmRoll CmYaw Cs"]
    rows += [f"{i} {cd} 0 0 {cl} 0 0 {cm} 0 0 0" for i in range(start, start + count)]
    path.write_text("\n".join(rows) + "\n")


def test_chunked_coefficient_files_form_one_window(tmp_path):
    first = tmp_path / "first.dat"; second = tmp_path / "second.dat"
    _coeff(first, 1, .4, .03, -.05); _coeff(second, 61, .401, .0302, -.049)
    status, cl, cd, cm, iterations = classify_coefficients(
        [first, second],
        {"coefficient_window": 100, "CL_range_max": .003, "CD_range_max": .0015, "Cm_range_max": .003},
    )
    assert status == "CONVERGED"
    assert iterations == 120
    assert cl == pytest.approx(.4006, abs=.001)


def test_residual_gate_uses_latest_iteration():
    log = "\n".join(
        f"smoothSolver: Solving for {field}, Initial residual = {value}, Final residual = 1e-6, No Iterations 1"
        for field, value in (("Ux",.01),("Uy",.02),("Uz",.01),("p",.005),("k",.04),("omega",.049))
    )
    assert residuals_converged(log, {"residual_max": .05})
    assert not residuals_converged(log, {"residual_max": .01})


@pytest.mark.parametrize(
    ("mesh_level", "surface", "distance", "block", "maximum", "box_level"),
    (("preview", "3 4", "(0.08 4)(0.25 3)", "18 14 14", "90000", "1"),
     ("coarse", "3 4", "(0.08 4)(0.25 3)", "22 16 16", "140000", "1"),
     ("nominal", "4 5", "(0.06 5)(0.25 4)", "32 22 22", "190000", "1"),
     ("fine", "5 6", "(0.1 6)(0.35 5)", "40 28 28", "750000", "2")),
)
def test_mesh_level_controls_mesh_resolution(tmp_path, mesh_level, surface, distance, block, maximum, box_level):
    create_case(
        {"cfd": {"mesh_level": mesh_level, "velocity_mps": 18, "density_kg_m3": 1.2,
                  "dynamic_viscosity_pa_s": 1.8e-5},
         "reference": {"chord_m": 1, "area_m2": 1}},
        tmp_path,
        [[0, 0, 0], [1, 1, 1]],
    )
    snappy = (tmp_path / "system" / "snappyHexMeshDict").read_text()
    block_mesh = (tmp_path / "system" / "blockMeshDict").read_text()
    assert f"level ({surface})" in snappy
    assert f"levels ({distance})" in snappy
    assert f") ({block}) simpleGrading" in block_mesh
    assert f"maxGlobalCells {maximum}" in snappy
    assert "nearAircraft { type searchableBox;" in snappy
    assert f"levels ((1e15 {box_level}))" in snappy


def test_negative_x_flow_has_inlet_on_positive_x_boundary(tmp_path):
    create_case(
        {"cfd": {"velocity_mps": 18, "density_kg_m3": 1.2, "dynamic_viscosity_pa_s": 1.8e-5},
         "reference": {"chord_m": 1, "area_m2": 1}},
        tmp_path,
        [[0, 0, 0], [1, 1, 1]],
    )
    block = (tmp_path / "system" / "blockMeshDict").read_text()
    assert "inlet { type patch; faces ((1 5 7 3)); }" in block
    assert "outlet { type patch; faces ((0 2 6 4)); }" in block
