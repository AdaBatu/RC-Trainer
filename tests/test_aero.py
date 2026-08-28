from __future__ import annotations

import pytest

from rc_trainer.aero import AeroPolar
from rc_trainer.config import validate_config
from rc_trainer.errors import ConfigError


def config(alpha=(4, 0, 2)):
    return {
        "aircraft": {"name": "T"}, "mass": {"total_kg": 1},
        "reference": {"area_m2": 1, "span_m": 2, "chord_m": .5},
        "aero": {"mode": "USER_TABLE"},
        "aero_table": {"alpha_deg": list(alpha), "CL": [.8,.2,.5], "CD": [.06,.03,.04], "Cm": [-.1,.1,0]},
        "propulsion": {"propeller": "10x6", "static_thrust_N": 10, "measured_rpm": 10000},
    }


def test_sort_and_pchip():
    polar = AeroPolar.from_user_table(config())
    assert list(polar.alpha) == [0,2,4]
    cl, cd, cm, source = polar.coefficients(1)
    assert .2 < cl < .5
    assert source == "INTERPOLATED"


def test_duplicates_rejected_by_default():
    cfg=config((0,0,2))
    with pytest.raises(ConfigError): validate_config(cfg)


def test_duplicates_can_be_averaged():
    cfg=config((0,0,2)); cfg["aero"]["average_duplicate_alpha"] = True
    validate_config(cfg)
    polar=AeroPolar.from_user_table(cfg)
    assert len(polar.points) == 2


def test_initial_throttle_range_is_validated():
    cfg = config()
    cfg["flightgear"] = {"initial_throttle": 1.01}
    with pytest.raises(ConfigError, match="initial_throttle"):
        validate_config(cfg)


def test_cfd_large_gap_is_not_silently_interpolated(tmp_path):
    csv_path = tmp_path / "cfd.csv"
    csv_path.write_text(
        "alpha_deg,CL,CD,Cm,status,iterations\n"
        "0,0.2,0.03,0.05,CONVERGED,500\n"
        "8,1.0,0.09,-0.1,CONVERGED,600\n"
    )
    with pytest.raises(ConfigError, match="silently bridged"):
        AeroPolar.from_cfd_csv(csv_path, max_gap_deg=4)


def test_cfd_questionable_points_can_form_polar(tmp_path):
    csv_path = tmp_path / "cfd.csv"
    csv_path.write_text(
        "alpha_deg,CL,CD,Cm,status,iterations\n"
        "-2,0.0,0.03,0.05,QUESTIONABLE,200\n"
        "2,0.4,0.04,0.02,QUESTIONABLE,200\n"
    )
    polar = AeroPolar.from_cfd_csv(csv_path, include_questionable=True)
    assert list(polar.alpha) == [-2, 2]


def test_configurable_cfd_poststall_is_marked(tmp_path):
    csv_path = tmp_path / "cfd.csv"
    csv_path.write_text(
        "alpha_deg,CL,CD,Cm,status,iterations\n"
        "8,1.0,0.09,-0.1,CONVERGED,500\n"
        "10,1.2,0.13,-0.15,CONVERGED,600\n"
    )
    polar = AeroPolar.from_cfd_csv(csv_path, poststall={"enabled": True, "alpha_end_deg": 14, "step_deg": 2})
    assert polar.reliable_bounds == (8, 10)
    assert [p.source for p in polar.points[-2:]] == ["ESTIMATED_POSTSTALL", "ESTIMATED_POSTSTALL"]
