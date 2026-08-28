from __future__ import annotations

import math

import pytest

from rc_trainer.aero import AeroPolar
from rc_trainer.errors import ConfigError
from rc_trainer.propulsion import PropulsionModel, parse_propeller, solve_performance


def base_config():
    return {
        "mass": {"total_kg": 3.4},
        "reference": {"area_m2": .448, "span_m": 1.6, "chord_m": .28},
        "aero": {"mode": "USER_TABLE"},
        "aero_table": {
            "alpha_deg": [-10,-8,-6,-4,-2,0,2,4,6,8,10,12,14,16],
            "CL": [-.6,-.45,-.3,-.15,.05,.3,.7,.9,1.08,1.22,1.33,1.4,1.38,1.2],
            "CD": [.1,.075,.055,.043,.034,.03,.05,.06,.078,.1,.13,.175,.24,.34],
            "Cm": [.15,.13,.11,.09,.07,.05,.01,-.03,-.07,-.11,-.15,-.18,-.21,-.23],
        },
        "propulsion": {
            "propeller": "13x7", "prop_count": 1, "static_thrust_N": 40,
            "motor": {"kv_rpm_per_v": 1100, "battery_voltage_loaded_v": 14.8},
            "rpm_efficiency": .85, "pitch_speed_efficiency": .8,
            "thrust_curve_exponent": 1.5, "max_electrical_power_W": 1000,
            "motor_efficiency": .85, "esc_efficiency": .97,
        },
    }


@pytest.mark.parametrize("text,d,p", [("10x6",10,6),("13x6.5",13,6.5),("16X10",16,10),("12×8",12,8)])
def test_propeller_notation(text, d, p):
    designation, diameter, pitch = parse_propeller({"propeller": text})
    assert designation == text
    assert diameter == pytest.approx(d * .0254)
    assert pitch == pytest.approx(p * .0254)


def test_measured_rpm_has_priority():
    cfg = base_config(); cfg["propulsion"]["measured_rpm"] = 12500
    model = PropulsionModel(cfg)
    assert model.rpm.value == 12500
    assert "MEASURED" in model.rpm.source


def test_thrust_curve_endpoints_and_power_limit():
    model = PropulsionModel(base_config())
    assert model.thrust_at(0)[0] == pytest.approx(40)
    assert model.thrust_at(model.zero_thrust_speed.value)[0] == pytest.approx(0)
    for v in (5, 10, 20):
        thrust, _ = model.thrust_at(v)
        assert thrust * v <= model.shaft_power.value + 1e-9


def test_multiple_propeller_scope():
    cfg = base_config(); cfg["propulsion"].update(prop_count=2, static_thrust_scope="PER_PROP", power_scope="PER_PROP")
    model = PropulsionModel(cfg)
    assert model.static_thrust.value == 80
    assert model.electrical_power.value == 2000


def test_equilibrium_is_physical():
    cfg = base_config(); polar = AeroPolar.from_user_table(cfg); result = solve_performance(cfg, polar)
    assert result.status == "VALID"
    assert result.equilibrium is not None
    assert result.stall_speed_mps.value < result.vmax_mps.value < result.zero_thrust_speed_mps.value
    assert result.equilibrium.thrust_n == pytest.approx(result.equilibrium.drag_n, abs=.02)
    assert polar.cl_bounds[0] <= result.equilibrium.required_cl <= polar.cl_bounds[1]


def test_highest_valid_speed_is_fallback_without_equilibrium():
    cfg = base_config()
    cfg["aero_table"] = {
        "alpha_deg": [-2, 0, 2], "CL": [.4, .5, .6],
        "CD": [.03, .04, .05], "Cm": [.05, .03, .01],
    }
    result = solve_performance(cfg, AeroPolar.from_user_table(cfg))
    assert result.equilibrium is None
    assert result.vmax_mps is not None
    assert "HIGHEST VALID SWEEP SPEED" in result.vmax_mps.source
    assert any("highest valid speed" in warning for warning in result.warnings)


def test_bad_prop_rejected():
    with pytest.raises(ConfigError): parse_propeller({"propeller": "fast prop"})


def test_empirical_static_thrust_is_lowest_priority_fallback():
    cfg = base_config()
    del cfg["propulsion"]["static_thrust_N"]
    model = PropulsionModel(cfg)
    assert model.static_thrust.value > 0
    assert "ESTIMATED" in model.static_thrust.source
