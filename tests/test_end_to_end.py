from __future__ import annotations

from pathlib import Path
import math

import jsbsim
import trimesh

from rc_trainer.generator import generate
from rc_trainer.outputs import _write_ac3d, _write_flightgear_model


def test_ac3d_visual_axis_conversion(tmp_path: Path):
    mesh = trimesh.Trimesh(
        vertices=[[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        faces=[[0, 1, 2]],
        process=False,
    )
    source = tmp_path / "aircraft.obj"
    mesh.export(source)
    target = tmp_path / "aircraft.ac"
    _write_ac3d(source, target)
    assert "-1 3 2" in target.read_text().splitlines()


def test_flightgear_control_surface_animation(tmp_path: Path):
    target = tmp_path / "aircraft-model.xml"
    pivots = {"elevator": {"center": (0.4, 0.0, 0.0), "axis": (0, 0, 1)}}
    cfg = {"controls": {"elevator": {"max_negative_deg": -30, "max_positive_deg": 30}}}
    _write_flightgear_model(target, "aircraft.ac", pivots, cfg)
    xml = target.read_text()
    assert "<object-name>elevator</object-name>" in xml
    assert "<property>/fdm/jsbsim/fcs/elevator-cmd</property>" in xml
    assert "<factor>30</factor>" in xml


def test_user_table_generation(tmp_path: Path):
    example = Path(__file__).parents[1] / "examples" / "user_table.yaml"
    output = tmp_path / "output"
    summary = generate(example, output)
    assert summary["vmax_equilibrium_mps"] > summary["stall_speed_mps"]
    expected = [
        "aero/aero_polar.csv", "propulsion/speed_sweep.csv",
        "propulsion/plots/thrust_drag_intersection.png", "reports/aircraft_report.txt",
        "jsbsim/MyRCPlane.xml", "flightgear/MyRCPlane/MyRCPlane-set.xml",
        "flightgear/MyRCPlane/MyRCPlane-keyboard.xml",
        "flightgear/MyRCPlane/MyRCPlane.nas",
        "flightgear/launch_flightgear.sh", "summary.json",
    ]
    for relative in expected:
        assert (output / relative).exists(), relative
    report = (output / "reports" / "aircraft_report.txt").read_text()
    assert "equilibrium maximum level-flight speed" in report
    assert "USER PROVIDED" in report
    assert "ANALYTICALLY ESTIMATED" in report
    set_xml = (output / "flightgear" / "MyRCPlane" / "MyRCPlane-set.xml").read_text()
    keyboard = (output / "flightgear" / "MyRCPlane" / "MyRCPlane-keyboard.xml").read_text()
    launcher = (output / "flightgear" / "launch_flightgear.sh").read_text()
    assert 'keyboard include="MyRCPlane-keyboard.xml"' in set_xml
    assert '<file>MyRCPlane.nas</file>' in set_xml
    assert '<view-number type="int">2</view-number>' in set_xml
    assert '<z-offset-m type="double">-7.0</z-offset-m>' in set_xml
    assert '<initial-throttle type="double">0</initial-throttle>' in set_xml
    assert '<key n="97">' in keyboard
    assert "rc_trainer.set_aileron(0.65)" in keyboard
    assert '<key n="356">' in keyboard
    assert '<key n="359">' in keyboard
    assert "rc_trainer.set_elevator(-0.55)" in keyboard
    assert "rc_trainer.adjust_throttle(0.10)" in keyboard
    startup = (output / "flightgear" / "MyRCPlane" / "MyRCPlane.nas").read_text()
    assert "/sim/signals/fdm-initialized" in startup
    assert 'initialize_throttle(20)' in startup
    assert 'view.setView(2)' in startup
    assert "/fdm/jsbsim/fcs/throttle-cmd-norm" in startup
    assert "--on-ground --vc=0" in launcher
    assert "--airport=BIKF --runway=02" in launcher
    assert 'RC_INITIAL_THROTTLE="${RC_INITIAL_THROTTLE:-0}"' in launcher
    assert "--altitude=" not in launcher
    model_xml = (output / "jsbsim" / "MyRCPlane.xml").read_text()
    assert '<max_steer unit="DEG">25</max_steer>' in model_xml
    assert "<x>-0.35</x>" in model_xml
    assert '<spring_coeff unit="LBS/FT">' in model_xml
    assert '<damping_coeff unit="LBS/FT/SEC">' in model_xml

    fdm = jsbsim.FGFDMExec(root_dir=".")
    fdm.set_aircraft_path(str(output / "flightgear"))
    fdm.set_engine_path(str(output / "flightgear" / "MyRCPlane" / "Engines"))
    assert fdm.load_model("MyRCPlane")
    fdm["ic/h-sl-ft"] = 500
    fdm["ic/vc-kts"] = 35
    fdm["ic/gamma-deg"] = 0
    fdm["ic/lat-gc-deg"] = 0
    fdm["ic/long-gc-deg"] = 0
    fdm["ic/psi-true-deg"] = 0
    assert fdm.run_ic()
    assert fdm.run()

    assert "propulsion/electric-thrust-lbs" in model_xml
    assert "piston_engine" not in model_xml
    fdm["fcs/throttle-cmd-norm"] = 0.5
    fdm["fcs/elevator-cmd-norm"] = -0.2
    forward_force_seen = False
    for _ in range(120):
        assert fdm.run()
        assert math.isfinite(fdm["velocities/vtrue-fps"])
        assert math.isfinite(fdm["attitude/theta-deg"])
        forward_force_seen |= fdm["propulsion/electric-thrust-lbs"] < -0.1
    assert forward_force_seen
    assert fdm["fcs/elevator-cmd"] == -0.2
