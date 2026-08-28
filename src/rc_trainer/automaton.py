from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .errors import GenerationError


class _PID(ctypes.Structure):
    _fields_ = [
        ("Kp", ctypes.c_float), ("Ki", ctypes.c_float), ("Kd", ctypes.c_float),
        ("integral", ctypes.c_float), ("prev_error", ctypes.c_float),
        ("output_min", ctypes.c_float), ("output_max", ctypes.c_float),
        ("integral_limit", ctypes.c_float),
    ]


class _Orientation(ctypes.Structure):
    _fields_ = [("roll", ctypes.c_float), ("pitch", ctypes.c_float), ("yaw", ctypes.c_float)]


class _FlightPID(ctypes.Structure):
    _fields_ = [
        ("roll", _PID), ("pitch", _PID), ("yaw", _PID),
        ("setpoint", _Orientation),
        ("roll_output", ctypes.c_float), ("pitch_output", ctypes.c_float),
        ("yaw_output", ctypes.c_float),
    ]


def _controller_inputs(source_dir: Path) -> tuple[Path, Path, Path]:
    source = source_dir / "Core" / "Src" / "pid.c"
    include = source_dir / "Core" / "Inc"
    config = source_dir / "flight_config.json"
    for path in (source, include / "pid.h", include / "flight_types.h", config):
        if not path.exists():
            raise GenerationError(f"AutomatonAero controller input not found: {path}")
    return source, include, config


def build_native_controller(source_dir: str | Path, build_dir: str | Path) -> Path:
    """Compile the exact AutomatonAero PID C source into a macOS host library."""
    source_dir = Path(source_dir).expanduser().resolve()
    build_dir = Path(build_dir).expanduser().resolve()
    source, include, config_path = _controller_inputs(source_dir)
    config = json.loads(config_path.read_text())
    gains = config["pid"]
    signature = hashlib.sha256(
        source.read_bytes() + (include / "pid.h").read_bytes() +
        (include / "flight_types.h").read_bytes() + config_path.read_bytes()
    ).hexdigest()[:16]
    output = build_dir / f"libautomaton_pid_{signature}.dylib"
    if output.exists():
        return output
    build_dir.mkdir(parents=True, exist_ok=True)
    generated = build_dir / "generated"
    generated.mkdir(exist_ok=True)
    header = generated / "flight_config_generated.h"
    header.write_text(
        "#ifndef FLIGHT_CONFIG_GENERATED_H\n#define FLIGHT_CONFIG_GENERATED_H\n" +
        "\n".join(
            f"#define CONFIG_{axis.upper()}_{term.upper()} {float(gains[axis][term]):.9g}f"
            for axis in ("roll", "pitch") for term in ("kp", "ki", "kd")
        ) + "\n#endif\n"
    )
    compiler = shutil.which("clang") or shutil.which("cc")
    if not compiler:
        raise GenerationError("A native C compiler (clang or cc) is required for AutomatonAero SIL")
    command = [
        compiler, "-std=c11", "-O2", "-dynamiclib", "-fPIC",
        f"-I{include}", f"-I{generated}", str(source), "-o", str(output),
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise GenerationError(f"AutomatonAero host build failed: {result.stderr.strip()}")
    return output


class AutomatonController:
    """ctypes adapter for AutomatonAero's unmodified FlightPID implementation."""

    def __init__(self, source_dir: str | Path, build_dir: str | Path):
        library = build_native_controller(source_dir, build_dir)
        self.library_path = library
        self._lib = ctypes.CDLL(str(library))
        self._lib.FlightPID_Init.argtypes = [ctypes.POINTER(_FlightPID)]
        self._lib.FlightPID_SetSetpoint.argtypes = [
            ctypes.POINTER(_FlightPID), ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ]
        self._lib.FlightPID_Update.argtypes = [
            ctypes.POINTER(_FlightPID), ctypes.POINTER(_Orientation), ctypes.c_float,
        ]
        self._state = _FlightPID()
        self._lib.FlightPID_Init(ctypes.byref(self._state))

    @property
    def gains(self) -> dict[str, tuple[float, float, float]]:
        return {
            "roll": (self._state.roll.Kp, self._state.roll.Ki, self._state.roll.Kd),
            "pitch": (self._state.pitch.Kp, self._state.pitch.Ki, self._state.pitch.Kd),
        }

    def reset(self) -> None:
        self._lib.FlightPID_Init(ctypes.byref(self._state))

    def update(
        self, roll_rad: float, pitch_rad: float, yaw_rad: float,
        target_roll_rad: float, target_pitch_rad: float, target_yaw_rad: float,
        dt: float,
    ) -> tuple[float, float, float]:
        if not 0.0 < dt <= 0.1:
            raise ValueError("controller dt must be between 0 and 0.1 seconds")
        self._lib.FlightPID_SetSetpoint(
            ctypes.byref(self._state), target_roll_rad, target_pitch_rad, target_yaw_rad,
        )
        orientation = _Orientation(roll_rad, pitch_rad, yaw_rad)
        self._lib.FlightPID_Update(ctypes.byref(self._state), ctypes.byref(orientation), dt)
        return (
            float(self._state.roll_output), float(self._state.pitch_output),
            float(self._state.yaw_output),
        )


@dataclass
class SILResult:
    finite: bool
    initial_roll_deg: float
    initial_pitch_deg: float
    final_roll_deg: float
    final_pitch_deg: float
    final_speed_kt: float
    max_abs_roll_deg: float
    max_abs_pitch_deg: float
    library: str


def run_jsbsim_sil(
    manifest: dict, aircraft_path: str | Path, aircraft: str,
    duration_s: float = 20.0, initial_roll_deg: float = 15.0,
    initial_pitch_deg: float = 8.0, throttle: float = 0.3,
) -> SILResult:
    import jsbsim

    aircraft_path = Path(aircraft_path).resolve()
    loop_hz = float(manifest.get("loop_hz", 100.0))
    dt = 1.0 / loop_hz
    controller = AutomatonController(manifest["source_dir"], aircraft_path / ".controller-build")
    fdm = jsbsim.FGFDMExec(root_dir=".")
    fdm.set_aircraft_path(str(aircraft_path))
    fdm.set_engine_path(str(aircraft_path / aircraft / "Engines"))
    if not fdm.load_model(aircraft):
        raise GenerationError(f"JSBSim could not load aircraft {aircraft}")
    fdm.set_dt(dt)
    fdm["ic/h-sl-ft"] = 500.0
    fdm["ic/vc-kts"] = 35.0
    fdm["ic/gamma-deg"] = 0.0
    fdm["ic/phi-deg"] = initial_roll_deg
    fdm["ic/theta-deg"] = initial_pitch_deg
    fdm["ic/lat-gc-deg"] = 0.0
    fdm["ic/long-gc-deg"] = 0.0
    fdm["ic/psi-true-deg"] = 0.0
    if not fdm.run_ic():
        raise GenerationError("JSBSim controller SIL initial conditions failed")
    fdm["fcs/throttle-cmd-norm"] = throttle
    roll_sign = float(manifest.get("roll_output_sign", 1.0))
    pitch_sign = float(manifest.get("pitch_output_sign", -1.0))
    max_roll = abs(initial_roll_deg)
    max_pitch = abs(initial_pitch_deg)
    finite = True
    for _ in range(round(duration_s * loop_hz)):
        roll = float(fdm["attitude/phi-rad"])
        pitch = float(fdm["attitude/theta-rad"])
        yaw = float(fdm["attitude/psi-rad"])
        outputs = controller.update(roll, pitch, yaw, 0.0, 0.0, yaw, dt)
        fdm["fcs/aileron-cmd-norm"] = roll_sign * outputs[0]
        fdm["fcs/elevator-cmd-norm"] = pitch_sign * outputs[1]
        if not fdm.run():
            finite = False
            break
        values = [fdm["attitude/phi-deg"], fdm["attitude/theta-deg"], fdm["velocities/vtrue-fps"]]
        if not all(math.isfinite(float(value)) for value in values):
            finite = False
            break
        max_roll = max(max_roll, abs(float(values[0])))
        max_pitch = max(max_pitch, abs(float(values[1])))
    return SILResult(
        finite=finite, initial_roll_deg=initial_roll_deg, initial_pitch_deg=initial_pitch_deg,
        final_roll_deg=float(fdm["attitude/phi-deg"]),
        final_pitch_deg=float(fdm["attitude/theta-deg"]),
        final_speed_kt=float(fdm["velocities/vtrue-fps"]) * 0.592483801,
        max_abs_roll_deg=max_roll, max_abs_pitch_deg=max_pitch,
        library=str(controller.library_path),
    )


class FlightGearTelnet:
    def __init__(self, host: str, port: int, timeout: float = 2.0):
        self.socket = socket.create_connection((host, port), timeout=timeout)
        self.socket.settimeout(timeout)
        self.stream = self.socket.makefile("rwb", buffering=0)
        # FlightGear's property server waits for the first line before it emits
        # its prompt; an empty line performs a side-effect-free handshake.
        self.stream.write(b"\r\n")
        self._read_until_prompt()

    def _read_until_prompt(self) -> str:
        data = bytearray()
        while not data.endswith(b"/> "):
            chunk = self.socket.recv(4096)
            if not chunk:
                raise ConnectionError("FlightGear property server closed")
            data.extend(chunk)
        return data.decode(errors="replace")

    def command(self, command: str) -> str:
        self.stream.write((command + "\r\n").encode())
        return self._read_until_prompt()

    def get(self, path: str) -> float:
        response = self.command(f"get {path}")
        for line in response.splitlines():
            if " = " in line:
                value = line.split(" = ", 1)[1].split(" ", 1)[0].strip("'\"")
                return float(value)
        raise ValueError(f"Cannot parse FlightGear response for {path}: {response!r}")

    def set(self, path: str, value: float) -> None:
        self.command(f"set {path} {value:.9g}")

    def close(self) -> None:
        self.stream.close()
        self.socket.close()


def run_live_bridge(manifest: dict, host: str = "127.0.0.1", port: int = 5501) -> None:
    loop_hz = float(manifest.get("loop_hz", 100.0))
    dt = 1.0 / loop_hz
    controller = AutomatonController(manifest["source_dir"], Path(manifest["build_dir"]))
    deadline = time.monotonic() + 60.0
    connection = None
    while connection is None:
        try:
            connection = FlightGearTelnet(host, port)
        except OSError:
            if time.monotonic() >= deadline:
                raise GenerationError(f"FlightGear property server did not open on {host}:{port}")
            time.sleep(0.25)
    roll_sign = float(manifest.get("roll_output_sign", 1.0))
    pitch_sign = float(manifest.get("pitch_output_sign", -1.0))
    print(f"AutomatonAero controller connected at {loop_hz:g} Hz; gains={controller.gains}")
    next_tick = time.monotonic()
    try:
        while True:
            roll = math.radians(connection.get("/orientation/roll-deg"))
            pitch = math.radians(connection.get("/orientation/pitch-deg"))
            yaw = math.radians(connection.get("/orientation/heading-deg"))
            target_roll = math.radians(connection.get("/sim/rc-trainer/controller/roll-setpoint-deg"))
            target_pitch = math.radians(connection.get("/sim/rc-trainer/controller/pitch-setpoint-deg"))
            outputs = controller.update(roll, pitch, yaw, target_roll, target_pitch, yaw, dt)
            connection.set("/fdm/jsbsim/fcs/aileron-cmd-norm", roll_sign * outputs[0])
            connection.set("/fdm/jsbsim/fcs/elevator-cmd-norm", pitch_sign * outputs[1])
            connection.set("/sim/rc-trainer/controller/roll-output", outputs[0])
            connection.set("/sim/rc-trainer/controller/pitch-output", outputs[1])
            next_tick += dt
            time.sleep(max(0.0, next_tick - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        connection.set("/fdm/jsbsim/fcs/aileron-cmd-norm", 0.0)
        connection.set("/fdm/jsbsim/fcs/elevator-cmd-norm", 0.0)
        connection.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AutomatonAero controller bridge")
    parser.add_argument("manifest")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5501)
    args = parser.parse_args(argv)
    manifest = json.loads(Path(args.manifest).read_text())
    run_live_bridge(manifest, args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
