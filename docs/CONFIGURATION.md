# Configuration and assumptions

The aerodynamic mode is exactly one of `USER_TABLE` and `AUTO_CFD`.

`USER_TABLE` accepts equal-length `alpha_deg`, `CL`, `CD`, and `Cm` arrays.
Rows are sorted. Duplicate alpha values are rejected unless
`aero.average_duplicate_alpha: true`, in which case their coefficients are
averaged. Lookup uses PCHIP and the original baseline is never modified by
control effects.

`AUTO_CFD` requires `geometry.body_stl`, `wing_stl`, `tail_stl`, and
`misc_stl`. Component ownership is `BODY > WING > TAIL > MISC`. Intersections
are diagnosed, repair actions are reported, boolean union is attempted, and a
non-discarding multi-shell fallback is available. The case uses +x forward, +y
right, +z up. Since the aircraft is stationary, alpha 0 flow is in -x;
positive alpha adds a +z freestream component. Verify this convention with a
low-positive-alpha run for every new geometry.

STL coordinates are interpreted as metres. For `AUTO_CFD`, reference area,
span, and mean chord are derived from the transformed wing STL by default:

```yaml
reference: {source: geometry}
```

Area is the horizontal wing planform projection, span is its y extent, and
mean chord is area/span. To retain measured values instead, set
`reference.source: user` and supply `area_m2`, `span_m`, and `chord_m`; a
greater-than-20% geometry discrepancy is reported. If an inertia tensor is
absent, component meshes and either complete `component_mass` values or
prominently reported default fractions are used to estimate inertia about the
supplied CG.

For millimetre CAD exports and half-models, transformations are explicit:

```yaml
geometry:
  scale_to_m: 0.001
  flip_x: true
  mirror_y_components: [body, wing, tail]
```

`flip_x` converts CAD models whose +x axis points aft to the documented
aerodynamic +x-forward convention. CG coordinates must be supplied in the
transformed coordinate frame.

## Mesh resolution

Select one of four presets:

```yaml
cfd:
  mesh_level: nominal  # preview, coarse, nominal, or fine
```

All presets use a coarse far-field block, a `searchableBox` around the
aircraft, distance refinement near its surface, and the finest cells only at
the aircraft wall. On the supplied geometry, `nominal` is calibrated to
184,876 cells (approximately the 190k target); STL changes will alter the exact
count. The previous mesh contained about 947k cells. `mesh_stats.json` and
`log.mesh.txt` record the actual count and quality. A full geometry domain is
used so the mesh remains suitable for future sideslip/yaw work. Supplying only
half the aircraft without a symmetry boundary is not valid.

Run CFD with:

```bash
rc-trainer generate aircraft.yaml --run-cfd
```

The tool probes the initialization script inside `opencfd/openfoam-default`
before use. It meshes once, changes the freestream for each AoA, and labels each
coefficient series by rolling-window convergence. Failed points are excluded;
questionable points require `cfd.include_questionable: true`.

The solver runs in configurable MPI parallelism with `cfd.processors`. It runs
in `convergence.check_interval` chunks, stopping a point as soon as the rolling
CL/CD/Cm ranges and `residual_max` gate pass. The closed-surface statement and
`checkMesh`'s `Mesh OK` result are mandatory. Positive AoA uses a +z component
in the relative freestream; this was verified on the supplied geometry by an
increase in CL from 0° to +4°.

Propellers use conventional `diameter x pitch` inches, including decimals such
as `13x6.5`. `measured_rpm` overrides KV-based RPM. Static thrust and power use
`TOTAL` scope by default; set `static_thrust_scope: PER_PROP` or
`power_scope: PER_PROP` for per-propeller values. This prevents accidental
double counting with `prop_count`.

Measured static thrust has priority, followed by supplied static thrust. If
neither is present, the low-confidence fallback uses
`static_thrust_coefficient` (default 0.10) in
`T = CT · rho · n² · D⁴` per propeller and labels the result `ESTIMATED`.

The simplified thrust curve goes to zero at estimated practical pitch speed and
is capped by shaft power. Maximum level-flight speed is always the highest
root of thrust minus drag between stall and zero-thrust speed. It is never set
equal to propeller pitch speed.

## RC transmitter mapping in FlightGear

Connect a USB transmitter recognized by macOS as a joystick. In FlightGear,
open **Settings → Joystick Configuration**, calibrate it, then map roll to
`/controls/flight/aileron`, pitch to `/controls/flight/elevator`, yaw to
`/controls/flight/rudder`, and throttle to `/controls/engines/engine/throttle`.
All axes use normalized -1..+1 commands (throttle normally 0..1). Reverse axes
in FlightGear where required. Start with:

```bash
output/flightgear/launch_flightgear.sh
```

The launcher starts on runway 02 at BIKF. Set the initial throttle in YAML with
`flightgear.initial_throttle` from `0.0` to `1.0`; it defaults to `0.0`. You can
override it for one launch without regenerating:

```bash
RC_INITIAL_THROTTLE=0.25 output/flightgear/launch_flightgear.sh
```

W/S change throttle in 10% steps. A/D or Left/Right control roll, Q/E controls
rudder, and Up/Down controls pitch.

When STL geometry is supplied, the generated FlightGear aircraft starts in an
RC-scale Chase View. Trailing regions are separated into highlighted aileron,
elevator, and rudder objects and animated from the actual JSBSim commands. The
separation is inferred from geometry; dedicated control-surface STL components
would be required for exact hinge seams on an unusual layout.
