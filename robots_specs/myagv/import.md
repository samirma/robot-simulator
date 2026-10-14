# myAGV — MuJoCo import notes

`model.xml` in this folder is a **derived model, not manufacturer-provided**. Elephant
Robotics publishes no MJCF for the myAGV (Raspberry Pi 2023); the model is converted from the
official URDF and extended with the elements the URDF lacks but the real robot and its
interface need. This file records the sources, the conversion, every adaptation and every
estimate.

## Sources

| What | Source | Revision |
| --- | --- | --- |
| URDF `myAGV.urdf` (sha256 `afdac8fa…43e7`) and COLLADA meshes `urdf/myagv_base.dae`, `urdf/myagv_up.dae` (`urdf/myagv_all.dae` is referenced only inside a commented-out block, so it is not fetched) | <https://github.com/elephantrobotics/myagv_ros> `myagv_urdf/urdf/` | `c71f3cc574e5ed1973a925238eabe88662cfa701` (branch `myagv_ros_2023Pi`) |
| Sensor mounts (camera frame, IMU, laser) | same repo, `myagv_odometry/launch/myagv_active.launch` L9-11 | same |
| Camera lens position (estimate): the camera window in the chassis front face | same repo, `myagv_urdf/urdf/myagv_base.dae` | same |
| Camera distortion vector of the vendor's ArUco script (recorded, not applied; see Sensors) | same repo, `simple_navigation_goals/scripts/aruco_detector.py` L16-L17 | same |
| Weight 4.16 kg, max speed 0.9 m/s, mecanum wheels, camera 5 MP / 65°, dimensions 331.15 × 230 mm | <https://github.com/elephantrobotics/myAGV-docs> `MYAGV_PI_2023_EN/2-ProductFeature/2.1-MachineSpecification.md`, `2.3-MechanicalStructureParameter.md` (drawing `resources/2-ProductFeature/2.3/structure_param.png`) | `2510f8a3bd399823dd82088a92b1b2ee62d6d130` |
| Lidar YDLIDAR X2L figures | same docs repo, `3-UserNotes/3_hardware.md` L3-9 and `resources/3-UserNotes/FAQ/hardware_1.png` | same |
| Product photos of the front: one lens in the chassis front face, below the top plate (third party, not manufacturer documentation) | CNX Software article of 2023-11-30, `ros.yml` source `cnx_myagv_2023` | archived copy [20231130083300](https://web.archive.org/web/20231130083300/https://www.cnx-software.com/2023/11/30/myagv-2023-four-wheel-mobile-robot-raspberry-pi-4-jetson-nano/), retrieved 2026-10-14 |

`package://myagv_urdf/` resolves to this folder (`robots_specs/myagv/`), so the URDF's meshes
live at `robots_specs/myagv/urdf/*.dae`. MuJoCo reads no COLLADA:
`robots_specs/tools/fetch_meshes.py` derives, under `derived_meshes/urdf/` (units applied: the
files are in inches, `<unit meter="0.0254">`, `Z_UP`; every node transform composed):

* `myagv_base.dae.m<k>.obj` / `myagv_up.dae.m<k>.obj` + `*.dae.mtl` — the **visual** meshes,
  one OBJ per COLLADA material with the file's own normals and texture coordinates, and an MTL
  with each material's own diffuse colour, opacity and texture (derived adaptation: MuJoCo
  applies one material per mesh geom, so a multi-material mesh becomes one geom per material).
  No collision STL is derived: this model's collision geometry is boxes.

All are hashed in `robots_specs/meshes.sha256`.

## Conversion steps

1. Fetch the meshes: `python3 robots_specs/tools/fetch_meshes.py myagv`.
2. Generate the model: `python3 robots_specs/tools/models/myagv.py >
   robots_specs/myagv/model.xml`. It is deterministic. Its figures are the constants at its
   top and the literals in the XML it writes (contact, joint and actuator figures, collision
   boxes, inertial positions); each is sourced below or listed as an estimate: the documented
   figures do not determine the model alone.
3. What it does:
   * URDF link `base_footprint` → top body `base_footprint` with `<freejoint name="root"/>`,
     visual mesh `myagv_base` at the URDF visual origin (identity).
   * URDF joint `base_up` (continuous, axis z, origin identity) → hinge `base_up`; link
     `base_up` → body `base_up` with visual mesh `myagv_up`.
   * **Appearance (derived adaptation):** each visual geom uses its COLLADA material's own
     colour, as RViz shows a mesh that carries materials. Both pinned `.dae` files carry a
     single material, `a0000000-…` (diffuse `0.980392 0.980392 0.980392 1`, emission
     `0 0 0 1`, opaque, no texture; each file's effect, L69-L81), so each is one OBJ
     part in near-white, and its MuJoCo material is that colour with nothing added (no
     emission). The URDF `<material name="black">`
     (rgba `0.7 0.7 0 1`, `0.7 0.5 0 0.5` in the commented-out block) applies only to meshes
     without materials, so it is not used. The
     real myAGV Pi 2023 is a mid-grey chassis with dark mecanum rollers and white hubs
     (docs `resources/1-ProductIntroduction/README/PI-main.png`); the official meshes carry no
     such colours, and none are invented here. The rollers are collision geoms (group 3), which
     the scene cameras do not render, and carry no colour of their own (MuJoCo's default).
   * The URDF has no inertials, collision geometry, wheels or sensors: all added below.
4. Validate: `mujoco.MjModel.from_xml_path("robots_specs/myagv/model.xml")` loads
   (nq 60, nv 59, nu 4, 56 bodies, 1 camera, total mass 4.160 kg), and the drive check below.

## Adaptations

### robot_description vs model

The boot's `robot_description` is `myAGV.urdf` unchanged. Differences:

* **`base_up` locked.** The URDF makes the top plate a *continuous* joint; the real plate is
  rigid and `joint_state_publisher` only ever publishes 0 for it. The model keeps the joint
  (same name, axis, zero) so the wire's `/joint_states` and `/tf` have a joint to report, and
  locks it at 0 with `<equality><joint joint1="base_up" polycoef="0 0 0 0 0"/>`.
* **Added bodies** (not in `robot_description`, never on the wire): four wheels with rollers,
  `camera_link` body with the camera, `laser_frame` and `imu_link` sites.

### Wheels and mecanum rollers (contact the source lacks)

The URDF has no wheels; the official mesh `myagv_base.dae` contains four identical wheel
instances. Measured on that mesh (converted to metres, in `base_footprint`):

| wheel | centre x | centre y | centre z |
| --- | --- | --- | --- |
| front left | 0.1124 | 0.09455 | 0.0400 |
| front right | 0.1124 | −0.10295 | 0.0400 |
| rear left | −0.1014 | 0.09455 | 0.0417 |
| rear right | −0.1014 | −0.10295 | 0.0417 |

Diameter 0.080 m, width 0.0315 m. Hence wheel radius r = 0.040, half wheelbase
lx = 0.1069, half track ly = 0.09875, wheel-centre centroid (0.0055, −0.0042). The CAD
assembly is tilted by ~0.45° (rear wheels 1.7 mm higher); the model puts all four hubs at
z = r so the chassis stands level — the visual mesh therefore sits 0.45° nose-down.
These are **estimates from the CAD mesh**; the manufacturer publishes no wheel figures, and
the drawing gives only overall dimensions (331.15 × 230 mm; mesh 314 × 229 mm, the difference
being the rear screen bracket not in the mesh).

Each wheel is a body at its hub with hinge `<wheel>_joint` (axis +y, positive = rolling
forward) and a `<velocity>` actuator of the same name (rad/s). Mecanum behaviour is modelled
physically, not kinematically: each wheel carries **12 passive rollers**, each a body with a
free hinge about the roller axis and a capsule (radius 0.012 m) whose axis is tilted 45°
between the rolling direction and the axle, at 0.028 m from the hub axis. The capsule
half-length, 0.028·tan(7.5°)·√2 = 5.2 mm, makes the rolling envelope flat to within 0.24 mm
(the capsule tips carry the wheel between rollers). Roller handedness (roller axis at the
ground contact, in the base x-y plane): front-left and rear-right along (1, −1), front-right
and rear-left along (1, 1) — the "X" arrangement that realises the standard mixing recorded
in `ros.yml` `motions[drive].kinematics`:

    w_fl = (vx − vy − (lx+ly)·wz)/r   w_fr = (vx + vy + (lx+ly)·wz)/r
    w_rl = (vx + vy − (lx+ly)·wz)/r   w_rr = (vx − vy + (lx+ly)·wz)/r

The MCU firmware that performs this mixing on the real robot is not published; the mixing
and its constants are estimates. The base moves only through roller–ground contact.

Actuators (estimates): `kv = 0.3 N·m·s/rad`, `forcerange ±1.5 N·m`, `ctrlrange ±22.5 rad/s`
(= manufacturer max speed 0.9 m/s / r). Wheel joint damping 0.001 and **armature 0.001 kg·m²**,
an order-of-magnitude estimate of the planetary gear motor's rotor inertia reflected through
its gearbox (rotor inertia × gear ratio²; Elephant Robotics publishes neither figure). It also
keeps the wheel velocity servos stable under explicit Euler integration, MuJoCo's default,
which the RoboCasa scenes run (the MolmoSpaces and `test` scenes set `implicitfast`): Euler
applies the servo's velocity feedback explicitly and is stable only while kv·dt/M < 2, M being
the wheel's inertia about its axle (hub, rollers and armature). With this armature
M = 1.07e-3 kg·m², so kv·dt/M = 0.56 at the 2 ms timestep and 1.12 at 4 ms. An armature of 1e-4
would give M = 1.73e-4 kg·m² and 3.47: under Euler the wheel torques then flip sign almost every
step, often at the ±1.5 N·m limit, and the wheels over-spin to 34 rad/s (22.5 commanded at
most), so odometry computed from wheel speeds over-reports. Roller damping 1e-5, armature 1e-6
(numerical, for stability).

### Mass and inertia (estimates except the total)

| body | mass kg | basis |
| --- | --- | --- |
| whole robot | 4.160 | manufacturer (docs 2.1) |
| each wheel hub | 0.070 | estimate |
| each roller (×48) | 0.004 | estimate |
| `base_up` top plate | 0.300 | estimate |
| `base_footprint` chassis | 3.388 | remainder of 4.16 |

Inertias are solid-box/cylinder approximations of the mesh extents (chassis box
0.31 × 0.20 × 0.08 m centred at (0.0055, −0.0042, 0.055); top plate 0.31 × 0.20 × 0.04 m
centred at (0.0065, −0.004, 0.11); each hub a solid cylinder of radius 0.03 m, inside the
rollers, and the wheel width; each roller from its capsule).

### Collision geometry (estimate)

The URDF has none. Two boxes fitted to the meshes: chassis `(0.0065, −0.004, 0.0555)` half
sizes `(0.155, 0.080, 0.0355)` (bottom 20 mm above the floor, like the mesh's lower shell),
top plate `(0.0065, −0.004, 0.1115)` half `(0.155, 0.100, 0.0205)`. Only the rollers touch
the floor. Robot collision geoms are `contype="1" conaffinity="0"`: they collide with the
scene but never with each other (no roller–roller or roller–chassis contact).

### Contact and joint figures (estimates)

No source gives a friction, compliance or loss figure for the myAGV; each value below is an
estimate (listed again under "Estimates"):

* **Rollers:** `condim="3"`, `friction="1.0 0.005 0.0001"`, MuJoCo's default contact written
  out: the rollers' material and friction are in no source, so MuJoCo's default sliding
  friction 1.0 is kept. The torsional (0.005) and rolling (0.0001) coefficients act only at
  condim 4 or 6, so here only sliding friction is modelled (a roller's rolling resistance is
  its joint damping). MuJoCo gives a contact the
  larger condim and the larger coefficients of the two geoms (equal priority), so on a scene
  surface with a lower coefficient the rollers' 1.0 governs; the drive check below uses a floor
  of 1.0.
* **Chassis and top-plate boxes:** `condim="3"`, sliding friction 0.8 (torsional and rolling
  as above). They touch the scene only in a collision (their bottom is 20 mm above the floor),
  so the value enters no drive figure.
* **Solver parameters:** the model sets no `solref`, `solimp`, `margin`, `gap`, `priority` or
  `solmix`, on geoms, joints or the `base_up_locked` equality, so MuJoCo's defaults apply
  (`solref 0.02 1`, `solimp 0.9 0.95 0.001 0.5 2`, margin and gap 0): no source gives the
  rollers' compliance. At rest they give the 0.2 mm contact penetration reported below.
* **Joints:** wheel damping 0.001 N·m·s/rad (the gear train's losses are in no source; it
  costs the velocity servo 0.001/0.3 = 0.3 % of the commanded speed in steady state) and
  armature 0.001 kg·m² (above); roller damping 1e-5 N·m·s/rad, armature 1e-6 kg·m² (about four
  times a roller's own inertia about its axis, 2.5e-7 kg·m²) and frictionloss 0: numerical,
  for stability; `base_up` and the free joint have none.

### Sensors

* **Camera** `camera_link`: pose from the boot's `base2camera_link` static transform
  (`xyz 0.13 0 0.131`, rpy 0; myagv_active.launch L9) — the frame the image carries
  (`_camera_frame_id:=camera_link`). The camera looks along +x of `camera_link` (MuJoCo
  `xyaxes="0 -1 0 0 0 1"`), rpy 0 as the boot's frame. Its lens is offset
  `pos="0.032 -0.004 -0.061"` within that body, at the camera's recorded mount
  `(0.162, -0.004, 0.070)` in `base_footprint` (`ros.yml` `sensors.cameras`, basis
  **estimate**): the camera window of the official chassis mesh `myagv_base.dae`, a 6.25 mm
  round hole through the chassis front face (x 0.1619 there; the face's only opening) centred
  at y −0.0042, z 0.0699, on the mesh's centre line (its wheel-centre centroid is at y −0.0042
  too), with the lens flush with the face, rounded to the millimetre. The docs place the
  camera "in front of myagv" (docs `3-UserNotes/2_software.md` L100), and published photos of
  the front show one small lens centred on the chassis front face, below the top plate
  (the product photos of the CNX Software article of 2023-11-30, `ros.yml` source
  `cnx_myagv_2023`, at its [archived copy](https://web.archive.org/web/20231130083300/https://www.cnx-software.com/2023/11/30/myagv-2023-four-wheel-mobile-robot-raspberry-pi-4-jetson-nano/);
  the docs' own product photos, `PI-main.png` and `banner-agv-2.png`, show the rear, with
  the LED strip, charging jack, port recess and screen). No source gives the lens depth behind
  the window or a tilt. The boot's `camera_link` transform stays at `(0.13, 0, 0.131)` and the
  body keeps that pose; it lies 1 mm above the top face of the top plate mesh `myagv_up`
  (z 0.130 from x 0.13 to 0.15), 61 mm above the window. A lens there sees the top plate
  fill the image below row 272 (43% of it), which the real camera, in the chassis front face
  below the plate, does not see.
  From the window no part of the robot is in the field of view: the top plate's front edge
  (x ≤ 0.1622, 45 mm above the lens) and the wheels (x ≤ 0.1524) do not reach ahead of
  the face. The vendor launch starts no camera driver; the camera streams come
  from the approved community camera boot, the pinned usb_cam 0.3.7 (commit `addab4a6…`) run
  beside it — approved, not manufacturer-provided, and served (`camera_boot` in `ros.yml`,
  its rows marked `camera_boot: true`). `resolution="640 480"` follows that boot's driver defaults
  (640x480, 30 Hz, rgb8); `fovy = 41.8379273°` is an **estimate**: the manufacturer states a 65° viewing angle
  without an axis; taken as the image diagonal it gives f = 627.87 px (hfov 54.01°, vfov 41.84°;
  the generator computes fovy from the 65° unrounded, `CAM_FOVY`), consistent
  with the vendor's own approximation f = image width in `aruco_detector.py`
  ([L27-L30](https://github.com/elephantrobotics/myagv_ros/blob/c71f3cc574e5ed1973a925238eabe88662cfa701/simple_navigation_goals/scripts/aruco_detector.py#L27-L30)).
  The CSI module's real intrinsics are not published.
  **Vendor distortion vector (recorded, not applied):** the same script, which reads the camera
  through OpenCV as `VideoCapture(0)` (L12-L14), sets
  `dist_coeffs = [0.341360787, -2.52114260, -0.00128012469, 0.00670503562, 2.57018]`
  (OpenCV order k1, k2, p1, p2, k3;
  [L16-L17](https://github.com/elephantrobotics/myagv_ros/blob/c71f3cc574e5ed1973a925238eabe88662cfa701/simple_navigation_goals/scripts/aruco_detector.py#L16-L17))
  and passes it with its approximate camera matrix to its marker pose estimate and axis
  drawing (L126-L132). Neither the model nor the interface applies it: the camera boot loads no
  calibration (usb_cam's `camera_info_url` empty), so the CameraInfo it publishes is
  uncalibrated, with an empty distortion model and D (`ros.yml` `sensors.cameras`), and the
  simulated one is the same; the vector is the vendor script's own, paired there with the
  approximate camera matrix (f = image width, principal point at the image centre) rather than
  the matrix it was fitted with, and no source gives that matrix, the image size or the method
  of the calibration it came from (distortion coefficients hold only with the intrinsics they
  were fitted with); and the MuJoCo camera renders an ideal pinhole image, so the simulated
  images carry no lens distortion.
* **Lidar** site `laser_frame`: `base2laser_link` (`xyz 0.065 0 0.08`, yaw π; launch L11).
  The mesh's lidar head centre (x ≈ 0.071, z ≈ 0.105 top) agrees within a few mm in x.
* **IMU** site `imu_link`: `base2imu_link` (origin, roll 3.14159, pitch 3.14159; launch L10),
  the launch's literal angles composed as tf composes them (fixed axes, Rz Ry Rx) and written as
  a quaternion (`rpy_quat` in the generator): MuJoCo's `euler` turns about moving axes, which
  for two angles of 3.14159 rad (not π) would differ from the boot's frame by 7.5e-6 rad.

## Model figures: manufacturer versus estimate

Manufacturer: total mass 4.16 kg, max speed 0.9 m/s, mecanum wheels, 65° camera, X2L lidar
figures, overall dimensions. Source (exact): URDF joint/visuals, sensor frame poses. Estimates:
wheel radius/positions (from the official mesh), mixing, masses split, inertias, collision
boxes, actuator gains and limits, wheel armature (geared-motor rotor inertia), camera
field-of-view axis, camera lens position (the official mesh's camera window), roller
geometry, contact (friction, condim, MuJoCo's default solver parameters) and joint damping,
roller armature and frictionloss ("Contact and joint figures").

## Estimates (not manufacturer data)

Interface values the pinned sources leave to the hardware:

* **`/Voltage` = 12.0 V**: the battery level is not modelled; a nominal 12 V pack is taken.
* **`/voltage_backup` = 0.0**: no backup battery is modelled.
* The units of the raw MCU IMU values are those `ros.yml` records as estimates (deg/s,
  m/s²).

Model figures are listed under "Model figures: manufacturer versus estimate". Below are the
joint, contact and solver figures no source gives (the two armatures also chosen for numerical
stability):

* **Wheel joint armature 0.001 kg·m²**: the geared motor's reflected rotor inertia, which no
  vendor source gives. It keeps the wheel velocity servos stable under MuJoCo's default
  explicit Euler integrator, which the RoboCasa scenes run (kv·dt/M = 0.56 at 2 ms, 1.12 at
  4 ms, below the limit of 2; "Wheels and mecanum rollers" above).
* **Roller joint armature 1e-6 kg·m², damping 1e-5 N·m·s/rad, frictionloss 0**: numerical, for
  stability of the 48 light passive rollers (the armature about four times a roller's own
  inertia about its axis); the rollers' bearings are in no source.
* **Wheel joint damping 0.001 N·m·s/rad**: the gear train's losses are in no source; it costs
  the velocity servo 0.3 % of the commanded speed in steady state.
* **Roller contact `condim="3"`, `friction="1.0 0.005 0.0001"`**: MuJoCo's default contact,
  written out; the rollers' material and friction are in no source. Only sliding friction acts
  at condim 3; a contact takes the larger condim and coefficients of its two geoms.
* **Chassis and top-plate contact `condim="3"`, `friction="0.8 0.005 0.0001"`**: no source; the
  boxes touch the scene only in collisions, never the floor while driving.
* **`solref`, `solimp`, `margin`, `gap` (geoms, joints, the `base_up_locked` equality)**: not
  set, MuJoCo's defaults (`0.02 1`, `0.9 0.95 0.001 0.5 2`, 0, 0); no source gives the rollers'
  compliance.

## Drive check (scratch scene: this model + a floor plane, friction 1.0; Euler and implicitfast)

`model.xml` sets no `<option>`, so loaded as it is (`from_xml_path`, or `MjSpec.from_file` plus
a floor plane, as here) it runs MuJoCo's default explicit Euler integrator, as the RoboCasa
scenes do; the check is run under it and again with `implicitfast`, which the MolmoSpaces and
`test` scenes set. Settle 1 s from `home`, command the recorded mixing for the stated time,
then zero wheel speeds. Displacement in the start body frame at the zero command (timestep
0.002 s, MuJoCo 3.5.0):

| command | expected | Euler (default) | implicitfast | after stop (Euler) |
| --- | --- | --- | --- | --- |
| vx +0.2 m/s, 2 s | dx +0.400 | dx +0.393, dy 0.000, dyaw 0.000 | dx +0.393, dy 0.000, dyaw 0.000 | coasts 5 mm, 0.0014 m/s after 0.5 s |
| vx −0.2 m/s, 2 s | dx −0.400 | dx −0.393 | dx −0.393 | coasts 5 mm |
| vy +0.2 m/s, 2 s | dy +0.400 | dy +0.387, dx 0.000, dyaw 0.000 | dy +0.387, dx 0.000, dyaw +0.001 | coasts 6 mm, 0.0019 m/s after 0.5 s |
| vy −0.2 m/s, 2 s | dy −0.400 | dy −0.387 | dy −0.387 | coasts 6 mm |
| wz +0.5 rad/s, 2 s | dyaw +1.000 | dyaw +0.971, drift 6 mm | dyaw +0.973, drift 6 mm | turns 0.008 rad more, 0.009 rad/s after 0.5 s |
| wz −0.5 rad/s, 2 s | dyaw −1.000 | dyaw −0.971 | dyaw −0.973 | turns 0.008 rad more |
| vx +0.5 m/s, 1 s | dx +0.500 | dx +0.478 | dx +0.479 | coasts 18 mm |
| vx = vy = 0.2 m/s, 2 s | (0.400, 0.400) | (0.389, 0.387) | (0.388, 0.387) | coasts 5 mm |
| vx +0.9 m/s, 0.5 s | dx +0.450 | dx +0.387 | dx +0.386 | coasts 58 mm (0.445 m in all), 0.0016 m/s after 0.5 s |
| vx −0.9 m/s, 0.5 s | dx −0.450 | dx −0.387 | dx −0.386 | coasts 57 mm |

Under implicitfast the coasting distances agree with Euler's within 1 mm (2 mm from 0.9 m/s).
Under both integrators the wheel speeds stay inside the commanded range (22.5 rad/s at
0.9 m/s). At rest the chassis stays level (root z −0.2 mm contact penetration); while driving
the height varies by at most 1.0 mm. Results at timestep 0.001 and 0.004 s agree with these
within 1% under both integrators, and MuJoCo 3.3.1 (the version RoboCasa pins) gives the same
figures within 3 mm and 0.002 rad.

`ros.yml` records the drive tolerances as `{relative: 0.10, absolute: 0.02}` m for the
displacement and `{relative: 0.10, absolute: 0.05}` rad for the rotation; each bounds
|measured − commanded| by max(0.10·|commanded|, absolute). Its displacement figure is the
displacement "reported by /odom after a timed /cmd_vel", against the commanded velocity ×
duration: the displacement once the drive has ended, coasting after the stop included (the
last column). Every row above is within it, both at the zero command and at rest after the
stop, except vx ±0.9 m/s for 0.5 s: at the zero command dx ±0.387 m is 0.063 m short of the
commanded 0.450 m, outside the bound max(0.045, 0.02) = 0.045 m; only after coasting 57-58 mm,
at ±0.444-0.445 m (error 0.005-0.006 m), is it within the tolerance the record applies.

## Interface adaptations (what the simulated wire does differently)

* **The tf `static_transform_publisher` mounts run on a fixed schedule.** The boot's three tf
  (1.13.2) `static_transform_publisher` nodes, `/base2camera_link` and `/base2imu_link` every
  50 ms and `/base2laser_link` every 10 ms
  ([`myagv_active.launch` L9-L11](https://github.com/elephantrobotics/myagv_ros/blob/c71f3cc574e5ed1973a925238eabe88662cfa701/myagv_odometry/launch/myagv_active.launch#L9-L11)),
  send their transform and then sleep one full period (the launches give yaw, pitch and roll,
  so the program's `argc == 10` branch runs,
  [`static_transform_publisher.cpp` L93-L116](https://github.com/ros/geometry/blob/86618c7f902ef17b91bfb414652b3a82f7a40d67/tf/src/static_transform_publisher.cpp#L93-L116)),
  so each runs slower than its period by whatever a send and a wake-up cost. In the simulator's
  Docker VM the stock program oversleeps: `/base2laser_link`, the 100 Hz edge, was measured at
  86.5 Hz, outside the ±10 % the simulator specification (§5) allows a recorded rate. The wire
  therefore serves the three nodes with a stand-in that sends the same transforms on a fixed
  schedule at the recorded periods. Frames, stamps (the send time plus one period, as the stock
  program future-dates them) and the recorded rates (20, 20 and 100 Hz, `ros.yml` `tf`) are
  unchanged.

## Generator

The generator is `robots_specs/tools/models/myagv.py` (standard library only):
`python3 robots_specs/tools/models/myagv.py > robots_specs/myagv/model.xml` reproduces
`model.xml` byte for byte.
