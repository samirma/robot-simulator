# ROSMASTER X3 PLUS — MuJoCo import notes

`model.xml` is a **derived** model, not manufacturer-provided. Yahboom publishes no MJCF for
the ROSMASTER X3 PLUS; the model is converted from the official URDF
`yahboomcar_X3plus.urdf` and extended only where the interface or the physics needs it. Every
change is listed below as an adaptation or an estimate.

## Sources

| What | Where | Revision / digest |
| --- | --- | --- |
| URDF (committed here) | `ROSMASTER-X3Plus_ROS1_code.zip!/yahboomcar_ws.zip!/yahboomcar_ws/src/yahboomcar_description/urdf/yahboomcar_X3plus.urdf` | sha256 `17c7c8fac92774f0d0cd093fb7500704d3b5149998cb8b60c958f5352646919c` (= spec) |
| Meshes (fetched, not committed) | same archive, `yahboomcar_description/meshes/` → `meshes/` here, paths preserved (`package://yahboomcar_description/` = this folder) | `yahboomcar_ws.zip` sha256 `13d752e04cba3e34116912c3903bbe194e5ca5185c304036fb0ddedb59937162`; per file in `robots_specs/meshes.sha256` |
| Code download | <https://drive.google.com/file/d/1SRg1aD_u8kyxxjm4vp0cFYxu8Ddj2sXU> `ROSMASTER-X3Plus_ROS1_code.zip` | 6343438429 bytes |
| Mecanum geometry, speed clamps | same archive, `Expansion board STM32 firmware/Rosmaster_V3.5.1.zip` (`app_mecanum.h`, `app_mecanum.c`, `app_motion.[ch]`) | zip sha256 `09bcd255830bd38da6858c81971d7afeb00f80d33c3fd3309c69b2db384003f6` |
| Servo ranges, protocol | same archive, `py_install_V3.3.9.zip` (`Rosmaster_Lib.py`) | zip sha256 `1761c5873b6d1407afe5b4f4c5c4fb05787e07730448e786243071fe9e8b6ce7` |
| Camera driver / frames | same archive, `software.zip!/software/library_ws/src/orbbec-ros-sdk` | per-file digests in `ros.yml` `sources[software_zip]` |
| Tutorials | <https://github.com/YahboomTechnology/ROSMASTERX3-PLUS> | `9732c62247dfb57a899aea01e4fe72ed434bac6d` |

The firmware and library members were range-read from the pinned archive on 2026-09-29;
their sizes match the archive's central directory. On 2026-09-30 Google Drive refused
further downloads (quota exceeded), so their CRCs were not re-checked in this session. On
2026-10-02 both members were range-read again and matched the sha256 digests above (read for
the /cmd_vel yaw-adjust path and the arm watchdog sources in `ros.yml`).

## Conversion steps

1. Parse `yahboomcar_X3plus.urdf`; every link becomes a body named after the link at its
   joint origin (`rpy` converted to a quaternion, fixed axes; positions, quaternions and axes
   written to 6 significant digits, which leaves every URDF joint position as it is), every `revolute` or
   `continuous` joint a hinge with the URDF axis and, for `revolute`, the URDF range and
   `actuatorfrcrange` = ± the URDF `effort` (A8). Fixed
   joints become welded child bodies. `<compiler angle="radian" meshdir="." autolimits="true"
   inertiafromgeom="false" balanceinertia="true"/>`.
2. Every URDF `<inertial>` becomes `<inertial pos mass fullinertia>` (ixx iyy izz ixy ixz iyz):
   the mass as the URDF writes it, the centre of mass and the six inertia components rounded to
   6 significant digits (the generator's number format; 54 of these 135 URDF values change, by
   at most 4.6e-6 of their value, `arm_link1` iyy 1.05642517915377E-05 → 1.05643e-05).
   `balanceinertia` changes none of them (every URDF tensor satisfies the triangle inequality:
   compiled with and without it, the body inertias are identical).
3. Every URDF visual mesh becomes a `class="visual"` geom (group 2, no contact) with the URDF
   `<material><color>` of that visual (the STLs carry no colour, so the URDF's colours — green
   `0 0.7 0 1` and grey `0.7 0.7 0.7 1` — are the official appearance); every collision mesh a
   `class="collision"` geom (group 3). Mesh files are
   referenced at their upstream relative paths under `meshes/`.
4. The top body is `base_footprint` with `<freejoint name="root"/>`; `base_link` sits 0.076 m
   above it (URDF `base_joint`).
5. The five URDF `<mimic>` joints of the gripper linkage (`rlink_joint2` ×−1, `rlink_joint3`
   ×1, `llink_joint1` ×−1, `llink_joint2` ×1, `llink_joint3` ×−1, all driven by
   `grip_joint`) become `<equality><joint polycoef="0 k 0 0 0"/>` constraints.
6. Actuators: one `position` actuator per actuated URDF joint (`arm_joint1`–`arm_joint5`,
   `grip_joint`), named after the joint, `ctrlrange` = URDF limits (rad), `forcerange` =
   the bus servo's stall torque (A8; not the URDF `effort` 100); four `velocity` actuators on the added wheel joints (rad/s).
7. Adaptations A1–A8 below, then a `home` keyframe for the boot pose.

The conversion is `robots_specs/tools/models/rosmaster_x3_plus.py` (standard library + the
MuJoCo Python bindings for the keyframe); it reproduces `model.xml` byte for byte from the URDF
and the fetched meshes. Every figure it adds that the URDF does not give is listed in this file:
in the adaptations below and, with the contact, joint and solver figures no source gives, under
"Model figures no source gives" in "Estimates".

## Adaptations

**A1 — Mecanum wheels and rollers (contact the URDF lacks).** The URDF has no wheel links:
the four 80 mm mecanum wheels are drawn inside `X3plus/visual/base_link.STL`. The model
adds bodies `front_left_wheel`, `front_right_wheel`, `back_left_wheel`, `back_right_wheel`
with hinge joints `front_left_joint` … `back_right_joint` (axis +y of `base_link`; joint
names follow Yahboom's own X3 URDF, `yahboomcar_X3.urdf`). These joints are **not** in the
boot's `robot_description` and are never on the wire (the driver publishes no wheel
states). Each wheel carries 12 passive rollers: capsules of radius 11 mm and half-length
9.5 mm, centred 29 mm from the axle, each on its own hinge whose axis is tilted 45° from the
rolling direction toward the axle. At the ground contact the roller axes point along
(1, −1) for front-left and back-right and (1, 1) for front-right and back-left (top view,
x forward, y left), which reproduces the firmware's mixing
`v_FL = vx − vy − k·wz`, `v_BL = vx + vy − k·wz`, `v_FR = vx + vy + k·wz`,
`v_BR = vx − vy + k·wz`, `k = lx + ly` (`app_mecanum.c` L28–L67). Rollers: mass 4 g,
friction 1.0, joint damping 1e-5. The added wheel and roller bodies carry no visual geometry
(no official mesh shows them apart from the base): the wheels seen are the (non-spinning)
ones inside the base mesh.

| Figure | Value | Basis |
| --- | --- | --- |
| wheel radius | 0.040 m | firmware `MECANUM_MAX_CIRCLE_MM` 251.327 mm / π (manufacturer source) |
| lx + ly | 0.2141 m | firmware `MECANUM_MAX_APB` 214.1 mm (manufacturer source) |
| wheel centres (base_link) | front (0.1053, ±0.1042, −0.0389), back (−0.1146, ±0.1042, −0.0393) | **estimate**, measured from the wheels in `base_link.STL` (lx 0.110 + ly 0.104 = 0.214 m agrees with the firmware) |
| wheel width | 0.036 m | **estimate** from the mesh (|y| 0.086–0.122) |
| hub mass / roller mass | 0.08 kg / 0.004 kg | **estimate** (the URDF has no wheel mass) |
| wheel speed limit | ±17.5 rad/s | firmware per-wheel clamp 700 mm/s (`CAR_X3_PLUS_MAX_SPEED`) / 0.04 m |
| wheel torque limit | ±1.0 N·m, `kv` 0.5 N·m·s/rad, armature 0.001 kg·m² | **estimate** (520 motor, 56:1; no vendor torque curve) |

**A2 — Chassis collision.** MuJoCo collides with a mesh's convex hull; the hull of
`X3plus/collision/base_link.STL` includes the wheels and the camera tower, so it would drag
on the floor. It is replaced by six boxes fitted to the visual mesh (**estimates**), close enough
that the arm, which the model stops at the chassis (A4), finds the real robot's free space:
`chassis_col` (x ±0.142, y ±0.076, z −0.045…0.065 in `base_link`, 31 mm ground clearance), the
arm's mount `arm_mount_col`, `electronics_col`, the camera mast with its foot (`mast_col`,
`mast_foot_col`) and the tilted screen behind it (`screen_col`). The URDF collision meshes of the
camera, lidar, arm and gripper links are used as given.

**A3 — Oversized visual meshes.** MuJoCo's STL decoder refuses meshes over 200000 faces.
The official visual STLs of `base_link` (567561 faces), `arm_link2` (206810), `arm_link3`
(206810) and `arm_link4` (257460) are therefore shown as lossless parts:
`robots_specs/tools/fetch_meshes.py` copies each file's triangle records verbatim, in order,
into `derived_meshes/meshes/X3plus/visual/<name>.STL.part<k>.stl` of at most 200000 faces
(3, 2, 2 and 2 parts), and the link gets one visual geom per part at the same origin with the
same URDF colour. No triangle is changed or dropped (a test re-concatenates the parts);
collision geometry, frames and inertia are unchanged.
Appearance vs the product: the vendor photo (`Yahboom_ROSMASTERX3_PLUS.jpg` in the tutorial
repository) shows green PCB decks, black pillar, wheels and servos; the URDF gives each link a
single colour (the whole `base_link` green), so the model shows that and no per-part colours.

**A4 — Self-collision.** Robot collision geoms have `contype="1" conaffinity="1"`: the arm,
gripper, camera, lidar and chassis stop at each other as on the real robot, which can hit its own
base, and touch the world (floor, furniture, grasped objects). MuJoCo itself leaves out a link
against its parent. Two exceptions: the wheels' rollers (`conaffinity="0"`) do not touch each other,
since neighbouring roller capsules overlap (A1), and `<contact>` excludes the five link pairs of the
closed gripper linkage that are pinned together or meshed on the real gripper but are not parent
and child in the URDF's tree: `llink1`–`rlink1`, `rlink2`–`rlink3`, `llink2`–`llink3`,
`rlink1`–`rlink3` and `llink1`–`llink3`. Nothing touches at `home`, nor over the gripper's whole
travel there.

**A5 — Servo model.** Arm and gripper joints are position servos (`kp` 20, `dampratio` 1),
joint armature 0.005 kg·m² and damping 0.05 (**estimates**; the URDF has no dynamics and
Yahboom gives no servo stiffness). The real bus servos move to a target over the commanded
`run_time` (0–2000 ms, `Rosmaster_Lib.py` L814–L818); interpolating the target over
`run_time` is the simulator's job, not the model's. Mimic joints: damping 0.001, armature
1e-5.

**A6 — Sensors.** `camera_color_optical_frame` is a MuJoCo `<camera>` in `camera_link`
(URDF `astra_joint`: (−0.043645, 0, 0.41955) from `base_link`), looking along +x of
`camera_link` (`xyaxes="0 -1 0 0 0 1"`: MuJoCo cameras look along −z with +y up, i.e. the
ROS optical frame rotated 180° about x), `resolution="640 480"`, `fovy="40.20173819"`. Pose
source: the URDF for `camera_link`; the driver's colour-sensor offset from `camera_link`
is the unit's factory extrinsic (`ob_camera_node.cpp` L694–L725), which is not in any
pinned file, so it is **estimated as zero**. `fovy` is that of the recorded intrinsics, fy
655.8 px (`ros.yml` `astra_color`), which keep Orbbec's published RGB vertical FoV of 40.2°
(product page, `ros.yml` source `orbbec_astra_pro_plus`: the Wayback Machine copy
<https://web.archive.org/web/20250804133809id_/https://store.orbbec.com/products/astra-pro-plus>
of <https://store.orbbec.com/products/astra-pro-plus>, which answered 404 on 2026-10-14; it
lists "RGB FoV H66.1° V40.2°" beside its only RGB mode, 1920×1080@30fps) for the 640×480
mode as an **estimate**, so the render and the CameraInfo the wire publishes agree; the
robot's CameraInfo carries the factory calibration instead. Depth and IR are published in the same optical frame (the boot
registers depth to colour), so the same camera renders them. Sites: `imu_link` (in body
`imu_link`, URDF `base_imu`) and `laser` (in `laser_link`, rotated by the boot's
`/laser_link → /laser` yaw 6.28 rad, `laser_astrapro_bringup.launch` L10–L11).

The arm's USB camera is the MuJoCo `<camera name="usb_cam">` (named after its image frame
id) in body `mono_link` (URDF `mono_joint`: (−0.0481, −0.05145, −0.0022), rpy (1.5708, 0, 0)
from `arm_link4`), at (0, 0, 0.019) with `xyaxes="0 -1 0 -1 0 0"`, `resolution="640 480"`,
`fovy="46.82644889"`. Yahboom's camera launch for it, `usb_cam-test.launch` as its tutorials
write it, runs beside the authoritative boot as its camera boot (`ros.yml` `camera_boot`). Its basis:

| Figure | Value | Basis |
| --- | --- | --- |
| lens axis | +z of `mono_link` | **estimate** from the official mesh `meshes/sensor/visual/mono_link.STL`: the lens is its cylinder about the z axis at x = y = 0 (a holder of radius 6.8–10.5 mm from z = 0 to 0.004 m, a barrel of radius 5.9–7.0 mm on to its rim at z = 0.019 m, the glass at 0.018 m), the board and bracket lie at z < 0. At the boot pose +z points forward along the gripper, 10° up. |
| position | (0, 0, 0.019) m in `mono_link` | **estimate**: the rim of the lens barrel in the same mesh |
| image orientation | image up = −x, image right = −y of `mono_link` | **estimate**: in no source; upright at the boot pose. The pose of the frame `usb_cam` is recorded as a link frame (x along the view, z up; rpy (0, −π/2, 0) from `mono_link`), the convention of Yahboom's own transforms to `usb_cam` (identity rotation from `base_link` and `camera_link`, `laser_usb_bringup.launch` L8–L11) |
| field of view | 60° horizontal, 46.82644889° vertical at 640×480 | **estimate**: the vendor's own Gazebo sensor on `mono_link` (`yahboomcar_X3plus.gazebo.xacro` L72–L90, `horizontal_fov` 1.047198), a simulation figure, not a hardware specification. The camera's model, lens and field of view are in no source. |
| intrinsics on the wire | uncalibrated (K, R, P zero, D empty) | **source**: the launch gives no `camera_info_url` (`usb_cam_node.cpp` L127–L136) |
| resolution, rate, encoding | 640×480, 30 Hz loop, rgb8 | **source**: the launch's `image_width`/`image_height`, usb_cam's default `framerate` 30, `yuyv` decoded to RGB24 |

The vendor's Gazebo sensor looks along +x of `mono_link` (its `<pose>` rolls about x
only), across the wrist rather than out of the lens the mesh shows; the model follows the
mesh. No vendor launch publishes a transform from `mono_link` (or any frame of
`robot_description`) to `usb_cam`: the image's frame is outside the robot's transform tree,
as the vendor ships it, and the wrist pose of the camera is `mono_link`.

**A7 — Gripper range.** The driver publishes `grip_joint` = −π/2 for the open gripper
(servo 30°, `Mcnamu_X3plus.py` L205–L210) while the URDF limits `grip_joint` to
[−1.54, 0]. The boot's `robot_description` governs, so the model keeps [−1.54, 0]; a
simulator mapping servo 30° clamps to −1.54 (0.031 rad short of the wire value).

**A8 — Velocity and effort limits.** The URDF limits `arm_joint1`–`arm_joint5` and
`grip_joint` to `effort="100"` (N·m) and `velocity="1"` (rad/s) (`yahboomcar_X3plus.urdf`
L143–L319); the mimic joints of the gripper linkage are `continuous` with no limits. The
URDF's 100 N·m is not the hardware's: the arm's bus servos stall far below it. The pinned
sources give no servo torque, so the model takes Yahboom's figures for its 6-servo bus arm,
"15kg×5 + 6kg×1 serial bus intelligent servo" (the DOFBOT arm,
<https://www.yahboom.store/products/dofbot-pi>; the X3 PLUS's own page sells the
"6KG serial bus smart servo for Yahboom Robotic Arm" as its spare,
<https://www.yahboom.store/products/rosmaster-x3-plus>; the 15 kg servo:
<https://category.yahboom.net/products/15kg-serial-bus-servo>, retrieved 2026-12-20):
**estimate**, 15 kgf·cm = 1.471 N·m on `arm_joint1`–`arm_joint5` and 6 kgf·cm = 0.588 N·m
at the gripper servo, which turns `grip_joint` 90° per 150° of servo (the driver's
conversion, A7), so 0.588 · 150 / 90 = 0.981 N·m at `grip_joint`. That torque is each servo
actuator's `forcerange` (step 6), what the servo can apply; the joint's `actuatorfrcrange`
keeps the URDF's ±100 N·m (the model preserves the URDF's effort limits), which the servo's
torque stays inside. The arm holds itself well inside it: gravity loads
`arm_joint2` with at most 0.30 N·m (arm level), `arm_joint3` 0.19 N·m. The served
`robot_description` keeps the URDF's `effort="100"` unchanged. MuJoCo has no
joint velocity limit, so the URDF's 1 rad/s is not enforced. It also conflicts with the
vendor's driver: a servo moves to its target over the commanded `run_time`, at most 2000 ms
(`Rosmaster_Lib.py` L814–L818), so a move across a servo's 180° range takes at least
1.57 rad/s, and shorter `run_time`s more. The simulator interpolates each target over
`run_time` as the servo does (A5), so the commands pace the motion.

## Boot `robot_description` vs model

`robot_description` is `xacro --inorder yahboomcar_X3plus.urdf` (`bringup.launch` L8–L9);
the file has no xacro macros, so joint names, axes, limits and zero offsets are identical to
the model's. The parameter's text is xacro's output, `robot_description.urdf`: the same
elements under xacro's banner (naming the file's path on the robot), re-serialized (`ros.yml`
`/robot_description`). Wire convention: joint angle = (servo degrees − 90°), so servo 90° is the URDF
zero for `arm_joint1`–`arm_joint5`; `grip_joint` = (servo° − 30°)·90/150 − 90° in degrees.
The differences, the same as `ros.yml` `model.robot_description.differences_from_model`:

* A1: the model adds the four wheel joints and 48 roller joints, which `robot_description`
  does not have (never on the wire).
* A2: the model replaces `base_link`'s collision mesh by six boxes.
* A3: the model shows the oversized visual STLs of `base_link`, `arm_link2`–`arm_link4` as
  lossless parts.
* A7: the driver reports `grip_joint` −π/2 for the open gripper, outside the URDF range the
  model keeps, [−1.54, 0].
* A8: `robot_description` limits `arm_joint1`–`arm_joint5` and `grip_joint` to `velocity="1"`
  rad/s (`yahboomcar_X3plus.urdf` L143, L178, L213, L248, L283, L319); the model does not carry
  it (MuJoCo has no joint velocity limit). Their `effort="100"` it carries as each joint's
  `actuatorfrcrange`; the servo actuators apply at most the bus servos' stall torque,
  1.471 N·m on `arm_joint1`–`arm_joint5` and 0.981 N·m on `grip_joint` (estimate from
  Yahboom's figures).

Joint names, axes, ranges and zero offsets are otherwise the same.

## Keyframe `home`

The driver commands the arm to servo angles `[90, 145, 0, 45, 90, 30]` at start
(`Mcnamu_X3plus.py` L53–L54): `arm_joint1..5` = 0, 0.9599, −1.5708, −0.7854, 0 rad,
`grip_joint` −1.54 (A7), mimic joints set by their multipliers, `base_footprint` 2.9 mm
above the floor (settled height, wheels touching).

## Model figures: manufacturer versus estimate

* Manufacturer / source: URDF geometry, masses and inertias; wheel radius and lx+ly;
  per-wheel speed clamp; servo ranges; camera resolutions and rates; lidar angle and range
  limits (`TG.launch`).
* Estimates: wheel centre split lx/ly, wheel width, wheel and roller masses, motor torque and
  gains, servo gains/armature, chassis collision boxes, the Astra's intrinsics (fovy) and
  colour-sensor offset, its IR image content (below), the arm camera's field of view, lens
  position and image orientation (A6), the lidar's scan geometry (954 cells of 2π/2019 rad:
  derived from the YDLidar SDK for a TG-series device reporting 20 kHz and 10.0 Hz, `ros.yml`
  `sensors.lidars[ydlidar_4ros]`), and the contact, joint and solver figures of "Model figures
  no source gives" below.
* Mass: the URDF links total 1.544 kg; with the estimated wheels and rollers (4 × 0.128 kg)
  the model weighs 2.056 kg. No total robot mass appears in the pinned sources, so the URDF
  masses are kept as they are (a real X3 PLUS with battery is likely heavier; unverified).

## Estimates (not manufacturer data)

Interface values read from the expansion board at run time, which no pinned source fixes:

* **Battery** (`/voltage`): **12.3 V** (the pack is not modelled).
* **Firmware version** (`/edition`): **3.5**, the major.minor of the pinned firmware V3.5.1.
* **Magnetometer** (`/mag/mag_raw`, in **microtesla**, `ros.yml`): a fixed local field of
  **22 µT horizontal (north) and 42 µT down**, rotated into `imu_link`, then passed through the
  board's encoding: each component as int16 of µT × 1000 (truncated toward zero), divided by
  1000, so a component outside −32.768…32.767 µT wraps by 65.536 µT. With the robot level, the
  42 µT down lies along +z of `imu_link` (URDF `base_imu` pitch π) and is published as
  −23.536 µT, as the real board's encoding would do with such a field.
* **`orbbec_camera` message and service definitions** are built from Orbbec's public
  OrbbecSDK_ROS1 `v1.4.2` (`7ef885a4a168df02948ca97da216751a83d40471`). They are the
  vendor's: the `msg/` (3 files) and `srv/` (9 files) of `orbbec-ros-sdk` in `software.zip`
  are byte-identical to them (compared against the wire image's copy), and the
  vendor's cited `ob_camera_node.cpp`, `ros_setup.cpp` and `ros_service.cpp` equal
  OrbbecSDK_ROS1 `v1.2.9` (`9569cc31c14989d8008c7f1e99ec1ced12f3c138`) byte for byte (the
  sha256 prefixes in `ros.yml` `sources[software_zip]`).
* **Arm camera** (`/usb_cam`): its field of view, lens position and image orientation (A6);
  its real frame rate (the driver loops at 30 Hz).
* **Astra IR image** (`/camera/ir/image_raw`): what the IR sensor sees of the scene under the
  camera's own projector is in no pinned source, and the model renders no IR. Each pixel is
  the luminance of the rendered colour image, `0.299 R + 0.587 G + 0.114 B` of its 8-bit
  channels, scaled by `1023/255` into the 10-bit range of the boot's Y10 IR stream
  (`/camera/camera/ir_format`) and truncated to an integer: mono16 values 0 to 1023. Size,
  rate, encoding, frame and CameraInfo are the recorded ones.

### Model figures no source gives

Every contact, joint and solver figure of `model.xml` that neither the URDF nor another pinned
source gives, beside those of A1, A2, A5 and the keyframe (all **estimates**):

| Figure | Value | Reason |
| --- | --- | --- |
| sliding friction of the chassis boxes and of the URDF collision meshes (arm, gripper, camera, lidar; class `collision`) | 0.8 | no source gives the friction of the robot's aluminium, plastic or gripper surfaces; a generic dry-contact value, below the rollers' 1.0 so that the chassis, should it touch, grips less than the wheels |
| sliding friction of the rollers (class `roller`) | 1.0 | MuJoCo's default, for the rubber rollers (A1); no source gives it |
| torsional and rolling friction (both classes) | 0.005, 0.0001 | MuJoCo's defaults; with `condim="3"` (also MuJoCo's default) they take no part in the contacts |
| contact of the gripper links (class `finger`) | `solref` 0.004 1, `solimp` 0.95 0.99 0.001, `solmix` 1e6 | rigid printed fingers: these figures, not the object's, decide the contact, as for the other robots' grippers. With MuJoCo's default (0.02 1, 0.9 0.95) the gripper servo at its torque limit (A8) sank the fingers 12 mm into a 15 g object, which it then squeezed out, or the state diverged; 1.6 mm with these |
| roller joint damping, armature | 1e-5 N·m·s/rad, 1e-6 kg·m² | the real rollers spin freely; small values that keep the 4 g rollers (axial inertia 2.42e-7 kg·m²) stable at dt 0.002 without resisting their spin |
| roller inertia | 2.42e-7 kg·m² on all three axes | a solid cylinder's axial m r²/2 (r 11 mm), used for every axis: no source gives the roller's shape or material |
| hub inertia | 2.464e-5, 3.2e-5, 2.464e-5 kg·m² (x, y = axle, z) | a thin ring of radius 0.02 m (estimated hub radius) and the wheel width 0.036 m: m r² about the axle, m r²/2 + m w²/12 across it, with the hub mass 0.08 kg (A1) |
| wheel joint damping | 0.001 N·m·s/rad | a small bearing loss beside the wheel servo's `kv` 0.5 (A1); no motor or gearbox data in any source |
| mimic joint damping, armature | 0.001 N·m·s/rad, 1e-5 kg·m² (A5) | keep the light linkage links of the gripper stable at dt 0.002; no source |
| mimic `<equality>` `solref` | 0.005 1 (MuJoCo's default 0.02 1; `solimp` MuJoCo's default) | a stiffer constraint than MuJoCo's default, so the five linkage joints follow `grip_joint` closely as the rigid real linkage does; a numerical choice |
| chassis boxes (A2), centre and half sizes in `base_link` | `chassis_col` (0, 0, 0.01), (0.142, 0.076, 0.055); `arm_mount_col` (0.0983, 0, 0.09), (0.04, 0.04, 0.025); `electronics_col` (0.0028, 0, 0.0775), (0.0281, 0.0335, 0.0125); `mast_foot_col` (−0.0467, 0, 0.0725), (0.01, 0.044, 0.0075); `mast_col` (−0.0467, 0, 0.2285), (0.01, 0.02, 0.1635); `screen_col` (−0.108, 0, 0.2961), (0.0069, 0.0825, 0.0646), turned 0.7953 rad about +y | fitted to cross-sections of `X3plus/visual/base_link.STL` |
| servo damping | from `dampratio` 1 with `kp` 20 (A5); MuJoCo derives it from the joint's inertia at `qpos0` (0.649 N·m·s/rad for `arm_joint1`) | critically damped position servo; no servo data in any source |

Geom `density="0"`: masses and inertias come only from the URDF inertials and the figures
above. Display only, no physics: the collision and roller colours and the 5 mm sites in group 4.
The model sets no `<option>`: time step, integrator and solver are the simulation's.

## Interface adaptations (what the simulated wire does differently)

* **The tf `static_transform_publisher` `/laser_link_to_laser` runs on a fixed schedule.** The
  boot's tf (1.13.2) `static_transform_publisher` from `/laser_link` to `/laser` every 30 ms
  (`laser_astrapro_bringup.launch` L10-L11) sends its transform and then sleeps one full period
  ([`static_transform_publisher.cpp` L93-L116](https://github.com/ros/geometry/blob/86618c7f902ef17b91bfb414652b3a82f7a40d67/tf/src/static_transform_publisher.cpp#L93-L116),
  the branch for the launch's x y z yaw pitch roll arguments, its loop L107-L112),
  so it runs slower than its period by whatever a send and a wake-up cost. In the simulator's
  Docker VM the stock program oversleeps: run with a 10 ms period, a 100 Hz edge, it was measured
  at 86.5 Hz, outside the ±10 % the simulator specification (§5) allows a recorded rate. The wire
  therefore serves `/laser_link_to_laser` with a stand-in that sends the transform on a fixed
  schedule at the recorded period. Frame, stamp (the send
  time plus one period, as the stock program future-dates it) and the recorded 33.333 Hz
  (`ros.yml` `tf`) are unchanged. The tf2_ros static publishers of `astra_frames.launch` latch
  once on `/tf_static` and are served as they are.

## Verification (2026-09-30, MuJoCo 3.14.0, scratch wrapper adding a floor)

* Loads with `mujoco.MjModel.from_xml_path` once `robots_specs/tools/fetch_meshes.py` has
  fetched `meshes/`: nq 70, nv 69, nu 10, 2 cameras, 2 sites.
* At rest from `home` for 3 s (implicitfast, dt 0.002): base drift < 0.2 mm, |v| 6e-8.
* Wheel speeds from the firmware mixing, 2 s runs, dt 0.002 (dt 0.001 gives the same to
  ±1 mm): forward 0.2 m/s → +0.401 m (expected 0.400); back → −0.401 m; left 0.2 m/s →
  +0.390 m; right → −0.390 m; yaw 1.0 rad/s → +1.998 rad (expected 2.000), all with < 7 mm
  cross-track error; after the zero command the base stops within 3.4 mm.
* Arm targets (0.5, 0.3, −1.0, −0.5, 1.0 rad) reached within 0.008 rad after 2 s; gripper
  0 rad closes the finger pads (26 mm apart) and −1.54 rad opens them (85 mm).
