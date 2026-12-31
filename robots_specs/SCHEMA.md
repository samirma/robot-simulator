# ROS interface file schema (`ros.yml` / `ros2.yml`)

Every robot folder `robots_specs/<id>/` holds exactly one interface file: `ros.yml` for a
ROS 1 boot, `ros2.yml` for a ROS 2 boot. All of them follow this schema (version 1), so a
consumer such as the simulator can read every robot the same way.
`robots_specs/tests/schema.py` checks it (`validate(path)`); `robots_specs/tests/` runs it
over every robot.

Conventions:

* **Names** are fully qualified ROS names (`/cmd_vel`, `/camera/image_raw`, node
  `/robot_state_publisher`), exactly as they appear on the real robot's graph.
* **Types** use the dialect's own spelling, as rosapi reports it: ROS 1 `pkg/Type`
  (`geometry_msgs/Twist`); ROS 2 `pkg/msg/Type`, `pkg/srv/Type`, `pkg/action/Type`.
* **Units** are SI unless a row states otherwise (m, rad, s, m/s, rad/s, Hz).
* **Poses** are `xyz: [x, y, z]` in m and `rpy: [roll, pitch, yaw]` in rad (URDF
  convention, fixed axes).
* **`source`** is a URL pinned to a revision (`.../blob/<sha>/path#Lnn`), for the
  ROSMASTER's Drive archive a `zip-member` reference `<archive>!/<path>#Lnn`, or the `id` of
  a `sources[]` row (a web page or a download, recorded there with its revision). It may be a
  single string or a list. A web page with no revision of its own is recorded in `sources[]` as an
  archived copy (`url` the Wayback Machine's raw copy `https://web.archive.org/web/<timestamp>id_/<page>`,
  `revision` the snapshot timestamp, `sha256` of that copy, `retrieved`). No URL outside
  `sources[]` is left unpinned, in notes either.
* **`basis`** says how a figure was established: `source` (read from the pinned code or
  launch files), `manufacturer` (vendor documentation or datasheet), `measured` (real
  hardware; must then carry `method` and `date`), `estimate` (stated as such, with a
  reason), or `uncalibrated` (the boot publishes no calibration). Nothing is ever marked
  `measured` unless it was measured on the real robot.
* **`optional: true`** marks any row (node, topic, service, action, parameter, tf,
  camera) that exists only when an option of the authoritative boot's or the camera boot's
  own launch is set (one the recorded commands leave off), when an optional plugin is
  installed (one the sources do not show on the robot's own image), or when a launch other
  than the authoritative boot runs. It also marks a feature of the authoritative boot that
  this project does not require, which the robot's `import.md` names with the reason (the
  AiNex's `/face_detect`). The simulator does not serve optional rows. Absent means `false`.
* **`camera_boot: true`** marks a row (node, topic, service, action, parameter, tf, camera)
  of the declared `camera_boot` (below). Which of them are served is the robot
  specification's camera-boot rule (`high_level_spec.md` §1): an optional one carries both
  `camera_boot: true` and `optional: true`.
* ROS infrastructure (rosbridge, rosapi, `/rosout`, `/rosout_agg`, `/parameter_events`,
  master parameters, client-library logger/parameter/type-description services, the
  client-library parameters every ROS 2 node declares (`use_sim_time`,
  `start_type_description_service`, and the QoS overrides of the node's own `/rosout` and
  `/parameter_events` publishers), ROS 2 action-internal topics and services) is never
  listed.

## Top level

| key | type | meaning |
| --- | --- | --- |
| `schema_version` | int | `1` |
| `robot_id` | str | the robot id; equals the folder name |
| `name` | str | display name as in the robot file `<id>.md` |
| `dialect` | `ros1` \| `ros2` | must match the filename (`ros.yml` = `ros1`, `ros2.yml` = `ros2`) |
| `ros_distribution` | str | e.g. `noetic`, `melodic`, `humble`, `jazzy` |
| `interface_authority` | `manufacturer` \| `approved_community` | who defines the interface |
| `sources` | list | pinned sources (below) |
| `boot` | map | the authoritative boot (below) |
| `camera_boot` | map | optional: the one camera boot, the launch serving a camera that `boot` does not start, run beside it, with its own authority (below); its rows carry `camera_boot: true` |
| `model` | map | URDF / MJCF files and `robot_description` (below) |
| `nodes` | list | every node of the boot |
| `topics` | list | every topic |
| `services` | list | every service (may be empty) |
| `actions` | list | every action (may be empty) |
| `parameters` | list | every parameter |
| `tf` | list | every transform the boot publishes |
| `motions` | list | every commanded motion, its units, limits, stop and watchdog |
| `sensors` | map | `cameras`, `lidars`, `imus` (lists, possibly empty) |
| `tolerances` | list | per-figure acceptance tolerances (simulator spec §5) |
| `notes` | str | optional free text |

### `sources[]`

`{id, url, revision, branch?, role, sha256?, retrieved?}` — `id` is a short key other rows
may cite; `revision` is a commit hash, a release tag, or for a download the file name.
`sha256` records a download's digest. `role` is prose (e.g. `official source`,
`community ROS bringup`, `dependency (release used by the boot's distribution)`).

### `boot`

`{summary, commands[], launch_files[], data_files[], hardware}` —
`commands` are the shell commands the vendor documentation runs for normal operation;
`launch_files`/`data_files` are `{source, path, role?}` rows (no other keys) at the pinned revision
(`source` is a `sources[].id`); `hardware` is prose: computer, OS image, serial devices,
camera and lidar devices, controller firmware.

### `camera_boot`

`{authority, summary, commands[], files[]}` — the only form of a camera boot (the robot
specification's, `high_level_spec.md` §1):

* `authority`: `manufacturer` (the vendor's own launch and documentation start the camera:
  ROSMASTER X3 PLUS, its arm camera) or `approved_community` (myAGV and SO-101: usb_cam;
  reBot B601-RS: the RealSense D405 of Seeed's grasping guide), while the rest of the record is
  `interface_authority`;
* `commands`: run beside `boot.commands`, which never holds them;
* `files`: `{source, path, role?}` rows of every file the camera boot is established from
  (launch files, a tutorial page, a node's source), none repeated in `boot`;
* `summary`: how the camera boot runs beside the boot and what the sources leave open (for
  example the device the camera opens).

At least one `sensors.cameras` row is the camera boot's.

### `model`

`{urdf, urdf_sha256, urdf_source, mjcf, mjcf_official, robot_description}`

* `urdf` — file name inside the robot folder; `urdf_sha256` its digest;
  `urdf_source` a `{source, path}` row (or prose if it was generated, e.g. from xacro).
* `mjcf` — the MuJoCo model to load: the official MJCF where one exists and is complete,
  else the derived `model.xml`. `mjcf_official` is `true` only for a manufacturer MJCF.
  `official_mjcf` (optional) names the official MJCF when `mjcf` is a derived model that
  extends it.
* `robot_description` — `{published_as, content, differences_from_model[]}`: how the boot
  publishes it (parameter/topic), what it contains (the URDF file, or how it is
  generated) and each difference from the model (joint names, axes, limits, zero
  offsets); `import.md` lists the same differences as adaptations.
* `joint_directions` (optional) — for a robot whose controller's joint angles (its init pose,
  joint commands and servo mapping) differ in sign from the URDF's on some joints: a list of
  `{joints[], direction, basis, source?, notes?}` rows, where URDF joint angle = `direction`
  (`1` or `-1`) × the controller's angle. Every movable URDF joint is in exactly one row;
  `basis` as in the conventions (`source` required unless `estimate`, which `notes` explains).
  The derived model's `home` keyframe and the simulated controller apply it.

### `nodes[]`

`{name, package, executable, source, optional?, notes?}`

### `topics[]`

`{name, type, direction, nodes, rate, rate_basis, source, ...}`

* `direction`: `out` (the robot publishes) or `in` (the robot subscribes).
* `nodes`: publishing nodes for `out`, subscribing nodes for `in`.
* `rate`: a number in Hz for a periodic topic — the aggregate rate on the wire when several
  nodes publish it — or the string `non_periodic` for a topic published only on events, on
  demand, latched/transient-local once, or a command input. Every `out` topic that is not
  `non_periodic` has a rate. An `optional` row whose rate is the value of a parameter (the
  option that enables the row sets it) records `rate: parameter` and names that recorded
  parameter of a publishing node in `rate_parameter`; `rate_note` says how the rate follows from it.
* `rate_basis`: `source` | `manufacturer` | `measured` | `estimate` (see conventions);
  `rate_note` explains how the value follows from the source.
* `frame_id`: the `header.frame_id` the publisher sets — required on every `out` row whose
  message carries a header (images, camera info, scans, point clouds, IMU, magnetic field,
  odometry, joint states, joystick states, diagnostics, maps and map updates, paths, stamped
  geometry, action status arrays and ROS 1 action goals, feedback and results, theora packets,
  and vendor messages with a header such as camera metadata and motor states),
  `""` when the publisher leaves it empty; `child_frame_id` likewise for odometry.
* optional: `latched` (bool), `qos` (ROS 2 map: `reliability`, `durability`, `depth`),
  `camera: true` on each camera's **raw image stream**, `optional`, `notes`;
  `internal_publishers` on an `in` row lists boot nodes that also publish that command
  topic (a teleop or app node feeding the controller), `internal_subscribers` on an `out`
  row the boot nodes that consume it; `command` on an `in` row that commands actuation and
  is no motion's command (Command inputs, below).

### `services[]`, `actions[]`

`{name, type, node, source, optional?, notes?, command?}`

### Command inputs (`command`)

A **command input** is an `in` topic, a service or an action that commands actuation: it moves
or powers a motor, servo, joint or wheel. Each one records its units, limits and watchdog
(robot specification §1), in one of two places:

* a motion (`motions[]`, below) whose `command` (or its `alternative` / `also`, given as the
  endpoint's name, not in prose) or `stop` names it;
* otherwise its own row, under `command`: `{fields[], watchdog, stop?, notes?}`, where
  `fields` lists every commanded field as `{field, unit, min, max, source, notes?}` (`min` /
  `max` `null` where nothing bounds the field, which `notes` then says; `[]` for a request with
  no field), `watchdog` is as a motion's (below: measured, or derived from source and labelled
  so) and `stop` says what ends the commanded actuation (another command, a service, a cancel).

### `parameters[]`

`{name, node?, value, source, optional?, notes?, descriptor?}` — ROS 1: `name` is the full global name
(`/robot_pose_ekf/freq`), `node` optional. ROS 2: `name` is the parameter name and `node`
the fully qualified node. `value` is the literal boot value; for large values
(`robot_description`) a map `{file: <name in the folder>}` or `{generated: <prose>}`.

`descriptor` (every ROS 2 row; ROS 1 has none): the `rcl_interfaces/ParameterDescriptor` the node
declares the parameter with, as `describe_parameters` answers it —
`{type, read_only, dynamic_typing, description?, additional_constraints?, integer_range? |
floating_point_range?, basis?, source?, notes?}`:

* `type`: the parameter's type, `bool`, `integer`, `double`, `string`, `byte_array`, `bool_array`,
  `integer_array`, `double_array` or `string_array`; `read_only` and `dynamic_typing` as declared.
* `description`, `additional_constraints`: the declared texts, where not empty.
* `integer_range` / `floating_point_range` (at most one): `{from_value, to_value, step}` as declared
  (`step` 0: any value in the range); the boot value lies in it.
* `source`: the declaring line, and what a device-supplied part is taken from; `basis`: `source`
  (the default: the code fixes the descriptor) or `estimate`, where the device supplies a range or a
  description's option list (`notes` then says so).
* `notes`: what a set does — which sets the client library or the node's own set-parameters callback
  refuses, with the reason it answers, and which it accepts without effect.

A set the client library refuses fails as on the robot: a value outside the range (rclcpp checks the
step from `from_value`, and both ends are always accepted), a set of a `read_only` parameter, and,
with `dynamic_typing` false, a value of another type.

### `tf[]`

`{parent, child, static, publisher, rate, xyz?, rpy?, source, optional?, notes?}` — `static`
is `true` for fixed transforms; `rate` is Hz or `non_periodic` (latched `/tf_static`), or on an
`optional` row `parameter` with `rate_parameter` (as for topics); `xyz`/`rpy` are given for fixed
transforms.

### `motions[]`

One row per motion the robot performs (`drive`, `walk`, `arm`, `gripper`, `head`,
`action_group`):

```yaml
- id: drive
  velocity_driven: true          # drive and walk are; every other motion is not
  command:
    interface: topic             # topic | service | action
    name: /cmd_vel
    type: geometry_msgs/Twist
    fields:                      # every commanded field: unit and limits
      - {field: linear.x, unit: m/s, min: -1.0, max: 1.0, source: ...}
    example: {linear: {x: 0.2, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}
  stop:                          # required when velocity_driven
    interface: topic
    name: /cmd_vel
    type: geometry_msgs/Twist
    message: {linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}
    source: ...
  watchdog:
    present: false               # true | false
    interval_s: null             # number when present
    basis: source                # source | measured
    method: "..."                # how it was established
    date: 2026-09-30             # when it was established
    source: ...
  feedback:                      # topics/fields that show the motion, or [] with a note
    - {name: /odom, field: pose.pose.position}
  end_state: "..."               # non-velocity motions: what "goal reached" means
```

Until a watchdog is measured on the real robot running the authoritative boot, it is derived
from the pinned sources (robot specification §1): `basis: source`, a `method` that labels it as
derived from source, not measured, and the `source` lines it follows from. A measured one has
`basis: measured`, with the measurement's `method` and `date`, and its `interval_s` when
`present`.

`feedback` rows are `{name, field, notes?}` with `name` a recorded topic, service or action;
`feedback_note` explains feedback or its absence. Further optional motion keys: `joint`
(the joint a row drives when one motion has several rows, e.g. the AiNex head's pan and
tilt), `kinematics` (a drive's wheel mixing and its figures), `gait` (a walk's gait engine,
files and defaults); in `command`: `notes`, `source`, `sequence` (a multi-step command
flow), `alternative` (another vendor command path for the same motion), `also` (further
endpoints accepting the same command), `servo_profile` (servo speed/acceleration the
hardware layer writes), `step_definition` with `step_definition_source` (what one step of
a walk command is, and so the nominal displacement it commands), `advance_per_period`
(a walk's commanded advance per gait period in multiples of each amplitude field, keyed by
field, with `basis` and `method`), and `estimated_groups`
with `smoke_example` and `smoke_example_basis: estimate` (an action-group motion whose vendor
groups are in no pinned source: the file of estimated groups and the playable example); in
`stop`: `notes`.

### `sensors`

* `cameras[]`: `{id, image_topic, info_topic?, compressed_topic?, frame_id, width, height,
  rate, encoding, hfov_deg?, intrinsics{fx, fy, cx, cy, distortion_model, d, basis,
  source}, mount{parent, xyz, rpy, basis, source}, hardware, optional?}`
  (`intrinsics.basis: uncalibrated` records what the boot publishes when it loads no
  calibration; the simulator then renders with the model camera's `fovy` and publishes
  the recorded CameraInfo content). Optional: `hfov_basis`/`hfov_note` (how `hfov_deg`
  was established), `range_m` with `range_basis` (a depth stream's working range, m),
  `notes` in `intrinsics` and `mount`, and `axes` in a camera's `mount`: `optical` (z forward,
  x right, y down) or `link` (x forward, z up), the axes `rpy` turns; without it, `optical`
  where the `frame_id` says so and `link` elsewhere.
* `lidars[]`: `{id, topic, frame_id, model, angle_min, angle_max, samples, range_min,
  range_max, scan_rate, mount{...}, basis, source}` (angles in rad). Optional:
  `invalid_range` (`inf` or `0`, what `ranges` holds where there is no return) and
  `intensity` `{valid, invalid, basis, source, notes?}`: `intensities` as many as `ranges`,
  the value at a return and where there is none. Required where ydlidar_ros_driver
  publishes the scan (it always sizes `intensities` like `ranges`); without it a scan
  carries no intensities.
* `imus[]`: `{id, topic, frame_id, rate, mount{...}, source, corrected_topic?, filtered_topic?}`
  (`corrected_topic`: the boot's output of the raw reading through the device's own
  calibration, when the boot calibrates it; `filtered_topic`: the boot's filtered IMU output,
  when it has one); `accel_calibration?`: `{SM[9], bias[3], unit, basis, source, notes?}`, the
  accelerometer's own calibration as the boot applies it, corrected = SM raw - bias (SM row
  by row), so the raw reading of that unit at rest is SM^-1 (g + bias).

### `tolerances[]`

`{figure, applies_to, tolerance{absolute?, relative?, unit?}, basis, source?, notes?}` —
the acceptance tolerance for a physical or sensor figure the simulator reproduces (for
example a commanded drive displacement read back from odometry, or a joint reaching its
commanded position). A tolerance bounds the error |measured − commanded| by
max(`relative`·|commanded|, `absolute`): with only one of the two recorded, that one is the
bound (the other counts as 0). `basis: manufacturer` when the vendor states the accuracy,
otherwise `estimate` with the reason. Periodic rates are not listed here: the simulator
spec fixes them at ±10%.

## Estimated action groups (`action_groups.yml`)

A robot whose vendor action groups are in no pinned source may record playable groups,
labelled as estimates, in `robots_specs/<id>/action_groups.yml`, named by its action-group
motion's `command.estimated_groups`. `tests/schema.py` checks it (`validate_action_groups`).

| key | meaning |
| --- | --- |
| `schema_version`, `robot_id` | `1`; the folder name |
| `basis`, `reason` | always `estimate`, and why |
| `player` | `{path, file_format, source}`: where and in what format the vendor player reads a group |
| `frames_are`, `pulse_source` | how a frame becomes servo commands, and the files that mapping uses |
| `servos` | optional: that mapping, `{<joint>: [servo id, init pulse, sign]}` (sign `-1` where the servo's min > max), copied from `pulse_source`; when present every target's pulse, `init + angle * sign * 1000 / (240 deg in rad)`, stays inside 0-1000 |
| `smoke_example` | a group name; equals the motion's `command.smoke_example.data` |
| `groups` | `{<name>: {description, vendor_source?, frames: [{time_ms, offsets_rad: {<joint>: rad}}]}}` — offsets from the recorded init pose, in the controller's angles; every target, on the URDF axes (`model.joint_directions`), stays inside the URDF joint limits; the last frame is the init pose (`offsets_rad: {}`) |

A group that carries `vendor_source` is a **stand-in under a vendor name**: the vendor's code
or documentation plays a group of that name, whose content no pinned source holds, so the
record defines an invented motion resembling what the name says, still an estimate.
`vendor_source` is the pinned URL, or list of URLs, of the line(s) that name it, at the
revision of a recorded source.

## MuJoCo model conventions (`model.xml`)

The model a robot's `model.mjcf` names (a derived `model.xml`, or an official MJCF where one
exists) is loaded with `mujoco.MjModel.from_xml_path("robots_specs/<id>/<model.mjcf>")` once
`robots_specs/tools/fetch_meshes.py` has fetched the meshes. Derived models follow:

* Mesh `file`s are relative to the robot folder (`<compiler meshdir="."/>`): the fetched
  upstream meshes, at the paths the URDF's `package://` URIs resolve to inside the robot
  folder (`description/`, `meshes/`, `urdf/`), and the files `fetch_meshes.py` derives
  under `derived_meshes/` (same relative path): `<x>.stl` (a COLLADA file as one STL, for
  collision), `<x>.dae.m<k>.obj` + `<x>.dae.mtl` (a COLLADA visual, one OBJ per material with
  its own colour/texture) and `<x>.STL.part<k>.stl` (lossless parts of an STL over MuJoCo's
  200000-face limit).
* Appearance comes from the official assets: a mesh's own materials (COLLADA colours and
  textures) where it has them, else the URDF `<material>` colour of that visual, else the
  official MJCF's materials. Visual geoms show the official visual meshes, never collision
  meshes.
* The model holds the robot only: no floor, lights or scene. The top body is named after
  the URDF root link. A mobile robot's top body carries `<freejoint name="root"/>`; an
  arm has none (it is fixed where it is placed).
* Body names are URDF link names; joint names are the boot `robot_description`'s joint
  names. Each drive the interface commands has one actuator, in the command units the
  interface uses (position actuators in rad or m, wheel velocity actuators in rad/s):
  * a drive that moves one joint: an actuator on that joint, named after the joint;
  * a drive that moves several joints through a fixed coupling (one motor turning a pinion
    between two racks, say): one actuator on a fixed `<tendon>` over those joints, named
    as the boot names the drive, with tendon coefficients that make the tendon's length
    the drive's position in those units. Each coupled joint is tied to another of them by
    an `<equality><joint>` constraint, so that the constraints connect them all, and none
    has an actuator of its own.

  No joint is moved by more than one actuator. URDF `<mimic>` joints are
  `<equality><joint>` constraints.
* Visual geoms: `group="2" contype="0" conaffinity="0"`; collision geoms: `group="3"`.
* Each camera the interface publishes is a `<camera>` named after its image `frame_id`,
  at the recorded mount, with `fovy` and `resolution` matching the recorded image size
  and intrinsics. Each lidar and IMU is a `<site>` named after its `frame_id`.
* A `<keyframe>` named `home` holds the boot's initial configuration.
* Contact the URDF lacks (mecanum rollers, feet pads) is modelled explicitly and listed as
  an adaptation in `import.md`.
