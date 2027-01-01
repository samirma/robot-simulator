# Simulator — High-Level Specification

This document defines only the simulator's requirements. Its sole external specification
is [`../robots_specs/high_level_spec.md`](../robots_specs/high_level_spec.md) together with
its robot files `../robots_specs/<id>.md`, referred to below as the **robot
specification**. Robot ids, identities, kinds, embodiments, sources, models, sensors and
control interfaces are defined there rather than repeated here.

**Terms.** A robot's **vendor interface** is every node, topic, service, action and
parameter that its authoritative sources, as recorded in the robot specification, define,
with its camera boot where it declares one.
**ROS infrastructure** — the `rosbridge_websocket` and `rosapi` nodes and their stock
endpoints and parameters (including `/client_count`, `/connected_clients` and
`/rosapi_params`), `/rosout`, `/rosout_agg`, `/parameter_events`, the ROS master's own
parameters (`/rosdistro`, `/rosversion`, `/run_id`, `/roslaunch/*`), each node's
client-library services (logger, parameter and type-description services) and the
parameters the client library declares on every ROS 2 node (`use_sim_time`,
`start_type_description_service`, and the QoS overrides of the node's own `/rosout` and
`/parameter_events` publishers) — is not part of it. Infrastructure may appear on a wire
but never alters or replaces a vendor-owned name or behaviour. The **reference project**
is the prior version of this workspace, github.com/samirma/robot-simulator at revision
`34547ae`. A **worktop robot** is a robot of `kind` `arm` (the reBot Arm B601-RS and the SO-101); its
**worktop objects** are six objects — an apple, a plate, a bowl, a mug, a tomato and an
egg, loaded from the selected engine (§2.3) — that are part of every scene with a worktop, staged
on it when the simulation starts and independent of any robot (§2.2, §2.3). The **reference survey's spots** are the worktop spots the reference
project's worktop survey ranks (§2.3 *Placement*) for the reference's own arm mount,
whatever robot later stands there: working reach 0.15-0.35 m, radius 0.20 m, height 0.45
m, base footprint 0.14 m, forward workspace 0.45 m. An **evidence case** is one robot
spawned with `spawn.sh` into one engine's default scene — an `arm` on the worktop, every
other kind on the floor — with a picture of the scene (for an arm, showing its worktop
objects), a picture from each of the robot's cameras not marked `optional` and a passing
smoke run, through its vendor interface, of each of its motion commands — drive or walk,
arm, gripper, head and action group, as the robot has them — a drive or walk followed by
its recorded stop command and every other motion ending on its reaching its goal or end
state, judged as §5 **Evidence** states.

## 1. Goal

Run a MuJoCo simulation of a realistic household scene in a choice of physics **engine**,
and spawn into it, one at a time and by id, every robot defined in the robot specification.
Every spawned robot shares the one simulation and serves its recorded control interface
on **its own rosbridge websocket**. Each
simulated robot reproduces the recorded real-hardware behaviour within the acceptance
bounds in §5 on every engine. Scene content differs between engines by design.

| Entry point | Responsibility |
| --- | --- |
| `simulator/<engine>/run.sh` | Per-engine setup, asset fetching and repair (`setup`, `assets`, `repair`), and `start`: start this engine's simulation headless by default, or in a MuJoCo window with `--mujoco`. |
| `simulator/kitchen.sh start` | Start one engine's simulation, headless or in a MuJoCo window. |
| `simulator/spawn.sh` | Spawn one robot by id into a running simulation and serve its vendor interface on its own rosbridge websocket. The only entry point that serves a wire. |

## 2. Components

### 2.1 Engines — `simulator/<engine>/run.sh`
 
```sh
run.sh setup                            # venv, upstream checkout, default assets, robot meshes,
                                        # worktop objects
run.sh assets [<source>]                # optional bulk pre-fetch for offline use
run.sh start [--scene <s>] [--objects <set>] [--sim-port <p>] [--mujoco]
                                        # headless unless --mujoco is supplied
run.sh repair                           # re-point venv and assets after a move
```

Two interchangeable engines exist, `molmospaces` and `robocasa`, each with its own launcher
and venv. `assets` fetches every asset source the engine knows, or
only the named `<source>`, so later runs need no network. `setup` also fetches the robot
meshes the robot specification's folders require but the repository does not commit,
from each robot's pinned sources into `robots_specs/<id>/`, verifies them against
`robots_specs/meshes.sha256` and refuses on a mismatch, leaving no unverified file behind.
`setup` also installs the engine's own models of the six worktop objects (§2.3), so a
bare `setup` suffices for them.

* **MolmoSpaces** (the default engine) — MuJoCo with iTHOR and ProcTHOR houses: scene
  sources `ithor` and `procthor`, default scene `ithor:1`. Scenes install on demand, so a
  bare `setup` suffices for `--scene ithor:1`. Every hinge and slide joint of a house that
  has no friction gets MolmoSpaces housegen's default frictionloss (0.5): its exporter gives
  doorway leaves none, and a leaf whose hinge axis is tilted by microradians otherwise
  swings shut under gravity. Joints with their own friction (all of `ithor:1`'s) are
  unchanged.
* **RoboCasa** — MuJoCo with RoboCasa kitchens, a **scene provider only**: no robosuite
  robot, controller or observation stack enters the model. Scene source `robocasa`, whose
  scene id is `<layout>-<style>`; default scene `robocasa:1-1`. Its fixtures stand where
  RoboCasa's kitchen environment stands them: the fixtures a layout
  sets on others -- a toaster, toaster oven, coffee machine, knife block, paper towel or
  plant on a counter -- are placed with RoboCasa's own fixture samplers, as its environment
  does when it loads a kitchen (the reference built the arena without that step and left
  them at the world origin, inside the corner walls, or on the floor). Physics is
  RoboCasa's, solved by constraint island (below). **RoboCasa's own kitchen
  objects** stand on the counters of every RoboCasa scene as well: its
  bare kitchen holds fixtures only, its objects come from its task environments, so the
  simulator draws graspable objects from RoboCasa's object library with RoboCasa's own
  sampler (the Lightwheel set `setup` installs, plus any registry `assets` fetched) and sets
  each upright on a free spot of a counter top (`Counter.get_reset_regions()`), about eight
  per square metre of counter and at most 24, not touching one another. The draw is a
  deterministic function of the layout and style. They are loose objects like any other:
  those within the six worktop objects' area are cleared (§2.2). Like MolmoSpaces' objects
  they stay where they are set: a RoboCasa scene is solved by
  constraint island, as MuJoCo does by default from 3.3.6 on (RoboCasa pins 3.3.1, whose
  whole-scene solve threw its lightest objects off the counters), and an object that does
  not stand still upright on a flat top -- one that tips over or keeps rolling -- is drawn
  again.
* Both engines also provide the scene source `test`: a flat floor with one worktop at a
  fixed height, identical on both engines, used for cross-engine comparison (§5).

* Headless by default. `--mujoco` opens a MuJoCo window **in the simulation process** —
  only the process holding the physics can draw it. Ending the simulation, by closing the
  window or stopping the process, ends every spawned robot with it, with the cleanup of
  §2.3.

Each engine must accept every robot defined in the robot specification through the
shared spawn path (§2.3). Only the engine actually used needs setup. A moved or
copied checkout repairs itself on the next run of any entry point.

### 2.2 Starting a simulation — `kitchen.sh start`

```sh
kitchen.sh start [--engine molmospaces|robocasa] [--scene <source>:<id>] [--mujoco]
                 [--objects <set>] [--sim-port <p>]
```

* One engine per run (default `molmospaces`). The simulation starts with the scene alone
  and no robot. `start` refuses any flag its `--help` does not list.
* **`--scene <source>:<id>`** is the one scene flag, with the same form on every engine.
  Each engine names its own sources and default scene (§2.1), and `--help` lists them. A
  source the chosen engine does not have is refused with a message naming the engine that
  has it, and an id outside the source's range is refused with that range.
* **`--objects <set>`** stages the objects of one **task set** or **table set** (§2.3) in
  place of the six worktop objects. Without it nothing differs from a simulator that has no task sets. An
  unknown set is refused with the list of sets, and a set the chosen engine does not have is
  refused naming the engine that has it, both before anything is loaded. A scene where the
  set cannot be staged is refused too (§2.3).
* The simulation process owns the physics and all rendering. It accepts spawn requests on
  the local port `--sim-port` (default `9080`), refusing to start when that port is taken.
  The same port also returns, on request, an offscreen render of the current scene from a
  given viewpoint and a spawned robot's joint and pose readings, headless or not. Both are
  simulator-private and never reach a wire.
* The **worktop** is the surface the reference project's worktop survey ranks first. On iTHOR
  and ProcTHOR scenes, and on `test`: the fixed, table-height (0.35-1.30 m) top surfaces
  of the scene's bodies, those holding the task's own categories (plate, apple) and
  reachable loose objects first, as the reference's `find_grasp_targets` ranks them, and
  with nothing graspable anywhere the largest such top. On RoboCasa: the roomiest counter
  region RoboCasa's `get_reset_regions` reports. It is a deterministic function of the
  scene; a scene with none has no worktop. On the default scenes it is FloorPlan1's island
  (top 1.100 m) and RoboCasa layout 1's counter run (top 0.920 m).
* **The worktop objects are part of the scene**: `start`, headless or
  with `--mujoco`, on either engine, loads the six worktop objects of §2.3 on the worktop
  with the scene — the objects the reference project's `kitchen.sh` showed with its default
  arm — staged at their **staging spot**: the first of the reference survey's spots where
  all six stand on the surface free of interpenetration deeper than 1 mm with the scene and
  one another, the loose scene objects in their area cleared. Only the survey's first 40
  spots are tried; when none of them is clear, the scene starts without the six objects
  and says so. No robot takes part in staging them. They do not depend on any robot being
  spawned, and exist before, while and after one. A scene with no worktop has none.
* Headless by default. `--mujoco` opens a MuJoCo window **in the simulation process** —
  only the process holding the physics can draw it. Ending the simulation, by closing the
  window or stopping the process, ends every spawned robot with it, with the cleanup of
  §2.3. The window opens on the scene overview: a free camera looking
  at the worktop's centroid on the floor from 14 m, azimuth 90°, elevation −70° — the
  worktop's room from above with its neighbours — or, on a scene with no worktop, the
  whole scene. Where something hides the worktop from there (iTHOR rooms have ceilings,
  RoboCasa wall cabinets hang over the counter), the camera looks at the worktop from
  the clearest of a fixed set of directions (elevations −70°, −50°, −35°; azimuths every
  45°), as far back as it still sees it, at most 14 m. Only the opening view is set; a
  spawn reloading the model keeps the camera where the user left it.
* There is no reset service: a world is reset by ending the simulation and starting it
  again. A simulation whose physics state is no longer finite cannot recover: it reports the
  time and the body on standard error, tells every spawn, and ends with a non-zero status.

### 2.3 Spawning a robot — `spawn.sh`

```sh
spawn.sh <id> [--placement worktop|floor] [--at <x> <y> <deg>] [--sim-port <p>] [--port <p>]
```

* `<id>` is one robot id in the robot specification. `spawn.sh --help` lists every
  accepted id with its name, and gives no example id that list lacks. `spawn.sh` refuses
  any flag its `--help` does not list. An unknown id is refused with the same list of
  accepted ids and names. The robot specification is the robot registry. A robot whose
  required files are missing is refused with a message naming `run.sh setup`.
* It adds the robot to the simulation running on `--sim-port` (default `9080`) without
  restarting it, and refuses, with a message, when no simulation is running there.
  Successful addition and removal preserve simulation time and the current poses, joint
  states and velocities of surviving robots and scene objects, as well as ongoing
  controller and watchdog state. Model changes must not artificially reinitialize them;
  subsequent normal physical interaction may change their state. The one exception is the
  loose scene objects a worktop robot's staging clears (**Worktop objects** below): they
  leave the scene while that robot is there, and its removal returns each with the pose and
  velocity it had when it was cleared.
* **Admission.** Each robot id may have at most one pending or running instance in a
  simulation. Refuse a duplicate id, and refuse a new spawn request while another startup
  is in progress, with a diagnostic. Admission reserves the id, placement and required
  wire ports against conflicting requests. A failed attempt releases only its own
  reservations; ending a successful spawn makes its id available again.
* **All-or-nothing startup.** A spawn succeeds only when the physical robot and all its
  required wires are ready to accept their recorded commands and provide their required
  outputs. Once all are ready, `spawn.sh` prints one readiness line naming each wire and its
  port and stays in the foreground. Every refusal, failed startup or wire-failure
  termination exits with a non-zero status after cleanup, as does a spawn ended because
  the simulation ended; a spawn ended by `SIGINT` or `SIGTERM` delivered to it exits with
  status zero. A failed attempt removes the robot and all resources created by that attempt,
  releases its wire ports and placement reservation, and does not disturb existing robots.
* It serves the robot's vendor interface on its own rosbridge websocket on `--port`
  (default `9090`), refusing a port that is taken. Each wire has its own ROS graph;
  robots in one simulation share only the physics. The interface may be manufacturer-
  provided or an explicitly identified community interface, as the robot specification
  defines.
* The interface is bare, as on the real robot; there is no namespace option. Every spawn
  runs its own ROS graph, so robots sharing one simulation never share or collide on names.
* **Placement.** `--placement` (default `worktop`) stands the robot on the worktop or on
  the floor. On the worktop it stands on a spot clear of the objects there; spawning onto
  the worktop of a scene with none, one already holding a robot (unless the place is
   chosen, below), or one with no clear spot, is refused. A worktop robot is tried, in order, at the reference survey's spots
   (**Terms**): on iTHOR, ProcTHOR and `test`, the
   reference's tabletop search — the robot at the rim of the worktop facing in, with the
   most of its forward workspace over the worktop — first; on RoboCasa, the reference's
   spot against the back edge of the roomiest counter, facing the room, then the
   reference's tabletop search over the counter tops, then spots against a counter's front
   edge facing the wall. The first spot is the reference's own choice, and it is taken
   whenever it meets every requirement below. The search is bounded: only the survey's
   first 600 spots are tried, and it ends at the 40th spot that is supported and
   camera-clear but where the robot or its worktop objects fail the requirements below;
   finding no spot within these bounds, the spawn is refused. With its worktop objects
   staged and the loose objects in its working area cleared, a worktop robot's clearance
   is judged on its own collision geometry, not on its bounding box. A robot on the floor faces open floor. The
   floor search, and a mobile robot's search on the worktop, are bounded too: the free spots are
   tried by their clearance to the nearest obstacle, most first, only the first 400; at each spot
   the 8 of its 16 headings (multiples of 22.5°) facing the longest run of open surface; and the
   search ends at the 6th spot and heading on the floor (the 40th on the worktop) that is
   supported, has its travel and is camera-clear but where the robot fails the requirements
   below; finding no spot within these bounds, the spawn is refused. The
   spot and heading are a
  deterministic function of the scene, the placement, the robot id and the world as it is
  (the robots already present and where the loose objects are). On either placement, camera
   clearance means that a deterministic 7-column by 5-row grid of rays evenly spanning each
   camera's image frustum has no hit on furniture, walls or earlier robots within 0.8 m of
   the lens;
   exclude the spawned robot's own body, its worktop objects and the surface it stands on
   (the worktop top or the floor) from this test. This is a near-field clearance
   criterion, not a requirement that the rendered scene contain no visible furniture.
    A mobile robot (every `kind` but `arm`) **on the floor** can drive forward at least
    0.5 m, back and to each side at least 0.25 m, and turn in place, without unintended
    contact, with its entire support footprint remaining supported throughout those paths
    and clear of unsupported edges. Intended support contacts are allowed. On the worktop
    a mobile robot has no travel requirement: it is placed where its
    footprint is supported and clear, even on a top too small to drive or walk on, and its
    motions are then its own to keep on the surface.
  The entire initial robot configuration must be supported and free of unintended
  interpenetration with the scene or earlier robots; intended support contacts are
  allowed. Each worktop object must stand on the surface the robot stands on
  and be free of interpenetration deeper than 1 mm with the scene, the robot and the other
  objects. If no placement satisfies all applicable requirements, spawning
  refuses with a diagnostic and leaves no robot or wire resources behind.
* **Chosen place.** `--at <x> <y> <deg>` stands an arm on the worktop with its base frame at
  the world x and y (m) given and its heading (degrees, 0 along world +x), exactly, so that
  several arms can share one worktop, each with its own wire. It goes only with
  `--placement worktop` and a robot of `kind` `arm`; anything else is refused. Nothing is
  searched for, moved, staged or cleared: earlier robots and every scene object stay as they
  are. The spawn is refused, saying why, when the worktop does not carry the arm's whole base
  there, when the arm in its home pose would interpenetrate the scene, an object or an earlier
  robot by more than 1 mm, or while the six objects stand moved around an arm placed without
  a chosen place, since they return when that arm leaves. Camera clearance is not required:
  whoever chose the place chose what its cameras see. A chosen place is the only way onto a
  worktop that already holds a robot.
* **Worktop objects.** The scene is more than what its loader builds: its six worktop
  objects are the scene's own, staged at `start` and independent of robots — a robot's
  spawn never brings, removes or counts them.
  The six objects are:

  * apple
  * plate
  * bowl
  * mug
  * tomato
  * egg

  They are loaded from the selected engine's own objects.
  They are staged at the reference's poses in its arm's base frame, that frame at the
  staging spot (§2.2) with its heading, each object resting on the top face. Every loose scene
  object (a body with a free joint, not a robot's) any of whose
  body origins lies within 0.55 m of that frame's origin, horizontally, and between 0.15 m below
  and 0.45 m above it is cleared at start: it is held still 50 m under the scene. No
  camera, reset, solver setting or anything else of the reference's task comes with them,
  and nothing about them reaches a wire: the vendor interface is unchanged.
  **Arms and the objects.** A worktop robot is placed where the scene's objects are — its
  base at the staging spot, with its heading — when it fits there under every requirement
  above; the objects are then untouched. An arm that does not fit there is placed at the
  first of the reference survey's spots where it does (within the bounds of *Placement*),
  and for as long as it is there the six objects stand staged around it at the same
  reference poses in its base frame, the loose scene objects in that area cleared too;
  when it is removed the six objects are back where the scene staged them and
  the objects cleared for it return with the pose and velocity they had when cleared. In
  a scene that started without the six objects (§2.2) an arm stands alone at the first of
  the reference survey's spots where it fits: no objects come with it and nothing is
  cleared. An arm at a chosen place moves none of them either. A robot on the floor, and a mobile robot on the worktop, moves none of them.
  The spawn's reply and the control port's `robots` and `scene` answers name the objects
  an arm stands among and the scene objects cleared for them; `scene` also names the
  scene's own. The reBot Arm B601-RS fits at the staging spot of `ithor:1` and of `test`;
  on `robocasa:1-1` its home pose, folded back 0.26 m behind its base, would reach 60 mm
  into the wall behind the counter there, so it stands at the first of the reference
  survey's spots where it fits, with the six objects around it.
* **Task sets.** A task set is the objects of one task, staged with `--objects <set>` (§2.2)
  in place of the six worktop objects, on the `robocasa` engine only. The tasks are adapted
  from RoboCasa's task classes `WeighIngredients` and `PackDessert`; they are not the same
  tasks: the objects, their places and the sentence are this simulator's. Everything this
  specification says of the six worktop objects holds for the objects of the chosen set,
  with the differences below.

  | Set | Adapted from | Task |
  | --- | --- | --- |
  | `mustard-scale` | `WeighIngredients` | Put the mustard bottle upright on the digital scale. |
  | `marshmallow-box` | `PackDessert` | Put the marshmallow in the box that holds the chicken drumstick. Then move the chicken drumstick from that box to the empty box. |

  | Set | Object | Model | Mass |
  | --- | --- | --- | --- |
  | `mustard-scale` | mustard | `Mustard008` | 250 g |
  | `mustard-scale` | scale | `DigitalScale002` | 400 g |
  | `mustard-scale` | mayonnaise | `Mayonnaise003` | 450 g |
  | `marshmallow-box` | drumstick_box | `Tupperware029` | 100 g |
  | `marshmallow-box` | drumstick | `ChickenDrumstick007` | 100 g |
  | `marshmallow-box` | marshmallow | `Marshmallow005` | 7 g |
  | `marshmallow-box` | empty_box | `Tupperware033` | 100 g |

  * The objects are models of RoboCasa's Lightwheel registry, which `setup` installs; a
    missing one is refused by name, as for the six. Each has the mass of the table, that of
    a real one, not the one of its category's density.
  * Their poses in the arm's base frame are the set's own, not the reference's.
  * The drumstick starts inside drumstick_box, which stands on the surface. Seen from above,
    the drumstick's whole outline lies over the box's inner floor (the box is there at most
    10 mm above the surface), and it is free of interpenetration deeper than 1 mm. Every
    other object of the set stands on the surface itself.
  * As staged and once at rest, the drumstick lies along the long wall of drumstick_box that
    is farther from empty_box, flat: no part of it is more than 50 mm above the surface.
    Between it and that wall 18 to 22 mm are free, and between it and the opposite wall at
    least 44 mm: room for the marshmallow, 29 mm wide, and 15 mm to spare.
  * drumstick_box, see-through in its model, is opaque in the staged copy, because a depth
    camera does not see it otherwise; the model's files are unchanged.
  * Loose scene objects are cleared within 0.90 m of the frame's origin instead of 0.55 m:
    the stretched arm reaches 0.83 m, and the rest is half the width of such an object, so
    that the arm meets none but the task's own.
  * A scene with no worktop, or with no spot among the survey's first 40 where the set stands
    clear, is refused with a message naming the set and the reason; it does not start
    without the objects, as it does for the six.
* **Table sets.** A table set is a task for two arms on one table, staged with
  `--objects <set>` (§2.2) in place of the six worktop objects, on the `molmospaces` engine
  only. Its objects are the simulator's own models and stand relative to the table, not to
  an arm: at places (u, v) in an area of 1.40 × 0.84 m centred on the worktop's top face, u
  along its longer side (+x or +y), v a quarter turn left of u. The control port gives the
  area's corner, where u = v = 0, and heading (`scene`, `staging.scene.frame`).

  | Set | Task |
  | --- | --- |
  | `coffee` | Put the capsule in the machine's holder, lock it in, and set the cup under the outlet. |
  | `charge-phone` | One arm holds the phone while the other plugs its charger in. |

  | Set | Object | u, v (m) | | Mass |
  | --- | --- | --- | --- | --- |
  | `coffee` | tray | 0.282, 0.649 | loose | 960 g |
  | `coffee` | coffee_machine | 0.220, 0.620 | loose | 2196 g |
  | `coffee` | capsule_holder | 0.220, 0.620 | loose | 63 g |
  | `coffee` | capsule | 1.285, 0.420 | loose | 12 g |
  | `coffee` | paper_cup | 1.270, 0.550 | loose | 30 g |
  | `charge-phone` | stand | 0.750, 0.365 | loose | 60 g |
  | `charge-phone` | phone | 0.750, 0.365 | loose | 190 g |
  | `charge-phone` | plug_rest | 1.285, 0.420 | fixed | 10 g |
  | `charge-phone` | charger | 1.150, 0.740 | fixed | 74 g |

  * They are placed as the scene starts, before any robot, and no robot moves them. Every
    loose object of the scene on that worktop is cleared for as long as the simulation runs.
    They stand on the worktop's collision geometry, which a scene may have a few millimetres
    off the drawn top.
  * A scene with no worktop, or with one that is smaller than the area, not level, or where
    the objects do not stand clear, is refused, naming the set and the reason.
  * An arm on that worktop takes its place from `--at` (*Chosen place*); without it the spawn
    is refused, saying so.
  * **`coffee`**: a coffee machine, 262 × 144 × 285 mm, on a round tray, its front turned to
    (0.46, 0.20). Its `lever` turns from 0° (the holder is locked in) to 50° with less than
    6 N at its edge and stays where it is left. The loose capsule holder, light grey, starts in the slot;
    its well is empty, 44 mm wide and 22 mm deep. With the lever up it goes in when offered up
    to 4 mm off sideways or in height, with at most 3 N; locked, it stays in at a pull of
    15 N, and cannot go in. The capsule, 41 mm wide and 25 mm high, seats when it is let go
    5 mm above the well, up to 4 mm off its centre and tilted up to 10°. The empty paper cup is
    64 mm wide and 85 mm high. `outlet` is a point 68 mm ahead of the machine's centre and
    0.14 m above its foot, without mass or contact.
  * **`charge-phone`**: a phone, 75 × 155 × 9 mm, stands landscape on a loose stand, leaning
    back 15°, its middle 80 mm high, its screen facing +u and its port +v. The stand's
    friction with the table is 0.45, so that phone and stand slide at about 1.1 N. A collar
    round the port, 8 mm deep, leads in a plug that is up to 5 mm off sideways or 10° turned.
    The plug, its blue grip 28 × 12 × 7 mm, lies on a fixed rest at the end of a 0.60 m cable from
    the fixed charger block, tip to −v. The plug **snaps in** once it is at least 4.5 mm deep in
    the port, at most 1.5 mm off its centre and 8° off its axis, and has been pressed home with
    3 N for 0.2 s without a break. A phone that nothing holds slides away before that, however fast
    the plug comes, so it takes both arms. A pull of more than 8 N along the port takes
    the plug out again. The phone's screen shows a battery while it is in, and the
    control port says so (`bodies`, `seated`).
* **One wire per robot**: every robot is a single body with one
  interface, served on `--port` in its recorded ROS dialect; there is no assembly and no
  `--arm-port`.
* Every spawned robot presents every camera required by its recorded interface;
  no flag removes one.
* The spawn runs in the foreground. Ending it removes its robot from the simulation,
  removes all its wire containers and releases their host ports and its placement
  reservation, without disturbing other robots.
  If any required wire unexpectedly loses its ability to serve the recorded interface
  after startup, including when its container exits or its serving process fails while
  the container remains running, the owning spawn reports the failure, with the last lines
  the wire printed, and terminates,
  removing its robot and all remaining wires and
  releasing its id, ports and placement reservation. Other robots and surviving world
  and controller state are preserved under the same removal guarantees.
  If the spawn process itself exits abnormally, including by `SIGKILL`, the simulation
  detects it, removes its robot and releases its id and placement reservation, and its
  wire containers are removed and their host ports released, without disturbing other
  robots. When the simulation ends,
  every spawn reports it, removes all its wire containers, releases their host ports and
  exits.

### 2.4 Wires

* Each wire is a Docker container running the ROS distribution specified for its robot
  interface, with rosbridge_suite, published on the host at the wire's port. Its ROS graph
  holds every node of the robot's interface; the simulation process holds the physics and
  rendering and knows nothing of ROS.
* `spawn.sh` builds the images on first use, from pinned sources, and refuses, with a
  message, to run when Docker is not running. Nothing else needs Docker.
* Simulator code reaches a container through a read-only mount, never a copy.
* Only rosbridge is published on the host. A non-ROS port that a recorded node opens (an
  HTTP stream server, say) stays inside the wire's container: it is not part of the ROS
  interface, and publishing it would make robots collide on the same host port.

## 3. Wire interfaces

This section defines the ROS interfaces produced by the simulator.

* **Robot authority** — load the models, physical properties, sensor characteristics
  and control-interface definitions designated by the robot specification. Simulator
  interface contracts reproduce the recorded names, types, frames, parameters and
  periodic rates, using the recorded bare interface names. Robot-specific definitions and source metadata belong to the robot specification.
  Where the recorded boot's `robot_description` and the designated model disagree on joint
  names, axes, limits or zero offsets, the boot's `robot_description` governs both the wire
  and the compiled model; the robot specification documents each difference as an
  adaptation.
* **Sensor calibration** — use the recorded measured calibration or explicitly documented
  estimates identically on both engines. Intrinsics must be internally consistent with
  the rendered camera. Estimates must never be represented as measured physical calibration.
* **Timing** — physics targets real-time operation. Hardware-facing periodic rates and
  command watchdog intervals use elapsed wall time, preserving any interface-specific
  timing semantics recorded by the robot authority. Sensor and feedback timestamps
  represent sample acquisition time in the clock expected by the recorded ROS interface;
  stale samples must not be restamped as newly acquired. When execution cannot keep up,
  warn on the simulation process's standard error when the real-time factor over a
  10 s window falls below 0.90, preserve watchdog deadlines, and do not
  claim that the required rates or physical acceptance bounds were met for that interval.
* **No simulator-private state** — no engine name, contact state or other
  simulator-private state is published.
* **Real-robot fidelity** — every simulated robot reproduces the hardware and behaviour
  defined in the robot specification:
   * it presents exactly the recorded interface: every name, type, frame,
    parameter and periodic rate, except rows marked `optional`, which it does not serve;
  * it answers every command according to the recorded behaviour, including the stop
    command and the presence or absence of a command watchdog;
   * its compiled model reproduces the authoritative geometry, joints and limits, subject
     only to adaptations and estimates explicitly documented under the robot specification;
   * it preserves recorded dimensions, joint axes and limits, masses, inertias, collision
     geometry, actuator mappings, command units, control modes and sensor poses;
   * its links do not pass through each other or its body where the real ones cannot: they
     collide as they do with the scene, except pairs joined or meshed on the robot and those
     the robot specification documents;
   * it moves only through physical contact of its own wheels, feet and grippers, driven
     by its recorded command semantics; no simulator-added base or kinematic motion moves
     it. Contact modelling the source models lack, such as mecanum rollers, is a documented
     adaptation.

  Interface names, types, frames, parameters, command semantics and authoritative model
  properties must match exactly, subject to the documented adaptations permitted by the
  robot authority. Physical motion and sensor accuracy are assessed using the acceptance
  bounds in §5. A violation is a regression even when nothing fails.
* **Engine consistency** — the same robot spawned with the same flags on either engine
  presents:
  * identical node, topic, service and action names and types, including depth topics;
  * identical frame ids and transform-tree structure;
  * identical parameter names and values, `robot_description` included, excluding ROS
    infrastructure as defined under **Terms**.
* **Discovery answers** — `/rosapi` is rosbridge_suite's own, answering as it does on the
  real robot; beside the recorded robot interface it lists only ROS infrastructure as
  defined under **Terms**. Infrastructure must never alter or replace a robot-owned
  name or behaviour.

## 4. Constraints

* Each engine has one venv.
* On macOS the MuJoCo viewer must own the main thread.
* Vendored upstreams (`molmospaces/upstream/`, the robosuite and robocasa checkouts) are
  never modified; out-of-tree robots and scenes are added from outside them. each engine's
  `assets/` is generated and never holds curated files.
* Shared logic exists once: one wire-serving implementation per robot, one spawn path for both engines,
  and one function that stands a robot on the floor or the worktop. Two copies are two
  chances to drift.
* The worktop objects' models are the engines' own (§2.3), installed by each engine's
  `run.sh setup` into its generated `assets/` with the engine's other objects; none is
  curated or committed here.

## 5. Verification

The project must have unit, integration and end-to-end acceptance checks aligning all
components and their observable behaviour with this specification. Physical and sensor
accuracy checks use the acceptance bounds below.

**Acceptance bounds.** A periodic topic's measured rate is within ±10% of its recorded rate
and no gap between consecutive messages exceeds three recorded periods. Every other
recorded physical or sensor figure is reproduced within the tolerance the robot
specification records for it, or exactly where it records none. A periodic topic
not marked `optional` that is absent from the wire, a served periodic topic of the vendor
interface for which the robot specification records no rate, or a rate measurement whose
observation window is shorter than five periods of the topic measured fails the check; it is
never skipped. Rows marked `optional`, ROS infrastructure and topics the robot specification
records as non-periodic are outside this paragraph. Every reference to acceptance bounds
in this document means these.

* **Robot loading** — every robot id in the robot specification can be spawned on each
  engine with its recorded embodiment, physical properties and sensors.
* **Contracts** — each simulator interface contract matches the interface designated by
  the robot specification (names, types, frames, parameters and rates), and every
  published message matches its declared type field for field.
* **Motion and timing** — recorded commands produce the required motion and respect
  limits, stopping and watchdog behaviour. Check rates and timestamps during normal
  operation and the specified watchdog and diagnostic behaviour during overruns.
* **Sensors** — outputs correspond to the simulated world and the recorded sensor poses,
  calibration and characteristics, within the documented acceptance bounds.
* **Lifecycle** — verify successful spawn, rejected and partially failed startup,
  foreground termination, robot removal and whole-simulation shutdown, including wire
  cleanup and isolation of existing robots. Verify duplicate-id and busy-startup refusal,
  reservation release, and preservation of surviving world and controller state when a
  robot is added or removed while another is operating and a scene object has moved.
  Verify that the six worktop objects are in the scene at start with no robot, and after
  every robot is removed; that an arm placed away from them takes them along and removing
  it puts them back where the scene staged them, returning every scene object cleared for
  it with the pose and velocity it had when cleared, while the other robots and scene
  objects keep their state bit for bit; and that a failed addition rolls back the robot and
  its staging together.
  Disable a required wire after successful startup and verify whole-spawn cleanup,
  including container exit and serving-process failure while its container remains
  running. Kill a spawn process, including
  with `SIGKILL`, and verify its robot, containers, ports, id and placement reservation
  are released. Verify the readiness line and the exit status of every termination path.
* **Placement** — verify valid placements and refusal when support, non-interpenetration,
  camera clearance or, on the floor, supported forward, back, side and in-place-turn
  travel cannot be satisfied, and that a mobile robot is placed on a worktop that supports
  its initial pose but not its full travel paths; the support surface is not counted as a camera-clearance hit. Also
  verify the refusals for no worktop, an occupied worktop and no clear worktop spot,
  open-floor facing, repeatable spot and heading for identical inputs, and that every
  refusal leaves no robot or wire resources. Verify a chosen place: two arms on one worktop
  at the exact places given, in either order, the second moving neither the first nor an
  object; the refusals for a place off the worktop, over its edge, through an object or
  another arm, for a robot that is no arm and for the floor; and real time held with both
  arms moving and every camera streaming. Verify the staging: the scene's six objects
  at the first reference survey spot where they stand clear, with no robot involved; for
  a worktop robot the six objects at their poses, standing on the surface, the working
  area's loose objects cleared, and refusal when no spot leaves every object supported
  and clear; an arm in a scene that started without them placed alone, no object added
  or cleared; and both searches' bounds (§2.2, §2.3). Verify each task set: its objects, their
  masses and the opaque copy; the drumstick refused where its outline is not wholly over its
  box's floor, its height and its room to the box's two long walls; the refusals of an
  unknown set, of a set on the other engine and of a scene with no worktop or no clear spot
  for the set; and that without `--objects` the six objects and their scene are unchanged.
* **Reference parity** — on each engine's default scene the staging spot is where the
  reference project's own code stands its arm, run from a checkout of it: xy and surface
  height within 1 µm, heading within 1e-9 rad; the six worktop objects at the reference's
  poses (§2.3) within 1 µm horizontally and in heading; the same scene objects cleared, by
  name. The MolmoSpaces scene as `start` loads it, with no robot, equals the reference's
  default scene with its robot and its six objects left out on both sides: the same
  bodies, geoms and meshes, and pixel-identical renders. A RoboCasa scene is the
  reference's kitchen (the same fixtures, every one where the reference has it but those
  RoboCasa's own fixture placement sets on a counter (§2.1), its six objects at the
  reference's poses) plus RoboCasa's own kitchen
  objects (§2.1), which the reference did not load; verify they stand on the counters, are the same on every start, and that every
  RoboCasa object lies on a counter top and, from the first second on, stays where it is.
* **Evidence** — every robot id has a passing evidence case (see **Terms**) on each engine.
  A motion passes when the recorded feedback shows the commanded displacement within the
  acceptance bounds and the robot comes to rest after its stop command (a drive or walk) or,
  for every other motion, once it has reached its goal or end state. Where the recorded
  interface publishes no measured feedback for a motion, joint or pose readings from
  `--sim-port` taken before and after judge it; the commands always go through the wire.
  Base motions stay within the travel the placement guarantees (§2.3).
* **Engine consistency** — verify exact interface equality as required by §3 and compare
  physical robot behaviour within the same acceptance bounds under equivalent controlled
  conditions on both engines, using the `test` scene; differing household scenes are not
  equivalent conditions.
* As a result, `run.sh` and `kitchen.sh` allow me to spawn a robot there using `spawn.sh` with a selected robot id.