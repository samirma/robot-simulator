"""The wire images are built from pinned sources (spec §2.4): every ROS package an image
installs is fixed -- by its exact version, or by a dated snapshot of the ROS repository in
place of the live one -- every Ubuntu package by a dated snapshot of the Ubuntu archive, every
PyPI package by its exact version and sha256, and the stock nodes the boots run are the
releases the robot specification records. A changed
image definition is a new image tag, so spawn.sh rebuilds it."""

import hashlib
import re
import shutil
import sys
import types
import zipfile

import pytest

import spawn
import wirecheck
from conftest import SHARED

DOCKER = SHARED / "wire" / "docker"
DISTROS = ("noetic", "jazzy")
UBUNTU = {"noetic": "focal", "jazzy": "noble"}
APT_ROS = re.compile(r"\bros-(noetic|jazzy)-([a-z0-9][a-z0-9-]*)(=\S+)?")
LAYERS = sorted(p.parent.name for p in DOCKER.glob("*/Dockerfile")
                if p.parent.name not in DISTROS)


APT_INSTALL = re.compile(r"\bapt-get(?:\s+-o\s+\S+|\s+-\S+)*\s+install\b")


def install_lines(text: str) -> str:
    """The `apt-get install` commands of a Dockerfile (`apt-get -o <option> install` too),
    continuation lines joined."""
    joined = re.sub(r"\\\n", " ", text)
    return "\n".join(line for line in joined.splitlines() if APT_INSTALL.search(line))


def snapshot(distro: str):
    """The dated snapshot of the ROS repository a distribution's base image installs from."""
    text = (DOCKER / distro / "Dockerfile").read_text()
    m = re.search(rf"http://snapshots\.ros\.org/{distro}/(\d{{4}}-\d{{2}}-\d{{2}})/ubuntu", text)
    return m.group(1) if m else None


@pytest.mark.parametrize("dockerfile", sorted(DOCKER.glob("*/Dockerfile")),
                         ids=lambda p: p.parent.name)
def test_every_ros_package_is_pinned(dockerfile):
    unpinned = []
    for distro, name, pin in APT_ROS.findall(install_lines(dockerfile.read_text())):
        if not pin and snapshot(distro) is None:
            unpinned.append(f"ros-{distro}-{name}")
    assert unpinned == [], f"{dockerfile.parent.name}: {unpinned}"


@pytest.mark.parametrize("distro", DISTROS)
def test_base_images_never_install_from_the_live_repository(distro):
    text = (DOCKER / distro / "Dockerfile").read_text()
    assert re.search(r"^FROM \S+@sha256:[0-9a-f]{64}$", text, re.M), "base image not by digest"
    if snapshot(distro) is not None:
        # the base image's own source for the live repository is taken out, checked at build
        assert re.search(r"! grep -rqs '?packages\.ros\.org", text), distro


@pytest.mark.parametrize("distro", DISTROS)
def test_base_images_install_ubuntu_packages_from_a_dated_archive_snapshot(distro):
    """Every apt source of the Ubuntu archive is one dated snapshot.ubuntu.com snapshot,
    written over the base image's own sources; the build fails if a live one is left."""
    text = (DOCKER / distro / "Dockerfile").read_text()
    stamps = set(re.findall(r"https://snapshot\.ubuntu\.com/ubuntu/(\d{8}T\d{6}Z)", text))
    assert len(stamps) == 1, stamps
    stamp = stamps.pop()
    assert f"org.rsim.ubuntu_snapshot={UBUNTU[distro]}/{stamp}" in text
    readme = " ".join((SHARED.parent / "README.md").read_text().split())
    assert f"{UBUNTU[distro]} {stamp}" in readme, "simulator/README.md cites another snapshot"
    sources = "/etc/apt/sources.list" if distro == "noetic" else \
        "/etc/apt/sources.list.d/ubuntu.sources"
    assert re.search(rf"> {re.escape(sources)} ", text), f"{distro} keeps its live sources"
    assert re.search(r"! grep -rqsE '\(archive\|ports\|security\)\\\.ubuntu\\\.com' "
                     r"/etc/apt/sources\.list /etc/apt/sources\.list\.d", text), distro


def layer_snapshot(layer: str):
    """The dated ROS snapshot a robot layer installs from in place of its base image's, if any."""
    text = (DOCKER / layer / "Dockerfile").read_text()
    m = re.search(r"http://snapshots\.ros\.org/(noetic|jazzy)/(\d{4}-\d{2}-\d{2})/ubuntu", text)
    return m.group(2) if m else None


PIN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*==[A-Za-z0-9.+!-]+ --hash=sha256:[0-9a-f]{64}$")


def pip_installs(layer: str, text: str) -> None:
    """A layer's PyPI installs are pinned: each installs only the requirements file of the
    layer's own directory it names, with --require-hashes and --no-deps, and every line of
    that file is one package by exact version and sha256 -- so pip fetches exactly those
    files and nothing else."""
    for m in re.finditer(r"\bpip3? install\b([^\n&;]*)", text):
        args = m.group(1).split()
        assert "--require-hashes" in args and "--no-deps" in args, (layer, m.group(0))
        assert args.count("-r") == 1, (layer, m.group(0))
        req = DOCKER / layer / args[args.index("-r") + 1].rsplit("/", 1)[-1]
        assert req.is_file() and re.search(rf"source={req.name},target=[^\s,]*/{req.name},ro",
                                           text), (layer, req)
        rows = [line for line in req.read_text().splitlines()
                if line.strip() and not line.startswith("#")]
        assert rows and all(PIN.match(line) for line in rows), (layer, req.name)
        packages = [args[i] for i in range(len(args)) if not args[i].startswith("-")
                    and (i == 0 or args[i - 1] not in ("-r", "--target"))]
        assert packages == [], (layer, packages)


@pytest.mark.parametrize("layer", LAYERS)
def test_robot_layers_install_only_from_dated_snapshots(layer):
    """A robot layer installs from its base image's snapshots or, where its robot's own image
    ships older ROS releases, from the one dated snapshot of the ROS repository that image's
    packages are the builds of, written over the base image's ROS source and signed by the
    snapshot key the base image holds (the build fails if another ROS source is left). It adds
    no other package source; from PyPI only the pinned files `pip_installs` allows."""
    text = re.sub(r"\\\n", " ", (DOCKER / layer / "Dockerfile").read_text())
    assert re.search(r"^FROM \$\{BASE\}$", text, re.M), layer
    assert not re.search(r"add-apt-repository", text), layer
    pip_installs(layer, text)
    writes = re.findall(r">\s*(/etc/apt/\S+)", text)
    if layer_snapshot(layer) is None:
        assert writes == [] and "sources.list" not in text, layer
        return
    distro = wirecheck.interface(layer)["ros_distribution"]
    assert writes == ["/etc/apt/sources.list.d/ros1-snapshots.list"], (layer, writes)
    lines = [line for line in text.splitlines()
             if "snapshots.ros.org" in line and not line.lstrip().startswith("#")]
    assert len(lines) == 1 and f"snapshots.ros.org/{distro}/{layer_snapshot(layer)}/ubuntu" in lines[0]
    assert "signed-by=/usr/share/keyrings/ros1-snapshots-archive-keyring.gpg" in lines[0], layer
    assert re.search(r"! grep -rqs 'packages\.ros\.org", text), layer


@pytest.mark.parametrize("dockerfile", sorted(DOCKER.glob("*/Dockerfile")),
                         ids=lambda p: p.parent.name)
def test_no_simulator_file_is_copied_into_an_image(dockerfile):
    """Spec §2.4: simulator code reaches a container through a read-only mount, never a copy.
    An image copies only the pinned vendor files spawn.sh extracts into its build context
    (context.json's `dest`); a simulator file a build needs is bind-mounted read-only for
    that step alone."""
    import json

    text = re.sub(r"\\\n", " ", dockerfile.read_text())
    spec = dockerfile.parent / "context.json"
    vendor = {item["dest"] for item in json.loads(spec.read_text())["extract"]} \
        if spec.is_file() else set()
    copied = []
    for line in text.splitlines():
        m = re.match(r"\s*(COPY|ADD)\s+(.*)", line)
        if m:
            args = [a for a in m.group(2).split() if not a.startswith("--")]
            copied += [src for src in args[:-1] if src.rstrip("/") not in vendor]
    assert copied == [], f"{dockerfile.parent.name} copies {copied}"
    for m in re.finditer(r"--mount=([^\s]+)", text):
        opts = dict(kv.partition("=")[::2] for kv in m.group(1).split(","))
        if opts.get("type") == "bind":
            assert "ro" in opts or "readonly" in opts or "rw" not in opts, m.group(0)


@pytest.fixture
def docker_dir(tmp_path, monkeypatch):
    """A copy of the image definitions, with Docker stubbed: every tag is missing, and the
    tags spawn.sh would build are recorded instead of built."""
    shutil.copytree(DOCKER, tmp_path / "docker")
    built = []
    monkeypatch.setattr(spawn, "DOCKER_DIR", tmp_path / "docker")
    monkeypatch.setattr(spawn, "docker",
                        lambda *a, **k: types.SimpleNamespace(returncode=1, stdout="", stderr=""))
    monkeypatch.setattr(spawn, "_build", lambda tag, context, args: built.append(tag))
    monkeypatch.setattr(spawn, "_vendor_files", lambda spec, ctx: None)
    monkeypatch.setattr(spawn, "distro_of", lambda robot: wirecheck.interface(robot.id)
                        ["ros_distribution"])
    return tmp_path / "docker", built


@pytest.mark.parametrize("layer", LAYERS)
def test_a_changed_image_definition_is_rebuilt(docker_dir, layer):
    """The image tags are content hashes of the definitions: the same definition gives the
    same tag (no rebuild), a changed base definition gives new base and layer tags, and a
    changed layer a new layer tag on the same base, so spawn.sh never reuses a stale image."""
    root, built = docker_dir
    robot = types.SimpleNamespace(id=layer)
    distro = spawn.distro_of(robot)

    def tags():
        built.clear()
        spawn.ensure_image(robot)
        assert len(built) == 2, built
        return tuple(built)

    base, top = tags()
    assert base.startswith(f"rsim-wire/{distro}:") and top.startswith(f"rsim-wire/{layer}:")
    assert tags() == (base, top)
    dockerfile = root / distro / "Dockerfile"
    dockerfile.write_text(dockerfile.read_text().replace("snapshot.ubuntu.com/ubuntu/2",
                                                         "snapshot.ubuntu.com/ubuntu/1"))
    base2, top2 = tags()
    assert base2 != base and top2 != top
    layerfile = root / layer / "Dockerfile"
    layerfile.write_text(layerfile.read_text() + "LABEL org.rsim.test=1\n")
    base3, top3 = tags()
    assert base3 == base2 and top3 not in (top, top2)


@pytest.fixture
def vendor(tmp_path, monkeypatch):
    """A small pinned archive, an empty fetch cache, and a context.json whose `fetch` copies
    `served` (the archive, unless a test changes it) into the cache."""
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("ws/src/pkg/package.xml", "<package/>")
        z.writestr("ws/src/other/file", "not wanted")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    served, archive = tmp_path / "served.zip", tmp_path / "cache" / "ws.zip"
    archive.parent.mkdir()
    shutil.copy(good, served)
    copy = ("import os, shutil, sys\n"
            "if os.path.exists(sys.argv[1]): shutil.copy(sys.argv[1], sys.argv[2])")
    item = {"archive": "ws.zip", "sha256": hashlib.sha256(good.read_bytes()).hexdigest(),
            "prefix": "ws/src/pkg/", "dest": "vendor/pkg",
            "fetch": [sys.executable, "-c", copy, str(served), str(archive)]}
    return {"extract": [item]}, tmp_path / "ctx", archive, served


@pytest.mark.parametrize("cached", [None, b"a truncated zip"], ids=["missing", "corrupt"])
def test_a_missing_or_corrupt_vendor_archive_is_fetched_again(vendor, cached):
    spec, ctx, archive, _ = vendor
    if cached is not None:
        archive.write_bytes(cached)
    spawn._vendor_files(spec, ctx)
    assert [p.name for p in ctx.rglob("*") if p.is_file()] == ["package.xml"]


def test_a_verified_vendor_archive_is_not_fetched(vendor):
    spec, ctx, archive, served = vendor
    shutil.copy(served, archive)
    spec["extract"][0]["fetch"] = ["/nonexistent/fetch"]      # would raise if run
    spawn._vendor_files(spec, ctx)
    assert (ctx / "vendor/pkg/package.xml").is_file()


@pytest.mark.parametrize("fetched", [None, b"other bytes"], ids=["nothing", "mismatch"])
def test_a_vendor_archive_that_stays_unverified_is_refused(vendor, fetched):
    spec, ctx, _, served = vendor
    served.unlink()
    if fetched is not None:
        served.write_bytes(fetched)
    with pytest.raises(spawn.Refusal, match="run.sh setup"):
        spawn._vendor_files(spec, ctx)
    assert not ctx.exists()


#: The stock packages the wires run, and the client libraries they run on, by the record source
#: that cites their release.
STOCK = {
    "rebot_b601_rs": {"robot_state_publisher": "robot_state_publisher",
                      "tf2_ros": "geometry2", "rclcpp": "rclcpp", "rclpy": "rclpy",
                      "rmw": "rmw", "launch": "launch", "rmw_fastrtps_cpp": "rmw_fastrtps",
                      "fastrtps": "fastdds", "pinocchio": "pinocchio"},
    "so101": {"robot_state_publisher": "robot_state_publisher",
              "joint_trajectory_controller": "ros2_controllers",
              "joint_state_broadcaster": "ros2_controllers",
              "parallel_gripper_controller": "ros2_controllers",
              "controller_manager": "ros2_control", "hardware_interface": "ros2_control",
              "diagnostic_updater": "diagnostics", "pal_statistics": "pal_statistics",
              "tf2_ros": "geometry2"},
    "myagv": {"robot_state_publisher": "robot_state_publisher",
              "joint_state_publisher": "joint_state_publisher", "tf": "geometry",
              "tf2_ros": "geometry2", "tf2": "geometry2", "image_transport": "image_common",
              "camera_info_manager": "image_common",
              "compressed_image_transport": "image_transport_plugins",
              "compressed_depth_image_transport": "image_transport_plugins",
              "theora_image_transport": "image_transport_plugins",
              "roscpp": "ros_comm", "rospy": "ros_comm", "xmlrpcpp": "ros_comm"},
    "rosmaster_x3_plus": {"robot_state_publisher": "robot_state_publisher", "tf": "geometry",
                          "tf2_ros": "geometry2", "tf2": "geometry2",
                          "imu_filter_madgwick": "imu_tools",
                          "robot_localization": "robot_localization",
                          "diagnostic_updater": "diagnostics",
                          "dynamic_reconfigure": "dynamic_reconfigure",
                          "image_transport": "image_common", "camera_info_manager": "image_common",
                          "compressed_image_transport": "image_transport_plugins",
                          "compressed_depth_image_transport": "image_transport_plugins",
                          "theora_image_transport": "image_transport_plugins",
                          "roscpp": "ros_comm", "rospy": "ros_comm", "xmlrpcpp": "ros_comm"},
}
#: The record source of the robot's own image whose ROS snapshot a robot layer installs from.
IMAGE_SOURCE = {"myagv": "myagv_image", "rosmaster_x3_plus": "x3_image"}


def test_the_vendor_workspace_is_the_pinned_revisions():
    """The reBot's layer builds Seeed's packages and the SDK the boot imports at the revisions
    the robot specification records, and never installs the real CAN driver."""
    iface = wirecheck.interface("rebot_b601_rs")
    sources = {s["id"]: s["revision"] for s in iface["sources"]}
    text = (DOCKER / "rebot_b601_rs" / "Dockerfile").read_text()
    assert sources["reBotArmController_ROS2"] in text and sources["reBotArm_control_py"] in text
    assert "third_party/reBotArm_control_py" in text
    for pkg in ("rebotarm_msgs", "rebotarmcontroller", "rebotarm_bringup"):
        assert re.search(rf"--packages-select[^\n]*\b{pkg}\b", text), pkg
    assert not re.search(r"\bpip3? install|install[^\n]*\bmotorbridge\b", text)


@pytest.mark.parametrize("rid", sorted(STOCK))
def test_stock_nodes_are_the_recorded_releases(rid):
    iface = wirecheck.interface(rid)
    distro = iface["ros_distribution"]
    text = (DOCKER / distro / "Dockerfile").read_text()
    layer = DOCKER / rid / "Dockerfile"
    if layer.is_file():
        text += layer.read_text()
    pins = {name.replace("-", "_"): pin[1:] for d, name, pin in APT_ROS.findall(install_lines(text))
            if d == distro and pin}
    sources = {s["id"]: s for s in iface["sources"]}
    wrong = []
    for package, sid in STOCK[rid].items():
        src = sources[sid]
        release = re.search(r"release v?(\d+(?:\.\d+)+)", src["role"]).group(1)
        if package in pins:
            if not pins[package].startswith(f"{release}-"):
                wrong.append(f"{package} {pins[package]}, recorded {release} ({sid})")
        elif not (src["revision"] in text and re.search(rf"\b{package}\b", text)
                  and release in text):
            wrong.append(f"{package}: neither pinned to {release} nor built from {sid} "
                         f"{src['revision'][:8]}")
    assert wrong == [], wrong


@pytest.mark.parametrize("rid", sorted(IMAGE_SOURCE))
def test_a_layers_own_snapshot_is_the_one_its_robot_image_matches(rid):
    """A robot layer that installs from its own dated ROS snapshot uses the one the record's
    reading of the robot's own image names."""
    iface = wirecheck.interface(rid)
    role = " ".join({s["id"]: s for s in iface["sources"]}[IMAGE_SOURCE[rid]]["role"].split())
    snap = layer_snapshot(rid)
    assert snap is not None and f"snapshots.ros.org/{iface['ros_distribution']}/{snap}" in role, \
        (rid, snap)
