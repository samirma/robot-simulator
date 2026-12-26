"""fetch_meshes.py keeps only verified files: a fetched file whose sha256 does not match
meshes.sha256 is refused and nothing unverified is left behind (simulator spec §2.1). The
pinned Drive archive spawn.sh takes vendor packages from is restored whenever the cache does
not hold it verified.

Runs on a temporary robots_specs/ tree with the git fetch stubbed; no network.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import fetch_meshes  # noqa: E402

GOOD = b"the pinned upstream bytes"
REL = "rebot_b601_rs/description/RS/meshes/shared/part.STL"   # a reBotArmController_ROS2 file (fetch_meshes.SOURCES)


@pytest.fixture
def specs(tmp_path, monkeypatch):
    specs = tmp_path / "robots_specs"
    (specs / "rebot_b601_rs").mkdir(parents=True)
    manifest = specs / "meshes.sha256"
    manifest.write_text(f"{hashlib.sha256(GOOD).hexdigest()}  robots_specs/{REL}\n")
    monkeypatch.setattr(fetch_meshes, "SPECS", specs)
    monkeypatch.setattr(fetch_meshes, "MANIFEST", manifest)
    return specs


def _serve(monkeypatch, data: bytes) -> list[str]:
    calls = []

    def fetch_git(key, wanted, stage):
        calls.append(key)
        for rel in wanted.values():
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            (stage / rel).write_bytes(data)

    monkeypatch.setattr(fetch_meshes, "fetch_git", fetch_git)
    return calls


def test_a_mismatching_fetch_is_refused_and_nothing_is_kept(specs, monkeypatch):
    calls = _serve(monkeypatch, b"not the pinned bytes")
    (specs / REL).parent.mkdir(parents=True)
    (specs / REL).write_bytes(b"a stale copy")            # an unverified file already in place
    with pytest.raises(fetch_meshes.Refused) as exc:
        fetch_meshes.main([])
    assert exc.value.code == 1
    assert calls == ["reBotArmController_ROS2"]
    assert not (specs / REL).exists(), "no unverified file is left in place"
    assert not list(specs.glob(".fetch-*")), "the staging directory is removed"


def test_a_matching_fetch_is_kept(specs, monkeypatch):
    _serve(monkeypatch, GOOD)
    assert fetch_meshes.main([]) == 0
    assert (specs / REL).read_bytes() == GOOD
    assert not list(specs.glob(".fetch-*"))
    assert fetch_meshes.main(["--check"]) == 0


# ------------------------------------------------- the pinned Drive archive

ARCHIVE = b"the pinned nested zip"
X3_REL = "rosmaster_x3_plus/meshes/part.STL"


@pytest.fixture
def drive(specs, tmp_path, monkeypatch):
    """Every mesh of a git robot and of the ROSMASTER in place, an empty fetch cache, and the
    Drive tool stubbed: (archive path, calls, what the tool writes)."""
    digest = hashlib.sha256(GOOD).hexdigest()
    (specs / "meshes.sha256").write_text(f"{digest}  robots_specs/{REL}\n"
                                         f"{digest}  robots_specs/{X3_REL}\n")
    for rel in (REL, X3_REL):
        (specs / rel).parent.mkdir(parents=True)
        (specs / rel).write_bytes(GOOD)
    monkeypatch.setattr(fetch_meshes, "CACHE", tmp_path / "cache")
    monkeypatch.setitem(fetch_meshes.DRIVE["yahboom"], "member_sha256",
                        hashlib.sha256(ARCHIVE).hexdigest())
    source = fetch_meshes.DRIVE["yahboom"]           # the path context.json names, too
    archive = tmp_path / "cache" / "drive" / source["drive_id"] / source["member"]
    calls, serves = [], [ARCHIVE]

    def run(cmd, **kw):
        assert "fetch_drive_zip_members.py" in cmd[1], cmd
        assert cmd[cmd.index("--cache") + 1] == str(archive)
        calls.append(cmd[cmd.index("--dest") + 2:])
        if serves[0] is None:                       # the tool failed: it wrote nothing
            return subprocess.CompletedProcess(cmd, 1)
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(serves[0])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(fetch_meshes.subprocess, "run", run)
    return archive, calls, serves


@pytest.mark.parametrize("argv", [[], ["rosmaster_x3_plus"]])
@pytest.mark.parametrize("cached", [None, b"a truncated zip"], ids=["missing", "corrupt"])
def test_the_archive_is_restored_with_every_mesh_in_place(drive, argv, cached):
    archive, calls, _ = drive
    if cached is not None:
        archive.parent.mkdir(parents=True)
        archive.write_bytes(cached)
    assert fetch_meshes.main(argv) == 0
    assert calls == [[]], "the archive alone, no mesh"
    assert archive.read_bytes() == ARCHIVE
    assert fetch_meshes.main(argv) == 0 and len(calls) == 1, "a verified archive is not fetched"


def test_an_archive_that_cannot_be_fetched_is_an_error(drive, specs):
    archive, calls, serves = drive
    serves[0] = None
    with pytest.raises(fetch_meshes.Refused):
        fetch_meshes.main([])
    assert calls and not archive.exists() and not list(specs.glob(".fetch-*"))


def test_check_and_robots_without_an_archive_never_fetch_it(drive):
    archive, calls, _ = drive
    assert fetch_meshes.main(["--check"]) == 0
    assert fetch_meshes.main(["rebot_b601_rs"]) == 0
    assert calls == [] and not archive.exists()


def test_the_drive_tool_fills_the_cache_with_no_file_to_extract(tmp_path, monkeypatch):
    import fetch_drive_zip_members as tool

    cache = tmp_path / "member.zip"

    def download(a):
        with zipfile.ZipFile(a.cache, "w") as z:
            z.writestr("x", "y")

    monkeypatch.setattr(tool, "download_member", download)
    monkeypatch.setattr(sys, "argv", ["tool", "--drive-id", "i", "--outer-bytes", "1", "--member",
                                      "member.zip", "--member-sha256", "0" * 64, "--cache",
                                      str(cache), "--dest", str(tmp_path / "out")])
    tool.main()
    assert cache.is_file() and not (tmp_path / "out").exists()
