"""The engines' setup and repair (spec §2.1, §4): a moved or copied checkout repairs itself
(the venv's recorded paths, MolmoSpaces' absolute asset links), setup installs the engine's
own worktop objects and checks them, and the vendored upstreams are never modified."""

import os
import subprocess
import sys

import pytest

from conftest import SIM, SHARED


def run(*args, env=None):
    return subprocess.run([sys.executable, *map(str, args)], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=60, env=env)


def test_a_moved_venv_is_rewritten_to_its_new_place(tmp_path):
    """uv's absolute paths -- `bin/activate`, script shebangs, `.pth` files and editable
    finders -- name the old checkout until `relocate_venv.py` rewrites them."""
    old, new = tmp_path / "a" / "old" / "sim", tmp_path / "b" / "new" / "sim"
    venv = new / ".venv"
    site = venv / "lib" / "python3.11" / "site-packages"
    site.mkdir(parents=True)
    (venv / "bin").mkdir()
    files = {
        venv / "bin" / "activate": f"VIRTUAL_ENV='{old}/.venv'\nexport VIRTUAL_ENV\n",
        venv / "bin" / "mjpython": f"#!{old}/.venv/bin/python3\nimport sys\n",
        site / "_upstream.pth": f"{old}/upstream\n",
        site / "__editable___pkg_finder.py": f"MAPPING = {{'pkg': '{old}/upstream/pkg'}}\n",
    }
    for path, text in files.items():
        path.write_text(text)
    tool = SHARED / "tools" / "relocate_venv.py"
    assert run(tool, venv, "--check").returncode == 1
    assert run(tool, venv).returncode == 0
    for path in files:
        text = path.read_text()
        assert str(old) not in text and str(new) in text, (path.name, text)
    assert run(tool, venv, "--check").returncode == 0


def test_moved_asset_links_are_pointed_at_this_checkouts_cache(tmp_path):
    """MolmoSpaces' absolute asset links into a cache that moved are re-pointed into this
    checkout's cache; a link this cannot account for is left alone."""
    assets, cache = tmp_path / "assets", tmp_path / "data" / "mujoco"
    (cache / "objects" / "thor").mkdir(parents=True)
    (cache / "objects" / "thor" / "Apple.xml").write_text("<mujoco/>")
    (assets / "objects").mkdir(parents=True)
    gone = tmp_path / "gone" / "data" / "mujoco"
    (assets / "objects" / "thor").symlink_to(gone / "objects" / "thor")
    (assets / "objects" / "Apple.xml").symlink_to(gone / "objects" / "thor" / "Apple.xml")
    (assets / "objects" / "Pear.xml").symlink_to(gone / "objects" / "thor" / "Pear.xml")
    env = dict(os.environ, MLSPACES_ASSETS_DIR=str(assets), MLSPACES_CACHE_DIR=str(cache))
    out = run(SIM / "molmospaces" / "tools" / "relink_assets.py", env=env)
    assert out.returncode == 0, out.stdout
    assert os.readlink(assets / "objects" / "thor") == str(cache / "objects" / "thor")
    assert (assets / "objects" / "Apple.xml").read_text() == "<mujoco/>"
    assert os.readlink(assets / "objects" / "Pear.xml") == str(gone / "objects" / "thor" / "Pear.xml")


@pytest.mark.parametrize("engine", ["molmospaces", "robocasa"])
def test_setup_installs_and_checks_the_engines_own_worktop_objects(engine):
    """Spec §2.1, §4: the worktop objects' models are the engine's own, installed by its
    `run.sh setup` with its other objects: setup fetches nothing else for them and ends by
    checking that the six are installed (`worktop_objects.py check <engine>`)."""
    run_sh = (SIM / engine / "run.sh").read_text()
    setup = run_sh.split("do_setup() {", 1)[1].split("\n}", 1)[0]
    lines = [ln.strip() for ln in setup.splitlines() if ln.strip()]
    assert lines[-2:] == ["check_worktop_objects", 'echo ">> setup complete"'], lines[-3:]
    assert "fetch_worktop_objects" not in run_sh
    common = (SHARED / "engine_common.sh").read_text()
    check = common.split("check_worktop_objects() {", 1)[1].split("\n}", 1)[0]
    assert '"$PY" "$SHARED_ROOT/worktop_objects.py" check "$ENGINE_NAME"' in check
    assert not (SHARED / "objects").exists() and not (SHARED / "tools" / "fetch_objects.py").exists()


def test_the_worktop_objects_check_names_what_is_missing(tmp_path):
    """`worktop_objects.py check <engine>` exits non-zero, naming the models, on an assets
    tree without them."""
    env = dict(os.environ, MLSPACES_ASSETS_DIR=str(tmp_path), ROBOCASA_ASSETS_DIR=str(tmp_path))
    for engine in ("molmospaces", "robocasa"):
        out = run(SHARED / "worktop_objects.py", "check", engine, env=env)
        assert out.returncode == 1 and "missing" in out.stdout and engine in out.stdout, out.stdout


UPSTREAMS = [SIM / "molmospaces" / "upstream", SIM / "robocasa" / "upstream" / "robosuite",
             SIM / "robocasa" / "upstream" / "robocasa"]


@pytest.mark.parametrize("upstream", UPSTREAMS, ids=lambda p: str(p.relative_to(SIM)))
def test_vendored_upstreams_are_unmodified(upstream):
    if not (upstream / ".git").exists():
        pytest.skip(f"{upstream.relative_to(SIM)} is not checked out (run.sh setup)")
    out = subprocess.run(["git", "-C", str(upstream), "status", "--porcelain"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout == "", out.stdout[-2000:]
