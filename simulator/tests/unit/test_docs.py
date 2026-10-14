"""The simulator's own documents describe what the specification requires: one body and one
wire per robot (spec §2.3), no assembly and no `--arm-port`; and the six worktop objects
the specification names, the engines' own (§2.3, §4), not the reference's YCB set."""

import pytest

from conftest import SIM

DOCS = [SIM / "README.md", SIM / "tests" / "README.md", SIM / "spawn.sh"]


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(SIM)))
def test_no_composite_robot_is_documented(doc):
    text = doc.read_text().lower()
    for word in ("--arm-port", "composite"):
        assert word not in text, f"{doc.name} mentions {word!r}"


@pytest.mark.parametrize("doc", [SIM / "README.md", SIM / "kitchen.sh"],
                         ids=lambda p: str(p.relative_to(SIM)))
def test_the_worktop_objects_are_the_specifications(doc):
    text = doc.read_text()
    for word in ("banana", "lemon", "ycb"):
        assert word not in text.lower(), f"{doc.name} mentions {word!r}"
    assert "tomato" in text and "egg" in text
