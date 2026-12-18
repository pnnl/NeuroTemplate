"""The package's docs and comments name live classes and the current defaults."""

import re
from pathlib import Path

import neurotemplate
from neurotemplate.control.config import ControlConfig
from neurotemplate.export import graphs
from neurotemplate.metrics import physics
from neurotemplate.modeling import dynamics, gru, thermal
from neurotemplate.modeling.config import ModelingConfig

PACKAGE = Path(neurotemplate.__file__).parent
TEXT = {path: path.read_text(encoding="utf-8") for pattern in ("*.py", "*.md", "*.yaml")
        for path in PACKAGE.rglob(pattern)}


def _mentions(pattern: str, flags=re.IGNORECASE) -> list[str]:
    return [str(path.relative_to(PACKAGE)) for path, text in TEXT.items()
            if re.search(pattern, text, flags)]


def test_no_removed_class_or_default_plant_is_described():
    assert not _mentions(r"\bBlockStack\b|\bRCBlock\b|\bTrainer\b", flags=0)
    assert not _mentions(r"latest (finished )?(model )?run|latest finished one")
    assert dynamics.Blocks and thermal.RCZone and gru.GRUBlock and graphs


def test_the_scenario_count_and_norm_default_match_the_code():
    assert "Four scenarios" in physics.__doc__
    assert not _mentions(r"three physics scenarios")
    assert ModelingConfig().norm_type == "z_score"
    assert not _mentions(r"\[0, ?1\] input space")
    assert ControlConfig.__dataclass_fields__["sysid_run_id"].default == ""
