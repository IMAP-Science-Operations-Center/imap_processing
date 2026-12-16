import re
from pathlib import Path

import yaml
from yaml.nodes import MappingNode

CONFIG_DIR = Path(__file__).parents[2] / "cdf" / "config"


def test_cdf_attribute_yaml_keys_are_sorted():
    """Verify CDF metadata attribute mappings stay alphabetized."""
    unsorted_blocks = []

    for path in sorted(CONFIG_DIR.glob("*_attrs.yaml")):
        doc = yaml.compose(path.read_text())
        for top_key_node, top_value_node in doc.value:
            if not isinstance(top_value_node, MappingNode):
                continue

            keys = [key.value for key, _ in top_value_node.value if key.value != "<<"]
            if keys != sorted(keys):
                unsorted_blocks.append(f"{path.name}:{top_key_node.value}: {keys}")

    assert not unsorted_blocks, (
        "CDF metadata attribute keys must be in alphabetical order:\n"
        + "\n".join(unsorted_blocks)
    )


def test_cdf_attribute_yaml_uses_scaletyp_key():
    """Verify ISTP metadata uses SCALETYP, not the legacy SCALE_TYP typo."""
    invalid_lines = []

    for path in sorted(CONFIG_DIR.glob("*_attrs.yaml")):
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if re.search(r"\bSCALE_TYP\b", line):
                invalid_lines.append(f"{path.name}:{line_number}: {line.strip()}")

    assert not invalid_lines, (
        "CDF metadata must use 'SCALETYP' instead of 'SCALE_TYP':\n"
        + "\n".join(invalid_lines)
    )


def test_cdf_attribute_yaml_has_no_duplicate_merge_keys():
    """Verify no attribute mapping repeats the YAML merge key.

    Duplicate ``<<`` keys are not valid YAML. PyYAML used to merge all of
    them, but 6.0.5 keeps only the last one, silently dropping attributes
    such as DEPEND_0. Merge multiple anchors with a single sequence
    instead: ``<<: [*second, *first]`` (earlier anchors win).
    """
    duplicate_blocks = []

    for path in sorted(CONFIG_DIR.glob("*_attrs.yaml")):
        doc = yaml.compose(path.read_text())
        for top_key_node, top_value_node in doc.value:
            if not isinstance(top_value_node, MappingNode):
                continue

            merge_keys = [key for key, _ in top_value_node.value if key.value == "<<"]
            if len(merge_keys) > 1:
                duplicate_blocks.append(f"{path.name}:{top_key_node.value}")

    assert not duplicate_blocks, (
        "CDF metadata mappings must use a single '<<' merge key:\n"
        + "\n".join(duplicate_blocks)
    )
