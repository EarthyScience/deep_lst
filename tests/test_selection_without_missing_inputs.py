"""The selection without sites whose forcing is missing at every hour
(scripts/assets/selection_without_missing_inputs.py)."""

import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).parents[1] / "scripts" / "assets" / "selection_without_missing_inputs.py"


def load_script():
    spec = importlib.util.spec_from_file_location("selection_without_missing_inputs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_variable_is_missing_only_when_it_has_no_value_at_any_hour():
    script = load_script()
    n_hours = script.HOURS_PER_BLOCK + 10  # across the boundary of two blocks
    column = np.ones((3, n_hours, 2), dtype=np.float32)
    column[0, :, 1] = np.nan  # cell 0, variable 1: never a value
    column[1, :-1, 0] = np.nan  # cell 1, variable 0: a value in the last hour, in the second block
    column[2, ::2, :] = np.nan  # cell 2: gaps only

    missing = script.never_finite(column)

    assert missing.tolist() == [[False, True], [False, False], [False, False]]
