"""Full rewrites without EVOLVE-BLOCK markers are applied as before, with a warning."""
import logging

from shinka.edit import apply_full_patch

ORIGINAL = '''"""Place points."""

import numpy as np
from scipy import optimize, spatial

NUM_POINTS = 12


# EVOLVE-BLOCK-START
def place_points(num_points, rng):
    return rng.uniform(0.0, 1.0, size=(num_points, 2))
# EVOLVE-BLOCK-END


def run_experiment(seed: int = 0):
    return place_points(NUM_POINTS, np.random.default_rng(seed))
'''

BLOCK_ONLY = '''def place_points(num_points, rng):
    side = int(np.ceil(np.sqrt(num_points)))
    return np.array([(i % side, i // side) for i in range(num_points)]) / (side - 1)
'''

WHOLE_PROGRAM = '''import numpy as np
from scipy import spatial

NUM_POINTS = 12

def place_points(num_points, rng):
    return rng.uniform(0.0, 1.0, size=(num_points, 2))

def run_experiment(seed: int = 0):
    return place_points(NUM_POINTS, np.random.default_rng(seed))
'''


def reply(code: str) -> str:
    return f"<NAME>x</NAME>\n<DESCRIPTION>x</DESCRIPTION>\n<CODE>\n```python\n{code}```\n</CODE>"


def warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and r.name == "shinka.edit.apply_full"]


def apply(code: str):
    updated, num_applied, _, error, _, _ = apply_full_patch(reply(code), original_str=ORIGINAL, verbose=False)
    assert error is None and num_applied == 1
    return updated


def test_block_only_reply_is_inserted_with_a_warning(caplog):
    updated = apply(BLOCK_ONLY)
    assert BLOCK_ONLY in updated
    message, = warnings(caplog)
    assert "no EVOLVE-BLOCK markers: the whole reply is inserted into the EVOLVE-BLOCK" in message
    assert "repeats" not in message


def test_whole_program_reply_is_inserted_with_a_warning_naming_the_repeated_code(caplog):
    updated = apply(WHOLE_PROGRAM)
    # applied as before: the whole reply ends up in the block
    assert updated.count("def run_experiment") == 2
    message, = warnings(caplog)
    assert "the whole reply is inserted into the EVOLVE-BLOCK" in message
    # `from scipy import spatial` isn't a line of the original, which imports `optimize, spatial`
    assert "It repeats code from outside the EVOLVE-BLOCK (import numpy as np, NUM_POINTS, run_experiment)" in message


def test_reply_with_the_unchanged_outside_code_is_used_with_a_warning(caplog):
    start = ORIGINAL.index("# EVOLVE-BLOCK-START")
    end = ORIGINAL.index("# EVOLVE-BLOCK-END") + len("# EVOLVE-BLOCK-END")
    code = ORIGINAL[:start] + BLOCK_ONLY + ORIGINAL[end:]
    updated = apply(code)
    assert updated.count("def run_experiment") == 1 and BLOCK_ONLY in updated
    message, = warnings(caplog)
    assert "repeats the code outside the EVOLVE-BLOCK unchanged" in message


def test_reply_with_markers_has_no_warning(caplog):
    start = ORIGINAL.index("# EVOLVE-BLOCK-START")
    end = ORIGINAL.index("# EVOLVE-BLOCK-END") + len("# EVOLVE-BLOCK-END")
    code = ORIGINAL[:start] + "# EVOLVE-BLOCK-START\n" + BLOCK_ONLY + "# EVOLVE-BLOCK-END" + ORIGINAL[end:]
    apply(code)
    assert not warnings(caplog)
