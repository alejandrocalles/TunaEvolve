"""The prompts of the sampler are fully formatted: no placeholder is left for the model to read."""
import re

import numpy as np
import pytest

from shinka.core.sampler import PromptSampler
from shinka.database import Program
from shinka.prompts import FULL_SYS_FORMATS

PLACEHOLDER = re.compile(r"\{[a-z_]+\}")

CODE = '''import numpy as np

# EVOLVE-BLOCK-START
def solve():
    return 1
# EVOLVE-BLOCK-END
'''


def program(score: float) -> Program:
    return Program(id=f"p{score}", code=CODE, generation=1, correct=True, combined_score=score, public_metrics={})


@pytest.mark.parametrize("variant", range(len(FULL_SYS_FORMATS)))
@pytest.mark.parametrize("language", ["python", "cpp"])
def test_full_rewrite_prompts_name_the_language(monkeypatch, variant, language):
    sampler = PromptSampler(task_sys_msg="Solve the task.", language=language, patch_types=["full"])
    monkeypatch.setattr(np.random, "randint", lambda low, high: variant)
    sys_msg, user_msg, patch_type = sampler.sample(program(0.5), [program(0.4)], [program(0.6)])
    assert patch_type == "full"
    assert not PLACEHOLDER.search(sys_msg) and not PLACEHOLDER.search(user_msg)
    assert f"```{language}" in sys_msg


def test_crossover_prompts_name_the_language():
    sampler = PromptSampler(task_sys_msg="Solve the task.", language="python", patch_types=["cross"])
    sys_msg, user_msg, patch_type = sampler.sample(program(0.5), [program(0.4)], [program(0.6)])
    assert patch_type == "cross"
    assert not PLACEHOLDER.search(sys_msg) and not PLACEHOLDER.search(user_msg)
    assert "```python" in sys_msg


def test_diff_prompts_have_no_placeholder():
    sampler = PromptSampler(task_sys_msg="Solve the task.", language="python", patch_types=["diff"])
    sys_msg, user_msg, patch_type = sampler.sample(program(0.5), [program(0.4)], [])
    assert patch_type == "diff"
    assert not PLACEHOLDER.search(sys_msg) and not PLACEHOLDER.search(user_msg)


def test_inspirations_heading_is_spelled_correctly():
    sampler = PromptSampler(task_sys_msg="Solve the task.", language="python", patch_types=["diff"])
    _, user_msg, _ = sampler.sample(program(0.5), [program(0.4)], [program(0.6)])
    assert "Here are the performance metrics of a set of previously implemented programs" in user_msg
    assert "prioviously" not in user_msg
