"""Error messages of the patch parsers for replies in the wrong format.

The fixtures in `fixtures/patch_replies/` are real replies of
gemma-3-12b-it from a `patch_generation` component test run, with the
programs they were asked to change.
"""
import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

from shinka.core.run_safety import CostLedger
from shinka.core.runner import PatchJob
from shinka.edit import apply_diff_patch, apply_full_patch
from shinka.llm.models.result import QueryResult

FIXTURES = Path(__file__).parent / "fixtures" / "patch_replies"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


# ==============================================================================
#       Diff patches
# ==============================================================================

def test_diff_without_separator_is_an_error(tmp_path):
    """The model used `>>>>>>> REPLACE` instead of `=======` as the separator."""
    updated, num_applied, output_path, error, _, _ = apply_diff_patch(
        patch_str=fixture("diff_missing_separator.txt"),
        original_str=fixture("diff_parent.py"),
        patch_dir=tmp_path,
        verbose=False,
    )
    assert num_applied == 0
    assert output_path is None
    assert "found 1 '<<<<<<< SEARCH', 0 '=======', 1 '>>>>>>> REPLACE'" in error
    assert "<<<<<<< SEARCH\n<lines copied verbatim from the current program>\n=======\n" in error
    # no unchanged copy of the parent is written as the new program
    assert not (tmp_path / "main.py").exists()


def test_diff_without_any_block_is_an_error():
    updated, num_applied, output_path, error, _, _ = apply_diff_patch(
        patch_str="<NAME>\nno_change\n</NAME>\n\nThe program is already optimal.",
        original_str=fixture("diff_parent.py"),
        verbose=False,
    )
    assert num_applied == 0
    assert "found 0 '<<<<<<< SEARCH', 0 '=======', 0 '>>>>>>> REPLACE'" in error


def test_diff_with_separator_applies():
    """The same reply, with the separator fixed, applies."""
    reply = fixture("diff_missing_separator.txt")
    reply = reply.replace(">>>>>>> REPLACE", "=======").replace("</DIFF>", ">>>>>>> REPLACE\n</DIFF>")
    updated, num_applied, _, error, _, _ = apply_diff_patch(
        patch_str=reply, original_str=fixture("diff_parent.py"), verbose=False
    )
    assert error is None
    assert num_applied == 1
    assert "points[:, 0] = points[:, 0] / np.max(x)" in updated


# ==============================================================================
#       Full rewrites: extraction
# ==============================================================================

def test_full_code_without_fence_is_not_extracted(tmp_path):
    """The model put the program in <CODE> without a ```python fence.

    The parser must not fall back to the content of <CODE>: a reply in the
    wrong format stays an invalid patch, but the error says what's wrong.
    """
    original = fixture("full_parent.py")
    updated, num_applied, output_path, error, _, _ = apply_full_patch(
        patch_str=fixture("full_code_without_fence.txt"),
        original_str=original,
        patch_dir=tmp_path,
        verbose=False,
    )
    assert num_applied == 0
    assert output_path is None
    assert updated == original
    assert not (tmp_path / "main.py").exists()
    assert "the code in <CODE> is not in a ```python code block" in error
    assert "<CODE>\n```python\n<the complete program>\n```\n</CODE>" in error


def test_full_code_in_other_fence():
    reply = "<NAME>\nx\n</NAME>\n<CODE>\n```text\nprint('hi')\n```\n</CODE>"
    _, num_applied, _, error, _, _ = apply_full_patch(
        patch_str=reply, original_str=fixture("full_parent.py"), verbose=False
    )
    assert num_applied == 0
    assert "the code in <CODE> is in a ```text code block instead of a ```python code block" in error


def test_full_unclosed_fence():
    reply = "<CODE>\n```python\nprint('hi')\n</CODE>"
    _, num_applied, _, error, _, _ = apply_full_patch(
        patch_str=reply, original_str=fixture("full_parent.py"), verbose=False
    )
    assert num_applied == 0
    assert "the ```python code block in <CODE> is not closed with ```" in error


def test_full_without_code_section():
    _, num_applied, _, error, _, _ = apply_full_patch(
        patch_str="I would use a grid.", original_str=fixture("full_parent.py"), verbose=False
    )
    assert num_applied == 0
    assert "your reply has no <CODE> ... </CODE> section" in error


# ==============================================================================
#       Full rewrites: imports outside the EVOLVE-BLOCK
# ==============================================================================

def test_full_import_outside_block_is_an_error():
    """The model added `from scipy.spatial import Voronoi` above the EVOLVE-BLOCK,
    which the parser would discard (the program then fails with a NameError)."""
    _, num_applied, output_path, error, _, _ = apply_full_patch(
        patch_str=fixture("full_import_outside_block.txt"),
        original_str=fixture("full_parent.py"),
        verbose=False,
    )
    assert num_applied == 0
    assert output_path is None
    assert "from scipy.spatial import Voronoi" in error
    # the imports that the original program already has are not reported
    assert "import numpy as np" not in error


def test_full_import_inside_block_applies():
    reply = fixture("full_import_outside_block.txt")
    reply = reply.replace("from scipy.spatial import Voronoi\n", "", 1)
    reply = reply.replace("# EVOLVE-BLOCK-START\n", "# EVOLVE-BLOCK-START\nfrom scipy.spatial import Voronoi\n", 1)
    updated, num_applied, _, error, _, _ = apply_full_patch(
        patch_str=reply, original_str=fixture("full_parent.py"), verbose=False
    )
    assert error is None
    assert num_applied == 1
    assert "from scipy.spatial import Voronoi" in updated


def test_full_repeating_the_original_imports_applies():
    reply = fixture("full_import_outside_block.txt").replace("from scipy.spatial import Voronoi\n", "", 1)
    _, num_applied, _, error, _, _ = apply_full_patch(
        patch_str=reply, original_str=fixture("full_parent.py"), verbose=False
    )
    assert error is None
    assert num_applied == 1


def test_full_import_before_start_marker_only_is_an_error():
    """With only EVOLVE-BLOCK-START, what precedes it is discarded too."""
    reply = "<CODE>\n```python\nimport math\n# EVOLVE-BLOCK-START\ndef place_points(n, rng):\n    return math.pi\n```\n</CODE>"
    _, num_applied, _, error, _, _ = apply_full_patch(
        patch_str=reply, original_str=fixture("full_parent.py"), verbose=False
    )
    assert num_applied == 0
    assert "import math" in error


# ==============================================================================
#       Runner metadata
# ==============================================================================

class FakeLLM:
    """Returns the given replies in order, like the runner's async LLM client."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def get_kwargs(self):
        return {"model_name": "fake"}

    async def query(self, msg, system_msg, msg_history, llm_kwargs):
        self.prompts.append(msg)
        content = self.replies.pop(0)
        history = msg_history + [{"role": "user", "content": msg}, {"role": "assistant", "content": content}]
        return QueryResult(content, msg, system_msg, history, "fake", {}, 0, 0)


def make_patch_job(tmp_path, replies, parent_code):
    runner = SimpleNamespace(
        evo_config=SimpleNamespace(
            num_generations=2, num_branches_per_generation=2, max_patch_attempts=3, language="python"
        ),
        llm=FakeLLM(replies),
        llm_selection=None,
        logger=logging.getLogger("test"),
        results_dir=str(tmp_path),
        lang_ext="py",
        verbose=False,
        cost_ledger=CostLedger(),
    )
    job = PatchJob(
        runner=runner,
        current_gen=1,
        branch_id=0,
        parent_program=SimpleNamespace(code=parent_code),
        archive_programs=[],
        top_k_programs=[],
        system_msg="system",
        user_msg="user",
        patch_type="diff",
        meta_recommendations=(None, None, None),
    )
    return job, runner.llm


def test_successful_retry_clears_error_attempt(tmp_path):
    invalid = fixture("diff_missing_separator.txt")
    valid = invalid.replace(">>>>>>> REPLACE", "=======").replace("</DIFF>", ">>>>>>> REPLACE\n</DIFF>")
    job, llm = make_patch_job(tmp_path, [invalid, valid], fixture("diff_parent.py"))

    asyncio.run(job._generate_patch(novelty_attempt_index=0))

    assert job.meta_patch_data["num_applied"] == 1
    assert job.meta_patch_data["patch_attempt"] == 2
    assert job.meta_patch_data["error_attempt"] is None
    assert job.meta_patch_data["first_reply_status"] == "invalid_patch"
    # the retry prompt explains why the first reply couldn't be parsed
    assert "found 1 '<<<<<<< SEARCH', 0 '=======', 1 '>>>>>>> REPLACE'" in llm.prompts[1]


def test_failed_patch_keeps_error_attempt(tmp_path):
    invalid = fixture("diff_missing_separator.txt")
    job, _ = make_patch_job(tmp_path, [invalid] * 3, fixture("diff_parent.py"))

    asyncio.run(job._generate_patch(novelty_attempt_index=0))

    assert job.meta_patch_data["num_applied"] == 0
    assert job.meta_patch_data["patch_attempt"] == 0
    assert "No SEARCH/REPLACE block could be parsed" in job.meta_patch_data["error_attempt"]
