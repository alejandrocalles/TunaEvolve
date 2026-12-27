"""Tests of the filters of the preference dataset: the dataset window and
the score percentile of chosen programs."""
import uuid

import pytest

from shinka.database import Program
from shinka.train.configuration import EvoTuneConfig
from shinka.train.dataset import (
    EmptyPreferenceDatasetError,
    build_dpo_dataset,
    chosen_score_threshold,
    select_window,
)


def program(generation, branch_id, correct, score, valid_first_reply=True):
    """A program whose first reply answered its generation's prompt, like the
    runner stores them."""
    prompt = {"role": "user", "content": f"improve the program (generation {generation})"}
    reply = {"role": "assistant", "content": f"reply of generation {generation} branch {branch_id}"}
    history = [prompt, reply]
    if not valid_first_reply:
        history += [{"role": "user", "content": "the patch failed"}, {"role": "assistant", "content": "retry"}]
    return Program(
        id=str(uuid.uuid4()),
        code="",
        generation=generation,
        branch_id=branch_id,
        correct=correct,
        combined_score=float(score),
        metadata={
            "llm_result": {"system_msg": "system", "new_msg_history": history},
            "first_reply_status": "valid_patch" if valid_first_reply else "invalid_patch",
        },
    )


def generation_programs(generation, scores):
    """A generation with correct programs of the given scores and one incorrect program."""
    programs = [program(generation, branch, True, score) for branch, score in enumerate(scores)]
    programs.append(program(generation, len(scores), False, 0.0))
    return programs


def chosen_scores(dataset, programs):
    score = {(p.generation, p.branch_id): p.combined_score for p in programs}
    return [score[(row["generation"], row["chosen_branch_id"])] for row in dataset]


# ==============================================================================
#       Configuration
# ==============================================================================

def test_filters_are_off_by_default():
    config = EvoTuneConfig()
    assert config.dataset_window is None and config.percentile_threshold_for_chosen_program is None


@pytest.mark.parametrize("kwargs", [
    {"dataset_window": 0},
    {"dataset_window": -2},
    {"dataset_window": 2.5},
    {"dataset_window": True},
    {"percentile_threshold_for_chosen_program": -0.1},
    {"percentile_threshold_for_chosen_program": 1.5},
    {"percentile_threshold_for_chosen_program": "high"},
])
def test_invalid_filters_are_refused(kwargs):
    with pytest.raises(ValueError):
        EvoTuneConfig(**kwargs)


def test_valid_filters_are_accepted():
    EvoTuneConfig(dataset_window=1, percentile_threshold_for_chosen_program=0)
    EvoTuneConfig(dataset_window=10, percentile_threshold_for_chosen_program=1)


# ==============================================================================
#       Dataset window
# ==============================================================================

def test_window_keeps_the_last_generations():
    programs = [program(generation, 0, True, 1.0) for generation in range(6)]
    assert [p.generation for p in select_window(programs, 2)] == [4, 5]
    assert [p.generation for p in select_window(programs, 100)] == list(range(6))
    assert select_window(programs, None) == programs
    assert select_window([], 3) == []


def test_without_a_window_every_generation_is_used():
    programs = [p for generation in range(1, 6) for p in generation_programs(generation, [1, 2])]
    dataset = build_dpo_dataset(programs)
    assert sorted(set(dataset["generation"])) == [1, 2, 3, 4, 5]


def test_window_limits_the_generations_of_the_pairs():
    programs = [p for generation in range(1, 6) for p in generation_programs(generation, [1, 2])]
    dataset = build_dpo_dataset(programs, dataset_window=2)
    assert sorted(set(dataset["generation"])) == [4, 5]


# ==============================================================================
#       Score percentile of chosen programs
# ==============================================================================

def test_score_threshold_interpolates_between_correct_programs():
    programs = [program(1, branch, True, score) for branch, score in enumerate([4, 1, 3, 2])]
    programs.append(program(1, 9, False, 100.0))  # incorrect: not counted
    assert chosen_score_threshold(programs, 0.0) == 1
    assert chosen_score_threshold(programs, 0.5) == 2.5
    assert chosen_score_threshold(programs, 1.0) == 4
    assert chosen_score_threshold(programs, None) is None
    assert chosen_score_threshold([program(1, 0, False, 1.0)], 0.5) is None


def test_pairs_with_a_chosen_program_below_the_percentile_are_dropped():
    programs = [p for generation in (1, 2) for p in generation_programs(generation, [1, 2, 3, 4])]
    every_pair = build_dpo_dataset(programs)
    dataset = build_dpo_dataset(programs, percentile_threshold_for_chosen_program=0.75)
    threshold = chosen_score_threshold(programs, 0.75)
    assert 0 < len(dataset) < len(every_pair)
    assert all(score >= threshold for score in chosen_scores(dataset, programs))
    assert any(score < threshold for score in chosen_scores(every_pair, programs))
    # the percentile 0 keeps every pair
    assert len(build_dpo_dataset(programs, percentile_threshold_for_chosen_program=0.0)) == len(every_pair)


def test_percentile_is_computed_over_the_window():
    # old generations with high scores, recent ones with low scores
    programs = [p for generation in (1, 2) for p in generation_programs(generation, [100, 200])]
    programs += [p for generation in (3, 4) for p in generation_programs(generation, [1, 2])]
    # over every program, the median is far above the recent scores
    assert chosen_score_threshold(programs, 0.5) > 2
    dataset = build_dpo_dataset(programs, dataset_window=2, percentile_threshold_for_chosen_program=0.5)
    assert sorted(set(dataset["generation"])) == [3, 4]
    assert all(score >= chosen_score_threshold(select_window(programs, 2), 0.5)
               for score in chosen_scores(dataset, programs))


def test_filters_that_leave_no_pair_are_reported():
    programs = generation_programs(1, [1, 2]) + [program(2, 0, True, 50.0)]
    # generation 2 has a single program: no pair; the threshold drops those of generation 1
    with pytest.raises(EmptyPreferenceDatasetError, match="percentile_threshold_for_chosen_program=1"):
        build_dpo_dataset(programs, percentile_threshold_for_chosen_program=1)
