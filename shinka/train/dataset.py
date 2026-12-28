"""Datasets for RL Training of LLMs."""
from shinka import database
import logging
from typing import List, Dict, Tuple, Optional, Union
import math
import random
import itertools
import datasets
import dataclasses
import pathlib

logger = logging.getLogger(__name__)

class EmptyPreferenceDatasetError(ValueError):
    """Raised when no preference pairs could be built from the database."""

@dataclasses.dataclass
class Message:
    """Represents a message in a conversation with an LLM."""
    role: str
    content:str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}

@dataclasses.dataclass
class Sample:
    """A response of the LLM to the original prompt of a generation."""
    program: database.Program
    prompt: List[Message]
    response: Message

@dataclasses.dataclass
class ProgramSamples:
    """The samples that can be extracted from the conversation of a program.

    Attributes:
        final:
            The response that produced the program, if it answered the
            original prompt directly, i.e. the first stored reply was a valid patch.
            `None` if the program needed retries: its final response answers
            error feedback rather than the original prompt.
        failed_first:
            The first response to the original prompt, if it failed to
            produce a valid patch. It can only be used as a rejected response.
    """
    final: Optional[Sample] = None
    failed_first: Optional[Sample] = None

def select_window(programs: List[database.Program], dataset_window: Optional[int]) -> List[database.Program]:
    """The programs of the last `dataset_window` generations (all of them if `None`)."""
    if dataset_window is None or not programs:
        return list(programs)
    latest = max(program.generation for program in programs)
    return [program for program in programs if program.generation > latest - dataset_window]


def chosen_score_threshold(programs: List[database.Program], percentile: Optional[float]) -> Optional[float]:
    """The score at the given percentile (in [0, 1]) of the correct programs,
    with linear interpolation, or `None` if `percentile` is `None` or no
    program is correct.

    Only correct programs count: they are the only ones with a score
    (incorrect or failed programs have none), and chosen programs are always
    correct.
    """
    if percentile is None:
        return None
    scores = sorted(
        program.combined_score for program in programs
        if program.correct and program.combined_score is not None
    )
    if not scores:
        return None
    position = percentile * (len(scores) - 1)
    lower = math.floor(position)
    upper = min(lower + 1, len(scores) - 1)
    return scores[lower] + (scores[upper] - scores[lower]) * (position - lower)


def build_dpo_dataset(
    programs: List[database.Program],
    save_path: Optional[pathlib.Path] = None,
    dataset_window: Optional[int] = None,
    percentile_threshold_for_chosen_program: Optional[float] = None,
) -> Union[datasets.Dataset, datasets.IterableDataset]:
    """Returns a preference dataset from the given list of programs for DPO training.

    See https://huggingface.co/docs/trl/en/dataset_formats#preference for more
    information on this dataset format.

    Only responses to the original prompt of a generation are used:
    - responses of programs whose first reply was a valid patch are used
      as chosen (correct programs) or rejected (lower score or incorrect),
    - first responses that failed to produce a valid patch are used as rejected.
    Responses to error feedback from retried patch attempts are discarded.

    Args:
        programs:
            A list of programs to build the dataset from.

            All programs should be compatible with the
            `extract_samples()` function below.

            It is expected that every generation of programs will have
            multiple correct programs per generation and that all the programs
            in a given generation will have have the same
            prompt as extracted by `extract_samples()`.
        save_path:
            If not `None` the generated dataset will be saved to this path.
        dataset_window:
            If not `None`, only the programs of the last `dataset_window`
            generations (counted back from the latest generation among
            `programs`) are used.
        percentile_threshold_for_chosen_program:
            If not `None`, a percentile in [0, 1]: pairs whose chosen program
            scores below that percentile of the scores of the correct programs
            (of the window, if `dataset_window` is set) are dropped.

    Raises:
        EmptyPreferenceDatasetError: No preference pair could be built.
    """
    num_programs = len(programs)
    programs = select_window(programs, dataset_window)
    if dataset_window is not None:
        logger.info(
            f"Dataset window of {dataset_window} generation(s): using {len(programs)} of {num_programs} program(s)"
        )
    threshold = chosen_score_threshold(programs, percentile_threshold_for_chosen_program)
    if percentile_threshold_for_chosen_program is not None:
        logger.info(
            f"Keeping the pairs whose chosen program scores at least {threshold} "
            f"(percentile {percentile_threshold_for_chosen_program} of the correct programs)"
            if threshold is not None else
            "No correct program to compute the score percentile of chosen programs from"
        )
    num_below_threshold = 0

    generations: Dict[int, List[database.Program]] = {}
    for program in programs:
        generations.setdefault(program.generation, []).append(program)

    logger.info(f"Generating preference dataset, {len(generations)} generation(s) found in database")

    def row_generator():
        """Yields rows for the DPO dataset"""
        nonlocal num_below_threshold
        # we group the programs by generation because we assume all programs
        # within the same generation have the same prompt
        # thus, we will only pair-up programs from the same generation

        for gen_id, generation in generations.items():
            final_samples: List[Sample] = []
            failed_first_samples: List[Sample] = []
            for program in generation:
                program_samples = extract_samples(program)
                if program_samples.final is not None:
                    final_samples.append(program_samples.final)
                if program_samples.failed_first is not None:
                    failed_first_samples.append(program_samples.failed_first)

            check_same_prompt(gen_id, final_samples + failed_first_samples)

            # separate the samples by correctness
            correct_samples: List[Sample] = []
            rejected_samples: List[Sample] = []
            for sample in final_samples:
                if sample.program.correct and sample.program.combined_score is not None:
                    correct_samples.append(sample)
                else:
                    rejected_samples.append(sample)
            rejected_samples += failed_first_samples

            logger.info(
                f"Gen {gen_id} has {len(correct_samples)} correct sample(s), "
                f"{len(final_samples) - len(correct_samples)} incorrect sample(s) "
                f"and {len(failed_first_samples)} failed first attempt(s)"
            )

            if not correct_samples:
                if len(generation) > 1 or gen_id != 0:
                    logger.warning(
                        f"Skipping Gen {gen_id} for DPO dataset: "
                        f"found no correct first-attempt samples among {len(generation)} programs"
                    )
                continue # every pair needs at least one correct sample

            # cluster the correct samples by score
            clusters: dict[float, List[Sample]] = {}
            for sample in correct_samples:
                clusters.setdefault(sample.program.combined_score, []).append(sample)

            unique_scores = sorted(clusters.keys())
            logger.info(
                f"Gen {gen_id} has {len(unique_scores)} unique score(s), "
                "starting creation of preference pairs"
            )

            def preference_pairs_generator():
                """Yield preference pairs of samples as a tuple (rejected, chosen)"""
                # pairs of correct samples require at least two unique scores;
                # separate low scores from high scores
                mid = math.ceil(len(unique_scores) / 2)
                low_scores, high_scores = unique_scores[:mid], unique_scores[mid:]
                for low_score, high_score in zip(low_scores, high_scores):
                    rejected_sample = random.choice(clusters[low_score])
                    chosen_sample = random.choice(clusters[high_score])
                    # preference pair of (low_score, high_score)
                    yield rejected_sample, chosen_sample
                for rejected_sample, correct_sample in zip(rejected_samples, itertools.cycle(correct_samples)):
                    # preference pair of (incorrect or failed, correct)
                    yield rejected_sample, correct_sample

            for rejected_sample, chosen_sample in preference_pairs_generator():
                if threshold is not None and chosen_sample.program.combined_score < threshold:
                    num_below_threshold += 1
                    continue
                # for a dataset in conversational format,
                # all three columns ('prompt', 'chosen', 'rejected')
                # expect a list of messages: the prompt holds the system
                # message (if any) and the user message, while the
                # responses are lists of length 1
                yield dict(
                    generation=gen_id,
                    prompt=[message.to_dict() for message in chosen_sample.prompt],
                    chosen=[chosen_sample.response.to_dict()],
                    rejected=[rejected_sample.response.to_dict()],
                    chosen_branch_id=chosen_sample.program.branch_id,
                    rejected_branch_id=rejected_sample.program.branch_id,
                )

    dataset_schema = datasets.Features({
            "generation": datasets.Value('int64'),
            "prompt": datasets.List({"role": datasets.Value('string'), "content": datasets.Value('string')}),
            "chosen": datasets.List({"role": datasets.Value('string'), "content": datasets.Value('string')}),
            "rejected": datasets.List({"role": datasets.Value('string'), "content": datasets.Value('string')}),
            "chosen_branch_id": datasets.Value('int64'),
            "rejected_branch_id": datasets.Value('int64'),
    })

    # the row_generator is meant to be used with Dataset.from_generator
    # for efficieny, however, for debugging purposes, we materialize
    # the rows here and then use Dataset.from_list instead
    rows = [row for row in row_generator()]
    if num_below_threshold:
        logger.info(
            f"Dropped {num_below_threshold} pair(s) whose chosen program scores below {threshold} "
            f"(percentile_threshold_for_chosen_program={percentile_threshold_for_chosen_program})"
        )

    if not rows:
        message = "DPO PREFERENCE DATASET NOT GENERATED because no generation had enough valid programs"
        if dataset_window is not None or percentile_threshold_for_chosen_program is not None:
            message += (
                f" (with dataset_window={dataset_window}, percentile_threshold_for_chosen_program="
                f"{percentile_threshold_for_chosen_program}: {num_below_threshold} pair(s) below the score threshold)"
            )
        logger.fatal(message)
        raise EmptyPreferenceDatasetError(message)

    try:
        dataset = datasets.Dataset.from_list(
            rows,
            features=dataset_schema,
        )
    except Exception as e:
        logger.fatal(f"DPO PREFERENCE DATASET NOT GENERATED due to an exception")
        raise e

    logger.info(f"DPO PREFERENCE DATASET GENERATED with {len(rows)} preference pair(s)")

    if not isinstance(dataset, (datasets.Dataset, datasets.IterableDataset)):
        raise TypeError("DPO dataset must be an instance of datasets.Dataset or datasets.IterableDataset")

    if save_path is not None:
        if isinstance(dataset, datasets.Dataset):
            logger.info(f"Saving preference dataset to {save_path}")
            dataset.save_to_disk(save_path)
        else:
            logger.warning(f"Unable to save preference dataset")

    return dataset

def check_same_prompt(gen_id: int, samples: List[Sample]) -> None:
    """Raises a `ValueError` if the samples of a generation have different prompts."""
    for sample in samples[1:]:
        if sample.prompt != samples[0].prompt:
            logger.error(
                f"Prompt mismatch in Gen {gen_id}: "
                f"Branch {samples[0].program.branch_id} "
                f"and Branch {sample.program.branch_id} "
                f"had different initial prompts"
            )
            raise ValueError("Expected programs in the same generation to have the same initial prompt, found two differnt prompts.")

def extract_samples(program: database.Program) -> ProgramSamples:
    """
    Extracts the responses of the LLM to the original prompt from the
    conversation that generated a program.

    The conversation is `[prompt, response]` if the first reply was a valid
    patch. Otherwise, each invalid reply is followed by a message with error
    feedback, so only the first reply answers the original prompt. Empty or
    incomplete replies are not stored in the conversation.

    Args:
        program:
            The program from which to extract the samples.
            This information is fetched from the program's `metadata` field,
            which should contain the `llm_result` key. Setting this field
            is the responsibility of the runner. The `first_reply_status`
            key ("valid_patch" or "invalid_patch") is used if
            present, otherwise it is inferred from the length of the
            conversation.

    Returns:
        The samples of the program (see `ProgramSamples`), whose prompt is a
        list with the system message (if one was used) followed by the first
        message in the conversation. Samples that cannot be extracted (no
        `llm_result`, or a response without the assistant role or content)
        are `None`.

    Raises:
        KeyError: The relevant messages did not have the correct keys.
        ValueError: The first message does not have the correct role.
    """
    samples = ProgramSamples()

    llm_result = (program.metadata or {}).get('llm_result')
    if llm_result is None:
        if program.generation != 0: # the initial program is not generated by a patch
            logger.warning(
                f"LLM result is None for Gen {program.generation} Branch {program.branch_id}"
                f" - could not extract message history"
            )
        return samples

    assert 'new_msg_history' in llm_result
    history = llm_result['new_msg_history']

    prompt_msg = history[0]
    # the following checks are important for debugging -
    # might want to change these checks if the format of message
    # histories changes
    check_message_keys(prompt_msg)
    if prompt_msg['role'] != "user":
        raise ValueError(
            f"expected the first message of this program's message history to have user role, found {prompt_msg['role']}"
        )

    prompt = [Message(**prompt_msg)]
    # the system message is not part of the message history,
    # but it is sent to the LLM along with it
    system_msg = llm_result.get('system_msg')
    if system_msg:
        prompt.insert(0, Message(role="system", content=system_msg))

    if len(history) < 2:
        return samples

    if 'first_reply_status' in program.metadata:
        first_reply_status = program.metadata['first_reply_status']
    else:
        # programs generated before the runner recorded this status
        first_reply_status = "valid_patch" if len(history) == 2 else "invalid_patch"

    if first_reply_status == "valid_patch":
        # the conversation ends with the first reply, which produced the program
        if (response := extract_response(program, history[1])) is not None:
            samples.final = Sample(program=program, prompt=prompt, response=response)
    elif first_reply_status == "invalid_patch":
        if (response := extract_response(program, history[1])) is not None:
            samples.failed_first = Sample(program=program, prompt=prompt, response=response)

    return samples

def check_message_keys(message: dict) -> None:
    if 'role' not in message:
        raise KeyError("expected messages in this program's message history to have a role, found none")
    if 'content' not in message:
        raise KeyError("expected messages in this program's message history to have content, found none")

def extract_response(program: database.Program, message: dict) -> Optional[Message]:
    """Returns the given message as a response, or `None` if it is not a valid response."""
    check_message_keys(message)
    if message['role'] != "assistant":
        logger.warning(
            f"Expected response in this program's message history to have "
            f"assistant role, found {message['role']} (Gen {program.generation}) Branch {program.branch_id}"
            f" - could not extract response"
        )
        return None
    if not message['content']:
        return None
    return Message(**message)
