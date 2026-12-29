from typing import List, Dict, Optional
from shinka.database import Program
from shinka.database.evaluation import evaluation_error


BASE_SYSTEM_MSG = (
    "You are an expert software engineer tasked with improving the "
    "performance of a given program. Your job is to analyze the current "
    "program and suggest improvements based on the collected feedback from "
    "previous attempts."
)


def perf_str(
    combined_score: Optional[float],
    public_metrics: Dict[str, float],
    failure_reason: Optional[str] = None,
) -> str:
    """The performance of a program for a prompt.

    `combined_score` is `None` for a program whose evaluation failed: it has
    no score (not a score of 0), and `failure_reason` says why, if known.
    """
    if combined_score is None:
        lines = ["Combined score to maximize: none (the evaluation failed)"]
        if failure_reason:
            lines.append(f"Evaluation error: {failure_reason}")
    else:
        lines = [f"Combined score to maximize: {combined_score:.2f}"]
    metrics = "; ".join(
        f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}"
        for key, value in (public_metrics or {}).items()
    )
    if metrics:
        lines.append(metrics)
    return "\n".join(lines)


def program_perf_str(program: Program) -> str:
    """`perf_str` for a program, with the reason why it has no score, if any."""
    return perf_str(
        program.combined_score,
        program.public_metrics,
        failure_reason=evaluation_error(program.metadata),
    )


def format_text_feedback_section(text_feedback) -> str:
    """Format text feedback for inclusion in prompts."""
    if not text_feedback or not text_feedback.strip():
        return ""

    feedback_text = text_feedback
    if isinstance(feedback_text, list):
        feedback_text = "\n".join(feedback_text)

    return f"""
Here is additional text feedback about the current program:

{feedback_text.strip()}
"""


def construct_eval_history_msg(
    inspiration_programs: List[Program],
    language: str = "python",
    include_text_feedback: bool = False,
) -> str:
    """Construct an edit message for the given parent program and
    inspiration programs."""
    inspiration_str = (
        "Here are the performance metrics of a set of previously "
        "implemented programs:\n\n"
    )
    for i, prog in enumerate(inspiration_programs):
        if i == 0:
            inspiration_str += "# Prior programs\n\n"
        inspiration_str += f"```{language}\n{prog.code}\n```\n\n"
        inspiration_str += (
            f"Performance metrics:\n"
            f"{program_perf_str(prog)}\n\n"
        )

        # Add text feedback if available and requested
        if include_text_feedback and prog.text_feedback:
            feedback_text = prog.text_feedback
            if isinstance(feedback_text, list):
                feedback_text = "\n".join(feedback_text)
            if feedback_text.strip():
                inspiration_str += f"Text feedback:\n{feedback_text.strip()}\n\n"

    return inspiration_str


def construct_individual_program_msg(
    program: Program,
    language: str = "python",
    include_text_feedback: bool = False,
) -> str:
    """Construct a message for a single program for individual analysis."""
    program_str = "# Program to Analyze\n\n"
    program_str += f"```{language}\n{program.code}\n```\n\n"
    program_str += (
        f"Performance metrics:\n"
        f"{program_perf_str(program)}\n\n"
    )
    # Include program correctness if available
    if program.correct:
        program_str += "The program is correct and passes all validation tests.\n\n"
    else:
        program_str += (
            "The program is incorrect and does not pass all validation tests.\n\n"
        )

    # Add text feedback if available and requested
    if include_text_feedback and program.text_feedback:
        feedback_text = program.text_feedback
        if isinstance(feedback_text, list):
            feedback_text = "\n".join(feedback_text)
        if feedback_text.strip():
            program_str += f"Text feedback:\n{feedback_text.strip()}\n\n"

    return program_str
