"""How the evaluation of a candidate program ended.

A program only gets a score (`combined_score`) if its evaluation succeeded:
it ran, it passed validation and it reported a finite score. Any other
outcome stores no score (`None`) rather than a made-up one, because a made-up
score (such as 0.0) looks like a very good program for an objective whose
maximum is 0 or whose scores are negative.

A missing score always comes with a reason: the outcome's status and error
text are stored in the program's metadata under `EVALUATION_METADATA_KEY`.
"""

import dataclasses
import math
import numbers
from typing import Any, Dict, Optional, Tuple

EVALUATION_METADATA_KEY = "evaluation"

STATUS_OK = "ok"
"""The program ran, passed validation and reported a finite score."""
STATUS_INVALID = "invalid"
"""The program ran, but it failed validation, raised an error or reported no
finite score."""
STATUS_NO_RESULT = "no_result"
"""The evaluation wrote no results: it crashed or was killed, but not for its
time limit nor by a cancellation (as far as is known)."""
STATUS_TIMEOUT = "timeout"
"""The evaluation wrote no results: it was killed for its time limit."""
STATUS_TIMEOUT_SUSPECTED = "timeout_suspected"
"""The evaluation wrote no results and ran into its time limit, but whether
it was killed for it is unknown (e.g. Slurm without job accounting)."""
STATUS_CANCELLED = "cancelled"
"""The evaluation wrote no results: its job was cancelled."""

STATUSES = (
    STATUS_OK,
    STATUS_INVALID,
    STATUS_NO_RESULT,
    STATUS_TIMEOUT,
    STATUS_TIMEOUT_SUSPECTED,
    STATUS_CANCELLED,
)

TIMEOUT_SUSPECT_FRACTION = 0.95
"""Only when it is unknown whether a job was killed for its time limit: a
job without results is suspected of timing out if it ran for at least this
fraction of the time limit."""

MAX_ERROR_LENGTH = 1000


@dataclasses.dataclass
class EvaluationOutcome:
    """The outcome of evaluating a program, as stored in the database.

    Invariant: `combined_score` is a finite float if and only if
    `status == STATUS_OK`, and then `correct` is `True`.
    """

    status: str
    combined_score: Optional[float] = None
    error: Optional[str] = None
    wall_seconds: Optional[float] = None
    # whether the job was killed for its time limit / cancelled (None: unknown)
    timed_out: Optional[bool] = None
    cancelled: Optional[bool] = None
    public_metrics: Dict[str, Any] = dataclasses.field(default_factory=dict)
    private_metrics: Dict[str, Any] = dataclasses.field(default_factory=dict)
    text_feedback: Any = ""
    stdout_log: str = ""
    stderr_log: str = ""

    @property
    def correct(self) -> bool:
        return self.status == STATUS_OK

    def metadata(self) -> Dict[str, Any]:
        """The record of the outcome stored in the program's metadata."""
        return {
            "status": self.status,
            "error": self.error,
            "wall_seconds": None if self.wall_seconds is None else round(self.wall_seconds, 2),
            "timed_out": self.timed_out,
            "cancelled": self.cancelled,
        }


def as_score(value: Any) -> Optional[float]:
    """`value` as a float if it is a finite real number (not a bool), else `None`."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def format_score(score: Optional[float], precision: int = 4, missing: str = "none") -> str:
    """A score for logs and displays: `missing` if there is no score."""
    return missing if score is None else f"{score:.{precision}f}"


def _truncate(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    text = str(text)
    if len(text) > MAX_ERROR_LENGTH:
        return text[: MAX_ERROR_LENGTH - 3] + "..."
    return text


def classify_evaluation(
    results: Optional[Dict[str, Any]],
    wall_seconds: Optional[float] = None,
    time_limit_seconds: Optional[float] = None,
) -> EvaluationOutcome:
    """Classifies the results of an evaluation job.

    Args:
        results:
            The results loaded from the job's results directory
            (see `shinka.utils.load_results`): `correct` is the content of
            `correct.json` and `metrics` the content of `metrics.json`, each
            `None` if the job did not write the file. `timed_out` and
            `cancelled` say whether the job was killed for its time limit or
            cancelled, `None` (or missing) if unknown. `None` if nothing
            could be loaded at all.
        wall_seconds:
            How long the job ran.
        time_limit_seconds:
            The time limit of the job, if any. Only used to suspect a timeout
            when it is unknown whether the job was killed for it.

    The results files take precedence: a job that wrote them was classified by
    them, even if it was killed afterwards (the flags are still recorded).
    """
    results = results or {}
    correct_payload = results.get("correct")
    metrics = results.get("metrics")
    metrics = metrics if isinstance(metrics, dict) else {}
    outcome = EvaluationOutcome(
        status=STATUS_OK,
        wall_seconds=wall_seconds,
        public_metrics=metrics.get("public") or {},
        private_metrics=metrics.get("private") or {},
        text_feedback=metrics.get("text_feedback") or "",
        stdout_log=results.get("stdout_log") or "",
        stderr_log=results.get("stderr_log") or "",
        timed_out=results.get("timed_out"),
        cancelled=results.get("cancelled"),
    )

    if not isinstance(correct_payload, dict):
        # without `correct.json`, the job never finished its evaluation
        outcome.status, outcome.error = _no_result_reason(
            outcome.timed_out, outcome.cancelled, wall_seconds, time_limit_seconds
        )
        return outcome

    if not correct_payload.get("correct"):
        outcome.status = STATUS_INVALID
        validation_errors = metrics.get("all_validation_errors") or []
        outcome.error = _truncate(
            correct_payload.get("error")
            or "; ".join(map(str, validation_errors))
            or "The evaluation reported the program as incorrect."
        )
        return outcome

    raw_score = metrics.get("combined_score")
    score = as_score(raw_score)
    if score is None:
        outcome.status = STATUS_INVALID
        outcome.error = _truncate(
            "The evaluation reported the program as correct, but "
            f"`combined_score` is not a finite number: {raw_score!r}."
        )
        return outcome

    outcome.combined_score = score
    return outcome


def _no_result_reason(
    timed_out: Optional[bool],
    cancelled: Optional[bool],
    wall_seconds: Optional[float],
    time_limit_seconds: Optional[float],
) -> Tuple[str, str]:
    """The status and error of a job that wrote no results."""
    ran_for = "" if wall_seconds is None else f" after {wall_seconds:.0f}s"
    limit = "" if not time_limit_seconds else f" (time limit: {time_limit_seconds:.0f}s)"
    if cancelled:
        return STATUS_CANCELLED, f"The evaluation was cancelled{ran_for} before it wrote results."
    if timed_out:
        return STATUS_TIMEOUT, f"The evaluation was killed for its time limit{ran_for}{limit}."
    near_limit = bool(
        time_limit_seconds
        and wall_seconds is not None
        and wall_seconds >= TIMEOUT_SUSPECT_FRACTION * time_limit_seconds
    )
    if timed_out is None and near_limit:
        return STATUS_TIMEOUT_SUSPECTED, (
            f"The evaluation wrote no results{ran_for}{limit}; it probably timed out."
        )
    return STATUS_NO_RESULT, f"The evaluation wrote no results{ran_for}: it crashed or was killed."


def evaluation_status(metadata: Optional[Dict[str, Any]]) -> Optional[str]:
    """The evaluation status recorded in a program's metadata, if any."""
    record = (metadata or {}).get(EVALUATION_METADATA_KEY)
    return record.get("status") if isinstance(record, dict) else None


def evaluation_error(metadata: Optional[Dict[str, Any]]) -> Optional[str]:
    """The evaluation error recorded in a program's metadata, if any."""
    record = (metadata or {}).get(EVALUATION_METADATA_KEY)
    return record.get("error") if isinstance(record, dict) else None
