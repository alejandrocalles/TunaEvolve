"""The fields of a program derived from its row in the database, shared by
`shinka.utils.load_programs_to_df` and `tuna_export`, so that they agree.

This module loads quickly (no import of the database or pandas).
"""

import hashlib
import json
from typing import Any, Dict, List, Mapping, Optional

from shinka.core.provenance import MODEL_CHECKPOINT_METADATA_KEY
from shinka.core.run_safety import ISLAND_COPY_KEY
from shinka.database.evaluation import evaluation_error, evaluation_status


def parse_json(text: Any, default: Any) -> Any:
    """A JSON column of the database, parsed (`default` if empty or invalid)."""
    if text is None or text == "":
        return default
    if not isinstance(text, (str, bytes)):
        return text
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return default


def is_island_copy(metadata: Optional[Mapping[str, Any]]) -> bool:
    """Whether a program is a copy of the initial program on another island,
    which repeats the original's metadata and costs."""
    return bool((metadata or {}).get(ISLAND_COPY_KEY))


def checkpoint_period(metadata: Optional[Mapping[str, Any]]) -> Optional[int]:
    """The training period of the weights that wrote the program, if the local
    model did: the number of times they were trained (0: the base model's
    weights). `None` for the other models."""
    checkpoint = (metadata or {}).get(MODEL_CHECKPOINT_METADATA_KEY)
    return checkpoint.get("period") if isinstance(checkpoint, Mapping) else None


def derived_fields(metadata: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The fields derived from a program's metadata."""
    return {
        # why a program has no score (see shinka.database.evaluation)
        "evaluation_status": evaluation_status(metadata),
        "evaluation_error": evaluation_error(metadata),
        "period": checkpoint_period(metadata),
    }


def text_sha256(text: Optional[str]) -> Optional[str]:
    return None if text is None else hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_sha256(messages: List[Mapping[str, Any]]) -> str:
    """A hash of a prompt, a list of messages with a `role` and a `content`,
    e.g. the `prompt` of a pair of the DPO dataset (`shinka.train.dataset`).
    Other keys of the messages are ignored."""
    canonical = [{"role": message["role"], "content": message["content"]} for message in messages]
    return text_sha256(json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def prompt_messages(metadata: Optional[Mapping[str, Any]]) -> Optional[List[Dict[str, str]]]:
    """The prompt of a program's conversation as the DPO dataset builds it:
    the system message, if any, then the first user message. `None` without a
    conversation (e.g. the initial program)."""
    result = (metadata or {}).get("llm_result")
    history = result.get("new_msg_history") if isinstance(result, Mapping) else None
    if not history or not isinstance(history[0], Mapping) or history[0].get("role") != "user":
        return None
    messages = [{"role": "user", "content": history[0].get("content")}]
    if result.get("system_msg"):
        messages.insert(0, {"role": "system", "content": result["system_msg"]})
    return messages


def conversation_hashes(metadata: Optional[Mapping[str, Any]]) -> Dict[str, Optional[str]]:
    """Hashes of a program's conversation:

    - `prompt_sha256`: the prompt (see `prompt_messages` and `prompt_sha256`),
    - `first_reply_sha256`: the first reply stored, to the original prompt,
      the one DPO trains on,
    - `final_reply_sha256`: the last reply, which produced the code. It
      differs from the first after a failed patch attempt.
    """
    result = (metadata or {}).get("llm_result")
    if not isinstance(result, Mapping):
        return {"prompt_sha256": None, "first_reply_sha256": None, "final_reply_sha256": None}
    prompt = prompt_messages(metadata)
    history = result.get("new_msg_history") or []
    first = history[1] if len(history) > 1 and isinstance(history[1], Mapping) else None
    first_reply = first.get("content") if first is not None and first.get("role") == "assistant" else None
    final_reply = result.get("content")
    return {
        "prompt_sha256": prompt_sha256(prompt) if prompt is not None else None,
        "first_reply_sha256": text_sha256(first_reply) if isinstance(first_reply, str) else None,
        "final_reply_sha256": text_sha256(final_reply) if isinstance(final_reply, str) else None,
    }
