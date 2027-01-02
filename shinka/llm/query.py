from collections.abc import Mapping, Sequence
from typing import Any, List, Union, Optional, Dict
import random
from pydantic import BaseModel
import aiolimiter
from .client import get_client_llm
from .models.pricing import (
    CLAUDE_MODELS,
    OPENAI_MODELS,
    DEEPSEEK_MODELS,
    GEMINI_MODELS,
    BEDROCK_MODELS,
    LOCAL_VLLM_MODELS,
    REASONING_OAI_MODELS,
    REASONING_CLAUDE_MODELS,
    ADAPTIVE_THINKING_CLAUDE_MODELS,
    REASONING_DEEPSEEK_MODELS,
    REASONING_GEMINI_MODELS,
    REASONING_AZURE_MODELS,
    REASONING_BEDROCK_MODELS,
)
from .models import (
    query_anthropic,
    query_openai,
    query_deepseek,
    query_gemini,
    query_local_vllm,
    query_anthropic_async,
    query_openai_async,
    query_deepseek_async,
    query_gemini_async,
    query_local_vllm_async,
    QueryResult,
)
import logging

logger = logging.getLogger(__name__)


THINKING_TOKENS = {
    "auto": 0,
    "low": 2048,
    "medium": 4096,
    "high": 8192,
    "max": 16384,
}

# Cap on max_tokens for Claude models that think.
CLAUDE_THINKING_MAX_TOKENS = 16384

# Sampling parameters that can be given per model in `model_kwargs`.
SAMPLING_PARAMS = ("temperatures", "max_tokens", "reasoning_efforts")

# Models whose temperature is always 1.0.
TEMPERATURE_ONE_MODELS = set(
    REASONING_OAI_MODELS
    + REASONING_CLAUDE_MODELS
    + REASONING_DEEPSEEK_MODELS
    + REASONING_GEMINI_MODELS
    + REASONING_AZURE_MODELS
    + REASONING_BEDROCK_MODELS
)
# Claude models whose max_tokens is capped at CLAUDE_THINKING_MAX_TOKENS.
CAPPED_CLAUDE_MODELS = set(
    ADAPTIVE_THINKING_CLAUDE_MODELS + REASONING_CLAUDE_MODELS + REASONING_BEDROCK_MODELS
)
# Models whose reasoning effort is turned into a THINKING_TOKENS budget.
THINKING_BUDGET_MODELS = set(REASONING_GEMINI_MODELS) | (
    set(REASONING_CLAUDE_MODELS + REASONING_BEDROCK_MODELS)
    - set(ADAPTIVE_THINKING_CLAUDE_MODELS)
)
# Models that use the reasoning effort at all.
REASONING_EFFORT_MODELS = (
    set(REASONING_OAI_MODELS + REASONING_AZURE_MODELS + ADAPTIVE_THINKING_CLAUDE_MODELS)
    | THINKING_BUDGET_MODELS
)

_PARAM_TYPES = {
    "temperatures": (int, float),
    "max_tokens": (int,),
    "reasoning_efforts": (str,),
}


def as_param_list(value: Any, param: str) -> list:
    """Return the sampling parameter `param` as a non-empty list of values.

    A single value becomes a one-element list; any sequence (a list, a tuple
    or an OmegaConf ListConfig) becomes a list. Temperatures may be ints or
    floats and come back as floats.
    """
    types = _PARAM_TYPES[param]
    if isinstance(value, Sequence) and not isinstance(value, str):
        values = list(value)
    else:
        values = [value]
    if not values:
        raise ValueError(f"{param} must not be an empty list")
    for v in values:
        if isinstance(v, bool) or not isinstance(v, types):
            names = " or ".join(t.__name__ for t in types)
            raise TypeError(
                f"{param} must be {names}, or a list of them; got {v!r}"
            )
    if param == "temperatures":
        values = [float(v) for v in values]
    return values


def _thinking_budget(r_effort: str, max_tokens: int) -> int:
    """The thinking budget of effort `r_effort` given `max_tokens`."""
    t = THINKING_TOKENS[r_effort]
    return t if t < max_tokens else 1024


def validate_model_kwargs(
    model_names: Union[List[str], str],
    model_kwargs: Optional[Mapping[str, Mapping[str, Any]]],
    max_tokens: Union[List[int], int] = 4096,
    reasoning_efforts: Union[List[str], str] = "auto",
) -> Dict[str, Dict[str, list]]:
    """Check per-model sampling overrides and return them as plain lists.

    `model_kwargs` maps a model name to any of `temperatures`, `max_tokens`
    and `reasoning_efforts`, each a value or a list of values to sample from.
    A parameter a model does not override falls back to the global one.

    Raises ValueError for a model not in `model_names`, for an unknown
    parameter, or for a reasoning effort with no thinking budget on a model
    that needs one. Logs a warning for each override a model-specific rule
    will change or ignore.
    """
    if not model_kwargs:
        return {}
    if isinstance(model_names, str):
        model_names = [model_names]
    if not isinstance(model_kwargs, Mapping):
        raise TypeError(
            "model_kwargs must map model names to their sampling parameters, "
            f"got {type(model_kwargs).__name__}"
        )
    unknown = [name for name in model_kwargs if name not in model_names]
    if unknown:
        raise ValueError(
            f"model_kwargs has overrides for {unknown}, which are not in "
            f"model_names {list(model_names)}"
        )

    resolved = {}
    for name, overrides in model_kwargs.items():
        if overrides is None:
            overrides = {}
        if not isinstance(overrides, Mapping):
            raise TypeError(
                f"model_kwargs[{name!r}] must map parameter names to values, "
                f"got {type(overrides).__name__}"
            )
        bad = [k for k in overrides if k not in SAMPLING_PARAMS]
        if bad:
            raise ValueError(
                f"model_kwargs[{name!r}] has unknown parameters {bad}; "
                f"allowed: {list(SAMPLING_PARAMS)}"
            )
        params = {k: as_param_list(v, k) for k, v in overrides.items()}
        _warn_about_overrides(name, params, max_tokens, reasoning_efforts)
        resolved[name] = params
    return resolved


def _warn_about_overrides(
    name: str,
    params: Dict[str, list],
    max_tokens: Union[List[int], int],
    reasoning_efforts: Union[List[str], str],
) -> None:
    """Log a warning for each override of `name` a model rule changes."""
    prefix = f"model_kwargs[{name!r}]"
    temps = params.get("temperatures")
    if temps is not None:
        if name in ADAPTIVE_THINKING_CLAUDE_MODELS:
            logger.warning(
                f"{prefix}: temperatures {temps} are ignored, {name} rejects "
                "sampling parameters so no temperature is sent"
            )
        elif name in TEMPERATURE_ONE_MODELS and any(t != 1.0 for t in temps):
            logger.warning(
                f"{prefix}: temperatures {temps} are ignored, {name} is a "
                "reasoning model and always uses temperature 1.0"
            )

    tokens = params.get("max_tokens")
    if tokens is not None and name in CAPPED_CLAUDE_MODELS:
        too_big = [m for m in tokens if m > CLAUDE_THINKING_MAX_TOKENS]
        if too_big:
            logger.warning(
                f"{prefix}: max_tokens {too_big} are capped at "
                f"{CLAUDE_THINKING_MAX_TOKENS} for {name}"
            )

    efforts = params.get("reasoning_efforts")
    if efforts is not None and name not in REASONING_EFFORT_MODELS:
        logger.warning(
            f"{prefix}: reasoning_efforts {efforts} are ignored, {name} "
            "takes no reasoning effort"
        )

    if name in THINKING_BUDGET_MODELS and (efforts is not None or tokens is not None):
        if efforts is not None:
            unknown = [e for e in efforts if e not in THINKING_TOKENS]
            if unknown:
                raise ValueError(
                    f"{prefix}: reasoning_efforts {unknown} have no thinking "
                    f"budget; {name} accepts {list(THINKING_TOKENS)}"
                )
        all_efforts = efforts or as_param_list(reasoning_efforts, "reasoning_efforts")
        all_tokens = tokens or as_param_list(max_tokens, "max_tokens")
        if name in CAPPED_CLAUDE_MODELS:
            all_tokens = [min(m, CLAUDE_THINKING_MAX_TOKENS) for m in all_tokens]
        for e in all_efforts:
            if e == "auto" or e not in THINKING_TOKENS:
                continue
            small = [m for m in all_tokens if THINKING_TOKENS[e] >= m]
            if small:
                logger.warning(
                    f"{prefix}: the {THINKING_TOKENS[e]}-token thinking budget "
                    f"of effort {e!r} does not fit in max_tokens {small}; "
                    f"{name} thinks with 1024 tokens there instead"
                )


def sample_batch_kwargs(
    num_samples: int,
    model_names: Union[List[str], str] = "gpt-4o-mini-2024-07-18",
    temperatures: Union[List[float], float] = 0.0,
    max_tokens: Union[List[int], int] = 4096,
    reasoning_efforts: Union[List[str], str] = "",
    model_sample_probs: Optional[List[float]] = None,
    unique_filter: bool = False,
    model_kwargs: Optional[Mapping[str, Mapping[str, Any]]] = None,
):
    """Sample a dictionary of kwargs for a given model."""
    model_kwargs = validate_model_kwargs(
        model_names, model_kwargs, max_tokens, reasoning_efforts
    )
    all_kwargs = []
    attempts = 0
    max_attempts = num_samples * 10  # Prevent infinite loops

    while len(all_kwargs) < num_samples and attempts < max_attempts:
        kwargs_dict = sample_model_kwargs(
            model_names=model_names,
            temperatures=temperatures,
            max_tokens=max_tokens,
            reasoning_efforts=reasoning_efforts,
            model_sample_probs=model_sample_probs,
            model_kwargs=model_kwargs,
        )

        if unique_filter:
            if kwargs_dict not in all_kwargs:
                all_kwargs.append(kwargs_dict)
        else:
            all_kwargs.append(kwargs_dict)

        attempts += 1

    if len(all_kwargs) < num_samples:
        logger.info(
            f"Could not generate {num_samples} unique kwargs combinations "
            f"after {max_attempts} attempts"
        )
        logger.info(f"Returning {len(all_kwargs)} unique kwargs combinations.")

    return all_kwargs


def sample_model_kwargs(
    model_names: Union[List[str], str] = "gpt-4o-mini-2024-07-18",
    temperatures: Union[List[float], float] = 0.0,
    max_tokens: Union[List[int], int] = 4096,
    reasoning_efforts: Union[List[str], str] = "",
    model_sample_probs: Optional[List[float]] = None,
    model_kwargs: Optional[Mapping[str, Mapping[str, Any]]] = None,
):
    """Sample a dictionary of kwargs for a given model.

    A model is drawn first (from `model_sample_probs` if given), then each of
    its sampling parameters is drawn from its list of values: the list in
    `model_kwargs[model]` if the model overrides that parameter, else the
    global one. Model-specific rules then apply (fixed temperature of
    reasoning models, max_tokens cap of thinking Claude models, thinking
    budgets). Run `model_kwargs` through `validate_model_kwargs` first to
    check it and get warnings about overrides those rules change.
    """
    if isinstance(model_names, str):
        model_names = [model_names]

    kwargs_dict = {}
    # perform model sampling if list provided
    if model_sample_probs is not None:
        if len(model_sample_probs) != len(model_names):
            raise ValueError(
                "model_sample_probs must have the same length as model_names"
            )
        if not abs(sum(model_sample_probs) - 1.0) < 1e-9:
            raise ValueError("model_sample_probs must sum to 1")
        kwargs_dict["model_name"] = random.choices(
            model_names, weights=model_sample_probs, k=1
        )[0]
    else:
        kwargs_dict["model_name"] = random.choice(model_names)

    # Resolve the chosen model's parameters: its overrides, else the globals.
    overrides = (model_kwargs or {}).get(kwargs_dict["model_name"]) or {}
    temperatures = as_param_list(
        overrides.get("temperatures", temperatures), "temperatures"
    )
    max_tokens = as_param_list(overrides.get("max_tokens", max_tokens), "max_tokens")
    reasoning_efforts = as_param_list(
        overrides.get("reasoning_efforts", reasoning_efforts), "reasoning_efforts"
    )

    # perform temperature sampling if list provided
    # set temperature to 1.0 for reasoning models
    # omit it for models that reject sampling parameters
    if kwargs_dict["model_name"] in ADAPTIVE_THINKING_CLAUDE_MODELS:
        pass
    elif kwargs_dict["model_name"] in TEMPERATURE_ONE_MODELS:
        kwargs_dict["temperature"] = 1.0
    else:
        kwargs_dict["temperature"] = random.choice(temperatures)

    # perform reasoning effort sampling if list provided
    # set max_completion_tokens for OAI reasoning models
    if kwargs_dict["model_name"] in (REASONING_OAI_MODELS + REASONING_AZURE_MODELS):
        kwargs_dict["max_output_tokens"] = random.choice(max_tokens)
        r_effort = random.choice(reasoning_efforts)
        if r_effort != "auto":
            kwargs_dict["reasoning"] = {"effort": r_effort}

    if kwargs_dict["model_name"] in (REASONING_GEMINI_MODELS):
        kwargs_dict["max_tokens"] = random.choice(max_tokens)
        r_effort = random.choice(reasoning_efforts)
        think_bool = r_effort != "auto"
        if think_bool:
            thinking_tokens = _thinking_budget(r_effort, kwargs_dict["max_tokens"])
            kwargs_dict["extra_body"] = {
                "extra_body": {
                    "google": {
                        "thinking_config": {
                            "thinking_budget": thinking_tokens,
                            "include_thoughts": True,
                        }
                    }
                }
            }

    elif kwargs_dict["model_name"] in ADAPTIVE_THINKING_CLAUDE_MODELS:
        # Thinking is adaptive (on by default for most of these models);
        # effort controls its depth. "auto" keeps the model's default effort.
        kwargs_dict["max_tokens"] = min(random.choice(max_tokens), CLAUDE_THINKING_MAX_TOKENS)
        r_effort = random.choice(reasoning_efforts)
        if r_effort and r_effort != "auto":
            # extra_body: the pinned anthropic SDK predates `output_config`.
            kwargs_dict["extra_body"] = {"output_config": {"effort": r_effort}}

    elif kwargs_dict["model_name"] in (
        REASONING_CLAUDE_MODELS + REASONING_BEDROCK_MODELS
    ):
        kwargs_dict["max_tokens"] = min(random.choice(max_tokens), CLAUDE_THINKING_MAX_TOKENS)
        r_effort = random.choice(reasoning_efforts)
        think_bool = r_effort != "auto"
        if think_bool:
            # a budget that does not fit in max_tokens falls back to 1024
            thinking_tokens = _thinking_budget(r_effort, kwargs_dict["max_tokens"])
            kwargs_dict["thinking"] = {
                "type": "enabled",
                "budget_tokens": thinking_tokens,
            }

    else:
        if (
            kwargs_dict["model_name"] in CLAUDE_MODELS
            or kwargs_dict["model_name"] in BEDROCK_MODELS
            or kwargs_dict["model_name"] in REASONING_CLAUDE_MODELS
            or kwargs_dict["model_name"] in REASONING_BEDROCK_MODELS
            or kwargs_dict["model_name"] in DEEPSEEK_MODELS
            or kwargs_dict["model_name"] in REASONING_DEEPSEEK_MODELS
        ):
            kwargs_dict["max_tokens"] = random.choice(max_tokens)
        else:
            kwargs_dict["max_output_tokens"] = random.choice(max_tokens)

    return kwargs_dict


def query(
    model_name: str,
    msg: str,
    system_msg: str,
    msg_history: List = [],
    output_model: Optional[BaseModel] = None,
    model_posteriors: Optional[Dict[str, float]] = None,
    **kwargs,
) -> QueryResult:
    """Query the LLM."""
    client, model_name = get_client_llm(
        model_name, structured_output=output_model is not None
    )
    if model_name in CLAUDE_MODELS.keys() or "anthropic" in model_name:
        query_fn = query_anthropic
    elif model_name in OPENAI_MODELS.keys():
        query_fn = query_openai
    elif model_name in DEEPSEEK_MODELS.keys():
        query_fn = query_deepseek
    elif model_name in GEMINI_MODELS.keys():
        query_fn = query_gemini
    elif model_name in LOCAL_VLLM_MODELS.keys() or getattr(client, "_has_local_provider", False):
        query_fn = query_local_vllm
    else:
        raise ValueError(f"Model {model_name} not supported.")
    result = query_fn(
        client,
        model_name,
        msg,
        system_msg,
        msg_history,
        output_model,
        model_posteriors=model_posteriors,
        **kwargs,
    )
    return result

async def query_async(
    model_name: str,
    msg: str,
    system_msg: str,
    msg_history: List = [],
    output_model: Optional[BaseModel] = None,
    model_posteriors: Optional[Dict[str, float]] = None,
    rate_limiter: Optional[aiolimiter.AsyncLimiter] = None,
    **kwargs,
) -> QueryResult:
    """Query the LLM."""
    client, model_name = get_client_llm(
        model_name, structured_output=output_model is not None, async_client=True
    )
    if model_name in CLAUDE_MODELS.keys() or "anthropic" in model_name:
        query_fn = query_anthropic_async
    elif model_name in OPENAI_MODELS.keys():
        query_fn = query_openai_async
    elif model_name in DEEPSEEK_MODELS.keys():
        query_fn = query_deepseek_async
    elif model_name in GEMINI_MODELS.keys():
        query_fn = query_gemini_async
    elif model_name in LOCAL_VLLM_MODELS.keys() or getattr(client, "_has_local_provider", False):
        query_fn = query_local_vllm_async
    else:
        raise ValueError(f"Model {model_name} not supported.")
    result = await query_fn(
        client,
        model_name,
        msg,
        system_msg,
        msg_history,
        output_model,
        model_posteriors=model_posteriors,
        rate_limiter=rate_limiter,
        **kwargs,
    )
    return result