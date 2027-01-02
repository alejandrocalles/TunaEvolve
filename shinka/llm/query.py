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
    AZURE_MODELS,
    LOCAL_VLLM_MODELS,
    REASONING_OAI_MODELS,
    REASONING_CLAUDE_MODELS,
    ADAPTIVE_THINKING_CLAUDE_MODELS,
    REASONING_DEEPSEEK_MODELS,
    REASONING_GEMINI_MODELS,
    REASONING_AZURE_MODELS,
    REASONING_BEDROCK_MODELS,
    THINKING_OFF_BY_DEFAULT_CLAUDE_MODELS,
    ALWAYS_THINKING_CLAUDE_MODELS,
    BETWEEN_TOOLS_CLAUDE_MODELS,
    THINKING_OFF_UP_TO_HIGH_EFFORT_CLAUDE_MODELS,
    NO_REASONING_OAI_MODELS,
    THINKING_OPTIONAL_GEMINI_MODELS,
    THINKING_OFF_BY_DEFAULT_GEMINI_MODELS,
    GEMINI_THINKING_LEVELS,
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
# Gemini models that think with a `thinking_budget` (the others take a
# `thinking_level`, see GEMINI_THINKING_LEVELS).
BUDGET_GEMINI_MODELS = set(REASONING_GEMINI_MODELS) - set(GEMINI_THINKING_LEVELS)
# Models whose reasoning effort is turned into a THINKING_TOKENS budget.
THINKING_BUDGET_MODELS = BUDGET_GEMINI_MODELS | (
    set(REASONING_CLAUDE_MODELS + REASONING_BEDROCK_MODELS)
    - set(ADAPTIVE_THINKING_CLAUDE_MODELS)
)
# Models that use the reasoning effort at all.
REASONING_EFFORT_MODELS = (
    set(
        REASONING_OAI_MODELS
        + REASONING_AZURE_MODELS
        + ADAPTIVE_THINKING_CLAUDE_MODELS
        + REASONING_DEEPSEEK_MODELS
    )
    | set(GEMINI_THINKING_LEVELS)
    | THINKING_BUDGET_MODELS
)

# Keys of a model's entry in `model_kwargs`: the sampling parameters, and
# `thinking`, which turns the model's thinking on or off.
MODEL_KWARGS_KEYS = SAMPLING_PARAMS + ("thinking",)

OAI_REASONING_MODELS = set(REASONING_OAI_MODELS + REASONING_AZURE_MODELS)
# Claude models that think with a `budget_tokens` budget.
BUDGET_CLAUDE_MODELS = set(REASONING_CLAUDE_MODELS + REASONING_BEDROCK_MODELS) - set(
    ADAPTIVE_THINKING_CLAUDE_MODELS
)
# Reasoning models that take a sampled temperature when thinking is off.
TEMPERATURE_WHEN_OFF_MODELS = (
    BUDGET_CLAUDE_MODELS
    | set(THINKING_OPTIONAL_GEMINI_MODELS)
    | set(REASONING_DEEPSEEK_MODELS)
)


def _kind(name: str) -> str:
    """The name `name` is classified by: an Azure deployment of a model in
    the OpenAI catalog (`azure-<name>`) follows the rules of that model."""
    if name.startswith("azure-") and name.removeprefix("azure-") in OPENAI_MODELS:
        return name.removeprefix("azure-")
    return name


def _is_known_non_thinking(name: str) -> bool:
    """Whether `name` is a catalogued Claude, OpenAI or Gemini model that
    doesn't think."""
    kind = _kind(name)
    if kind in TEMPERATURE_ONE_MODELS or kind in ADAPTIVE_THINKING_CLAUDE_MODELS:
        return False
    return (
        kind in CLAUDE_MODELS
        or kind in OPENAI_MODELS
        or kind in GEMINI_MODELS
        or kind in BEDROCK_MODELS
        or kind in AZURE_MODELS
    )


def gemini_thinking_level(name: str, r_effort: str) -> Optional[str]:
    """The `thinking_level` of Gemini model `name` for reasoning effort
    `r_effort`: None for "auto" (the model's default level), the highest
    level for "max", else the effort itself, which must be one of the model's
    levels."""
    levels = GEMINI_THINKING_LEVELS[name]
    if r_effort == "auto":
        return None
    if r_effort == "max":
        return levels[-1]
    if r_effort not in levels:
        raise ValueError(
            f"{name} takes reasoning efforts {['auto', 'max'] + levels}, "
            f"not {r_effort!r}"
        )
    return r_effort


def as_thinking(value: Any) -> Optional[str]:
    """Return the `thinking` setting of a model as "on", "off", or None for
    the model's default.

    Accepts True and False (YAML reads unquoted on and off as booleans),
    "on", "off", and "default" or None.
    """
    if value is None or value == "default":
        return None
    if value is True or value == "on":
        return "on"
    if value is False or value == "off":
        return "off"
    raise ValueError(
        f"thinking must be true, false, 'on', 'off' or 'default'; got {value!r}"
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


def _gemini_thinking(thinking_config: Dict[str, Any]) -> Dict[str, Any]:
    """The `extra_body` that sends `thinking_config` to Gemini."""
    return {"extra_body": {"google": {"thinking_config": thinking_config}}}


def validate_model_kwargs(
    model_names: Union[List[str], str],
    model_kwargs: Optional[Mapping[str, Mapping[str, Any]]],
    max_tokens: Union[List[int], int] = 4096,
    reasoning_efforts: Union[List[str], str] = "auto",
) -> Dict[str, Dict[str, Any]]:
    """Check per-model sampling overrides and return them as plain lists.

    `model_kwargs` maps a model name to any of `temperatures`, `max_tokens`
    and `reasoning_efforts`, each a value or a list of values to sample from.
    A parameter a model does not override falls back to the global one. It
    may also set `thinking` to turn the model's thinking on or off (see
    `as_thinking`); left out, the model thinks as it does by default.

    Raises ValueError for a model not in `model_names`, for an unknown
    parameter, for a reasoning effort with no thinking budget on a model
    that needs one, or for a `thinking` setting the model can't follow.
    Logs a warning for each override a model-specific rule will change or
    ignore.
    """
    if isinstance(model_names, str):
        model_names = [model_names]
    model_kwargs = model_kwargs or {}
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
        bad = [k for k in overrides if k not in MODEL_KWARGS_KEYS]
        if bad:
            raise ValueError(
                f"model_kwargs[{name!r}] has unknown parameters {bad}; "
                f"allowed: {list(MODEL_KWARGS_KEYS)}"
            )
        params: Dict[str, Any] = {
            k: as_param_list(v, k) for k, v in overrides.items() if k != "thinking"
        }
        thinking = as_thinking(overrides.get("thinking"))
        if thinking is not None:
            _check_thinking(name, thinking, params, reasoning_efforts)
            params["thinking"] = thinking
        _warn_about_overrides(name, params, max_tokens, reasoning_efforts)
        resolved[name] = params

    # Models that turn the effort into a thinking level or budget reject other
    # efforts: check the efforts of each, its own or the global ones, so that
    # a bad one fails here rather than at its first query.
    for name in model_names:
        own = resolved.get(name, {})
        efforts = own.get("reasoning_efforts") or as_param_list(
            reasoning_efforts, "reasoning_efforts"
        )
        if name in GEMINI_THINKING_LEVELS:
            for r_effort in efforts:
                gemini_thinking_level(name, r_effort)
        elif name in THINKING_BUDGET_MODELS and own.get("thinking") != "off":
            unknown = [e for e in efforts if e not in THINKING_TOKENS]
            if unknown:
                raise ValueError(
                    f"reasoning_efforts {unknown} of {name} have no thinking "
                    f"budget; it accepts {list(THINKING_TOKENS)}"
                )
    return resolved


def _check_thinking(
    name: str,
    thinking: str,
    params: Dict[str, list],
    reasoning_efforts: Union[List[str], str],
) -> None:
    """Raise ValueError if `name` can't turn its thinking `thinking`."""
    kind = _kind(name)
    efforts = params.get("reasoning_efforts") or as_param_list(
        reasoning_efforts, "reasoning_efforts"
    )

    def fail(reason: str):
        raise ValueError(
            f"model_kwargs[{name!r}]: can't turn thinking {thinking}: {reason}"
        )

    if kind in ADAPTIVE_THINKING_CLAUDE_MODELS:
        if thinking == "off" and kind in ALWAYS_THINKING_CLAUDE_MODELS:
            fail(f"{name} always thinks; lower its reasoning_efforts instead")
        if thinking == "off" and kind in THINKING_OFF_UP_TO_HIGH_EFFORT_CLAUDE_MODELS:
            too_high = [e for e in efforts if e in ("xhigh", "max")]
            if too_high:
                fail(
                    f"{name} turns thinking off only at effort 'high' or lower, "
                    f"and its reasoning_efforts include {too_high}"
                )
    elif kind in BUDGET_CLAUDE_MODELS:
        if thinking == "on" and "auto" in efforts:
            fail(
                f"{name} needs a thinking budget, and its reasoning_efforts "
                "include 'auto', which has none; give it efforts from "
                f"{[e for e in THINKING_TOKENS if e != 'auto']}"
            )
    elif kind in OAI_REASONING_MODELS:
        if thinking == "off" and kind not in NO_REASONING_OAI_MODELS:
            fail(
                f"{name} isn't known to accept reasoning effort 'none' "
                "(see NO_REASONING_OAI_MODELS in shinka/llm/models/pricing.py); "
                "a low reasoning_efforts is the closest"
            )
        if thinking == "on" and "none" in efforts:
            fail("its reasoning_efforts include 'none'")
        if thinking == "on" and kind in NO_REASONING_OAI_MODELS and "auto" in efforts:
            fail(
                f"{name} may not reason by default, and its reasoning_efforts "
                "include 'auto'; give it explicit efforts such as 'low' or 'high'"
            )
    elif kind in REASONING_GEMINI_MODELS:
        if thinking == "off" and kind not in THINKING_OPTIONAL_GEMINI_MODELS:
            fail(f"{name} always thinks; lower its reasoning_efforts instead")
    elif kind in REASONING_DEEPSEEK_MODELS:
        pass  # DeepSeek turns thinking on and off per request
    elif _is_known_non_thinking(name):
        if thinking == "on":
            fail(f"{name} doesn't think")
    else:
        fail(
            f"no thinking setting is sent to {name}. For a model of the local "
            "vLLM server, set it on the server instead "
            "(default-chat-template-kwargs: {enable_thinking: false}; see "
            "docs/tuna-evolve/configuration/inference/vllm-config.md)"
        )


def _warn_about_overrides(
    name: str,
    params: Dict[str, Any],
    max_tokens: Union[List[int], int],
    reasoning_efforts: Union[List[str], str],
) -> None:
    """Log a warning for each override of `name` a model rule changes."""
    kind = _kind(name)
    prefix = f"model_kwargs[{name!r}]"
    thinking_off = params.get("thinking") == "off"
    temps = params.get("temperatures")
    if thinking_off and kind in TEMPERATURE_WHEN_OFF_MODELS:
        pass  # the temperatures are used
    elif temps is not None:
        if kind in ADAPTIVE_THINKING_CLAUDE_MODELS:
            logger.warning(
                f"{prefix}: temperatures {temps} are ignored, {name} rejects "
                "sampling parameters so no temperature is sent"
            )
        elif kind in TEMPERATURE_ONE_MODELS and any(t != 1.0 for t in temps):
            logger.warning(
                f"{prefix}: temperatures {temps} are ignored, {name} is a "
                "reasoning model and always uses temperature 1.0"
            )

    tokens = params.get("max_tokens")
    if tokens is not None and kind in CAPPED_CLAUDE_MODELS:
        too_big = [m for m in tokens if m > CLAUDE_THINKING_MAX_TOKENS]
        if too_big:
            logger.warning(
                f"{prefix}: max_tokens {too_big} are capped at "
                f"{CLAUDE_THINKING_MAX_TOKENS} for {name}"
            )

    efforts = params.get("reasoning_efforts")
    if efforts is not None and kind not in REASONING_EFFORT_MODELS:
        logger.warning(
            f"{prefix}: reasoning_efforts {efforts} are ignored, {name} "
            "takes no reasoning effort"
        )
    elif (
        efforts is not None
        and thinking_off
        and kind not in ADAPTIVE_THINKING_CLAUDE_MODELS
    ):
        logger.warning(
            f"{prefix}: reasoning_efforts {efforts} are ignored, thinking is "
            f"off for {name}"
        )

    if (
        kind in THINKING_BUDGET_MODELS
        and not thinking_off
        and (efforts is not None or tokens is not None)
    ):
        all_efforts = efforts or as_param_list(reasoning_efforts, "reasoning_efforts")
        all_tokens = tokens or as_param_list(max_tokens, "max_tokens")
        if kind in CAPPED_CLAUDE_MODELS:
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
    model_names: Union[List[str], str] = "gpt-6-luna",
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
    model_names: Union[List[str], str] = "gpt-6-luna",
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
    budgets). A model's `thinking` in `model_kwargs`, if set, turns its
    thinking on or off. Run `model_kwargs` through `validate_model_kwargs`
    first to check it and get warnings about overrides those rules change.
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
    thinking = as_thinking(overrides.get("thinking"))
    name = kwargs_dict["model_name"]
    kind = _kind(name)  # an Azure deployment follows its OpenAI model's rules

    # perform temperature sampling if list provided
    # set temperature to 1.0 for reasoning models
    # omit it for models that reject sampling parameters
    if kind in ADAPTIVE_THINKING_CLAUDE_MODELS:
        pass
    elif kind in TEMPERATURE_ONE_MODELS and not (
        thinking == "off" and kind in TEMPERATURE_WHEN_OFF_MODELS
    ):
        kwargs_dict["temperature"] = 1.0
    else:
        kwargs_dict["temperature"] = random.choice(temperatures)

    # perform reasoning effort sampling if list provided
    # set max_completion_tokens for OAI reasoning models
    if kind in OAI_REASONING_MODELS:
        kwargs_dict["max_output_tokens"] = random.choice(max_tokens)
        r_effort = random.choice(reasoning_efforts)
        if thinking == "off":
            kwargs_dict["reasoning"] = {"effort": "none"}
        elif r_effort != "auto":
            kwargs_dict["reasoning"] = {"effort": r_effort}

    if kind in (REASONING_GEMINI_MODELS):
        kwargs_dict["max_tokens"] = random.choice(max_tokens)
        r_effort = random.choice(reasoning_efforts)
        if kind in GEMINI_THINKING_LEVELS:
            level = gemini_thinking_level(name, r_effort)
            if level is not None:
                kwargs_dict["extra_body"] = _gemini_thinking(
                    {"thinking_level": level, "include_thoughts": True}
                )
        elif thinking == "off":
            kwargs_dict["extra_body"] = _gemini_thinking({"thinking_budget": 0})
        elif r_effort != "auto":
            thinking_tokens = _thinking_budget(r_effort, kwargs_dict["max_tokens"])
            kwargs_dict["extra_body"] = _gemini_thinking(
                {"thinking_budget": thinking_tokens, "include_thoughts": True}
            )
        elif thinking == "on" and kind in THINKING_OFF_BY_DEFAULT_GEMINI_MODELS:
            # -1: the model picks its own budget
            kwargs_dict["extra_body"] = _gemini_thinking(
                {"thinking_budget": -1, "include_thoughts": True}
            )

    elif kind in ADAPTIVE_THINKING_CLAUDE_MODELS:
        # Thinking is adaptive; effort controls its depth and "auto" keeps the
        # model's default effort. Most of these models think unless told not
        # to, but THINKING_OFF_BY_DEFAULT_CLAUDE_MODELS think only when sent
        # `thinking: {type: "adaptive"}`, which a non-auto effort implies.
        kwargs_dict["max_tokens"] = min(random.choice(max_tokens), CLAUDE_THINKING_MAX_TOKENS)
        r_effort = random.choice(reasoning_efforts)
        has_effort = bool(r_effort) and r_effort != "auto"
        # extra_body: the pinned anthropic SDK predates `output_config` and
        # adaptive thinking.
        extra_body = {}
        if thinking == "on" or (
            thinking is None
            and has_effort
            and kind in THINKING_OFF_BY_DEFAULT_CLAUDE_MODELS
        ):
            extra_body["thinking"] = {"type": "adaptive"}
        elif thinking == "off":
            off = "between_tools" if kind in BETWEEN_TOOLS_CLAUDE_MODELS else "disabled"
            extra_body["thinking"] = {"type": off}
        if has_effort:
            extra_body["output_config"] = {"effort": r_effort}
        if extra_body:
            kwargs_dict["extra_body"] = extra_body

    elif kind in (
        REASONING_CLAUDE_MODELS + REASONING_BEDROCK_MODELS
    ):
        kwargs_dict["max_tokens"] = min(random.choice(max_tokens), CLAUDE_THINKING_MAX_TOKENS)
        r_effort = random.choice(reasoning_efforts)
        if thinking == "on" and r_effort == "auto":
            raise ValueError(
                f"thinking on for {name} needs a reasoning effort other than 'auto'"
            )
        think_bool = r_effort != "auto" and thinking != "off"
        if think_bool:
            # a budget that does not fit in max_tokens falls back to 1024
            thinking_tokens = _thinking_budget(r_effort, kwargs_dict["max_tokens"])
            kwargs_dict["thinking"] = {
                "type": "enabled",
                "budget_tokens": thinking_tokens,
            }

    else:
        if (
            kind in CLAUDE_MODELS
            or kind in BEDROCK_MODELS
            or kind in REASONING_CLAUDE_MODELS
            or kind in REASONING_BEDROCK_MODELS
            or kind in DEEPSEEK_MODELS
            or kind in REASONING_DEEPSEEK_MODELS
        ):
            kwargs_dict["max_tokens"] = random.choice(max_tokens)
        else:
            kwargs_dict["max_output_tokens"] = random.choice(max_tokens)

    if kind in REASONING_DEEPSEEK_MODELS:
        r_effort = random.choice(reasoning_efforts)
        if thinking is not None:
            state = "enabled" if thinking == "on" else "disabled"
            kwargs_dict["extra_body"] = {"thinking": {"type": state}}
        if r_effort and r_effort != "auto" and thinking != "off":
            kwargs_dict["reasoning_effort"] = r_effort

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
    is_azure = model_name.startswith("azure-")
    client, model_name = get_client_llm(
        model_name, structured_output=output_model is not None
    )
    if model_name in CLAUDE_MODELS.keys() or "anthropic" in model_name:
        query_fn = query_anthropic
    elif model_name in OPENAI_MODELS.keys() or is_azure:
        query_fn = query_openai
        # priced from the Azure table if the deployment is listed there
        kwargs["azure"] = is_azure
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
    is_azure = model_name.startswith("azure-")
    client, model_name = get_client_llm(
        model_name, structured_output=output_model is not None, async_client=True
    )
    if model_name in CLAUDE_MODELS.keys() or "anthropic" in model_name:
        query_fn = query_anthropic_async
    elif model_name in OPENAI_MODELS.keys() or is_azure:
        query_fn = query_openai_async
        # priced from the Azure table if the deployment is listed there
        kwargs["azure"] = is_azure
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