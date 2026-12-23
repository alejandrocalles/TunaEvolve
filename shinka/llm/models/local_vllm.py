import backoff
import aiolimiter
import openai
from .result import QueryResult
import logging
from typing import Optional, Tuple
from .rate_limiting import rate_limited
from .openai import parse_response, should_give_up

logger = logging.getLogger(__name__)


def parse_vllm_response(response, model: str, kwargs: dict) -> Tuple[str, Optional[str]]:
    """Returns the text content of a vLLM response and, if vLLM reports the
    response as incomplete, the reason why (see `parse_response`).

    vLLM reports `status="incomplete"` (reason "max_output_tokens") when the
    generation stops at the output token limit; it says that a status other
    than "completed" is accurate, but "completed" is a catch-all. So a
    "completed" response that reaches the `max_output_tokens` limit is also
    logged as a warning, since the output may have been cut off.
    """
    content, incomplete_reason = parse_response(response, model, kwargs)
    max_output_tokens = kwargs.get("max_output_tokens")
    if (
        incomplete_reason is None
        and max_output_tokens is not None
        and response.usage.output_tokens >= max_output_tokens
    ):
        logger.warning(
            f"vLLM - response from {model} reached the output token limit "
            f"({response.usage.output_tokens}/{max_output_tokens} tokens)"
        )
    return content, incomplete_reason


def backoff_handler(details):
    exc = details.get("exception")
    if exc:
        logger.warning(
            f"vLLM OpenAI API - Retry {details['tries']} due to error: {exc}. Waiting {details['wait']:0.1f}s..."
        )


@backoff.on_exception(
    backoff.expo,
    (
        openai.APIConnectionError,
        openai.APIStatusError,
        openai.RateLimitError,
        openai.APITimeoutError,
    ),
    max_tries=20,
    max_value=20,
    giveup=should_give_up,
    on_backoff=backoff_handler,
)
def query_local_vllm(
    client,
    model,
    msg,
    system_msg,
    msg_history,
    output_model,
    model_posteriors=None,
    **kwargs,
) -> QueryResult:
    """
    Query a model hosted in a local vLLM server.

    :param model: Should match the `--served-model-name` argument used when launching the vLLM server.
    :type model: str
    """
    new_msg_history = msg_history + [{"role": "user", "content": msg}]
    if output_model is None:
        response = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": system_msg},
                *new_msg_history,
            ],
            **kwargs,
        )
        content, incomplete_reason = parse_vllm_response(response, model, kwargs)
        new_msg_history.append({"role": "assistant", "content": content})
    else:
        response = client.responses.parse(
            model=model,
            input=[
                {"role": "system", "content": system_msg},
                *new_msg_history,
            ],
            text_format=output_model,
            **kwargs,
        )
        incomplete_reason = None
        content = response.output_parsed
        new_content = ""
        for i in content:
            new_content += i[0] + ":" + i[1] + "\n"
        new_msg_history.append({"role": "assistant", "content": new_content})

    input_cost = 0.0 * response.usage.input_tokens
    output_cost = 0.0 * response.usage.output_tokens
    result = QueryResult(
        content=content,
        msg=msg,
        system_msg=system_msg,
        new_msg_history=new_msg_history,
        model_name=model,
        kwargs=kwargs,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        cost=input_cost + output_cost,
        input_cost=input_cost,
        output_cost=output_cost,
        thought="",
        model_posteriors=model_posteriors,
        incomplete_reason=incomplete_reason,
    )
    return result


@backoff.on_exception(
    backoff.expo,
    (
        openai.APIConnectionError,
        openai.APIStatusError,
        openai.RateLimitError,
        openai.APITimeoutError,
    ),
    max_tries=20,
    max_value=20,
    giveup=should_give_up,
    on_backoff=backoff_handler,
)
@rate_limited
async def query_local_vllm_async(
    client,
    model,
    msg,
    system_msg,
    msg_history,
    output_model,
    model_posteriors=None,
    rate_limiter: Optional[aiolimiter.AsyncLimiter] = None,
    **kwargs,
) -> QueryResult:
    """
    Query a model hosted in a local vLLM server.

    :param model: Should match the `--served-model-name` argument used when launching the vLLM server.
    :type model: str
    """
    new_msg_history = msg_history + [{"role": "user", "content": msg}]
    if output_model is None:
        response = await client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": system_msg},
                *new_msg_history,
            ],
            **kwargs,
        )
        content, incomplete_reason = parse_vllm_response(response, model, kwargs)
        new_msg_history.append({"role": "assistant", "content": content})
    else:
        response = await client.responses.parse(
            model=model,
            input=[
                {"role": "system", "content": system_msg},
                *new_msg_history,
            ],
            text_format=output_model,
            **kwargs,
        )
        incomplete_reason = None
        content = response.output_parsed
        new_content = ""
        for i in content:
            new_content += i[0] + ":" + i[1] + "\n"
        new_msg_history.append({"role": "assistant", "content": new_content})

    input_cost = 0.0 * response.usage.input_tokens
    output_cost = 0.0 * response.usage.output_tokens
    result = QueryResult(
        content=content,
        msg=msg,
        system_msg=system_msg,
        new_msg_history=new_msg_history,
        model_name=model,
        kwargs=kwargs,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        cost=input_cost + output_cost,
        input_cost=input_cost,
        output_cost=output_cost,
        thought="",
        model_posteriors=model_posteriors,
        incomplete_reason=incomplete_reason,
    )
    return result
