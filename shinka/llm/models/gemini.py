import backoff
import aiolimiter
import openai
import re
from .pricing import GEMINI_MODELS
from .result import QueryResult
import logging
from typing import Optional
from .rate_limiting import rate_limited

logger = logging.getLogger(__name__)


def incomplete_reason(response, model: str, kwargs: dict) -> Optional[str]:
    """The reason why a response is incomplete, or None if it is complete.

    The OpenAI-compatible endpoint reports `finish_reason="stop"` for complete
    responses and "length" for responses cut off by `max_tokens`, whether they
    are cut off while thinking or while answering (thinking tokens count
    towards `max_tokens`). Other reasons (e.g. "content_filter") also mean
    that the content can't be used as a complete reply.
    """
    finish_reason = response.choices[0].finish_reason
    if finish_reason in (None, "stop"):
        return None
    output_tokens = response.usage.total_tokens - response.usage.prompt_tokens
    logger.warning(
        f"Gemini - incomplete response from {model} (finish_reason: {finish_reason}) after "
        f"{output_tokens} output tokens, max_tokens={kwargs.get('max_tokens')}"
    )
    return finish_reason


def backoff_handler(details):
    exc = details.get("exception")
    if exc:
        logger.info(
            f"Gemini - Retry {details['tries']} due to error: {exc}. Waiting {details['wait']:0.1f}s..."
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
    on_backoff=backoff_handler,
)
def query_gemini(
    client,
    model,
    msg,
    system_msg,
    msg_history,
    output_model,
    model_posteriors=None,
    **kwargs,
) -> QueryResult:
    """Query Gemini model."""
    new_msg_history = msg_history + [{"role": "user", "content": msg}]
    if output_model is None:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_msg},
                *new_msg_history,
            ],
            **kwargs,
        )
        try:
            text = response.choices[0].message.content
        except Exception:
            # Reasoning models - ResponseOutputMessage
            text = response.output[1].content[0].text
        new_msg_history.append({"role": "assistant", "content": text})
    else:
        raise ValueError("Gemini does not support structured output.")

    thought_match = re.search(
        r"<thought>(.*?)</thought>", response.choices[0].message.content, re.DOTALL
    )

    thought = thought_match.group(1) if thought_match else ""

    content_match = re.search(
        r"<thought>(.*?)</thought>", response.choices[0].message.content, re.DOTALL
    )
    if content_match:
        # Extract everything before and after the <thought> tag as content
        content = (
            response.choices[0].message.content[: content_match.start()]
            + response.choices[0].message.content[content_match.end() :]
        ).strip()
    else:
        content = response.choices[0].message.content

    input_cost = GEMINI_MODELS[model]["input_price"] * response.usage.prompt_tokens
    output_tokens = response.usage.total_tokens - response.usage.prompt_tokens
    output_cost = GEMINI_MODELS[model]["output_price"] * output_tokens
    result = QueryResult(
        content=content,
        msg=msg,
        system_msg=system_msg,
        new_msg_history=new_msg_history,
        model_name=model,
        kwargs=kwargs,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=output_tokens,
        cost=input_cost + output_cost,
        input_cost=input_cost,
        output_cost=output_cost,
        thought=thought,
        model_posteriors=model_posteriors,
        incomplete_reason=incomplete_reason(response, model, kwargs),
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
    on_backoff=backoff_handler,
)
@rate_limited
async def query_gemini_async(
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
    """Query Gemini model."""
    new_msg_history = msg_history + [{"role": "user", "content": msg}]
    if output_model is None:
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_msg},
                *new_msg_history,
            ],
            **kwargs,
        )
        try:
            text = response.choices[0].message.content
        except Exception:
            # Reasoning models - ResponseOutputMessage
            text = response.output[1].content[0].text
        new_msg_history.append({"role": "assistant", "content": text})
    else:
        raise ValueError("Gemini does not support structured output.")

    thought_match = re.search(
        r"<thought>(.*?)</thought>", response.choices[0].message.content, re.DOTALL
    )

    thought = thought_match.group(1) if thought_match else ""

    content_match = re.search(
        r"<thought>(.*?)</thought>", response.choices[0].message.content, re.DOTALL
    )
    if content_match:
        # Extract everything before and after the <thought> tag as content
        content = (
            response.choices[0].message.content[: content_match.start()]
            + response.choices[0].message.content[content_match.end() :]
        ).strip()
    else:
        content = response.choices[0].message.content

    input_cost = GEMINI_MODELS[model]["input_price"] * response.usage.prompt_tokens
    output_tokens = response.usage.total_tokens - response.usage.prompt_tokens
    output_cost = GEMINI_MODELS[model]["output_price"] * output_tokens
    result = QueryResult(
        content=content,
        msg=msg,
        system_msg=system_msg,
        new_msg_history=new_msg_history,
        model_name=model,
        kwargs=kwargs,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=output_tokens,
        cost=input_cost + output_cost,
        input_cost=input_cost,
        output_cost=output_cost,
        thought=thought,
        model_posteriors=model_posteriors,
        incomplete_reason=incomplete_reason(response, model, kwargs),
    )
    return result
