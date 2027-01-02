import backoff
import aiolimiter
import openai
from .pricing import openai_prices
from .result import QueryResult
import logging
from typing import Optional, Tuple
from .rate_limiting import rate_limited

logger = logging.getLogger(__name__)


def should_give_up(exc: Exception) -> bool:
    """Do not retry client errors (e.g. 400 Bad Request) that will fail again,
    except for timeouts, conflicts and rate limits."""
    return (
        isinstance(exc, openai.APIStatusError)
        and 400 <= exc.status_code < 500
        and exc.status_code not in (408, 409, 429)
    )


def parse_response(response, model: str, kwargs: dict) -> Tuple[str, Optional[str]]:
    """Returns the text content of a response and, if the response is
    incomplete, the reason why (e.g. "max_output_tokens").

    Reasoning tokens count towards `max_output_tokens`, so a response can be
    cut off while reasoning (empty content) or while answering (partial content).
    """
    if response.status in ("failed", "cancelled"):
        raise RuntimeError(f"OpenAI - response {response.status}: {response.error}")

    incomplete_reason = None
    if response.status == "incomplete":
        details = response.incomplete_details
        incomplete_reason = (details.reason if details is not None else None) or "unknown"
        usage_details = getattr(response.usage, "output_tokens_details", None)
        reasoning_tokens = getattr(usage_details, "reasoning_tokens", None)
        logger.warning(
            f"OpenAI - incomplete response from {model} (reason: {incomplete_reason}) after "
            f"{response.usage.output_tokens} output tokens ({reasoning_tokens} reasoning tokens), "
            f"max_output_tokens={kwargs.get('max_output_tokens')}"
        )

    # aggregates the text of all output messages, skipping reasoning items
    return response.output_text, incomplete_reason


def backoff_handler(details):
    exc = details.get("exception")
    if exc:
        logger.warning(
            f"OpenAI - Retry {details['tries']} due to error: {exc}. Waiting {details['wait']:0.1f}s..."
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
def query_openai(
    client,
    model,
    msg,
    system_msg,
    msg_history,
    output_model,
    model_posteriors=None,
    azure: bool = False,
    **kwargs,
) -> QueryResult:
    """Query OpenAI model."""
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
        content, incomplete_reason = parse_response(response, model, kwargs)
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

    input_cost = openai_prices(model, azure)["input_price"] * response.usage.input_tokens
    output_cost = openai_prices(model, azure)["output_price"] * response.usage.output_tokens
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
async def query_openai_async(
    client,
    model,
    msg,
    system_msg,
    msg_history,
    output_model,
    model_posteriors=None,
    rate_limiter: Optional[aiolimiter.AsyncLimiter] = None,
    azure: bool = False,
    **kwargs,
) -> QueryResult:
    """Query OpenAI model."""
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
        content, incomplete_reason = parse_response(response, model, kwargs)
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

    input_cost = openai_prices(model, azure)["input_price"] * response.usage.input_tokens
    output_cost = openai_prices(model, azure)["output_price"] * response.usage.output_tokens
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

