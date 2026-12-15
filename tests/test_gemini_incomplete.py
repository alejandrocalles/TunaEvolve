"""Incomplete Gemini responses are reported in `QueryResult.incomplete_reason`.

The fake responses mimic what the OpenAI-compatible endpoint returned for
gemini-3.5-flash-lite in a probe: `finish_reason="stop"` for complete
replies, "length" for replies cut off by `max_tokens`, while answering or
while thinking.
"""
import asyncio
from types import SimpleNamespace

import pytest

from shinka.llm.models.gemini import query_gemini, query_gemini_async

MODEL = "gemini-3.5-flash-lite"


def fake_response(content, finish_reason):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=10, total_tokens=50),
    )


def fake_clients(response):
    async def create_async(**kwargs):
        return response

    completions = SimpleNamespace(create=lambda **kwargs: response)
    async_completions = SimpleNamespace(create=create_async)
    return (
        SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        SimpleNamespace(chat=SimpleNamespace(completions=async_completions)),
    )


def query_both(response, **kwargs):
    client, async_client = fake_clients(response)
    args = dict(model=MODEL, msg="msg", system_msg="system", msg_history=[], output_model=None)
    return [
        query_gemini(client, **args, **kwargs),
        asyncio.run(query_gemini_async(async_client, **args, **kwargs)),
    ]


@pytest.mark.parametrize(
    "content, finish_reason, expected",
    [
        ("Hi", "stop", None),
        ("<thought>**Greeting**\n\nHi\n\n</thought>Hi", "stop", None),
        ("Before the printing press, the reproduction of texts was a painstaking", "length", "length"),
        ("<thought>To find the integer solutions to", "length", "length"),
        ("", "content_filter", "content_filter"),
        ("Hi", None, None),
    ],
)
def test_incomplete_reason(content, finish_reason, expected):
    for result in query_both(fake_response(content, finish_reason), max_tokens=40):
        assert result.incomplete_reason == expected


def test_thoughts_are_still_separated():
    for result in query_both(fake_response("<thought>think</thought>Hi", "stop")):
        assert result.content == "Hi"
        assert result.thought == "think"
        assert result.incomplete_reason is None
