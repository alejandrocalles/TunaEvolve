"""Unit tests of per-model sampling parameters (`model_kwargs`)."""
import logging
import random

import pytest
from omegaconf import OmegaConf

from shinka.llm.llm import LLMClient
from shinka.llm.llm_async import AsyncClientConfig, AsyncLLMClient
from shinka.llm.query import sample_model_kwargs, validate_model_kwargs

CHAT = "gpt-4.1-mini"  # not a reasoning model: takes temperature as given
OTHER_CHAT = "gpt-4.1-nano"
REASONING = "o4-mini"  # OpenAI reasoning model: temperature forced to 1.0
ADAPTIVE_CLAUDE = "claude-opus-4-6"  # no temperature, max_tokens capped
GEMINI = "gemini-2.5-flash"  # thinking budget from the reasoning effort


@pytest.fixture(autouse=True)
def seed():
    random.seed(1234)


def async_config(n_models):
    return AsyncClientConfig(
        max_parallel_queries=[1] * n_models,
        min_seconds_between_api_requests=[1.0] * n_models,
    )


def draw(client, n=200):
    return [client.get_kwargs() for _ in range(n)]


def test_override_is_applied():
    client = LLMClient(
        model_names=[CHAT, OTHER_CHAT],
        temperatures=[0.0, 0.5],
        max_tokens=4096,
        model_kwargs={CHAT: {"temperatures": [0.9, 1.1], "max_tokens": 1000}},
        verbose=False,
    )
    samples = [k for k in draw(client) if k["model_name"] == CHAT]
    assert samples
    assert {k["temperature"] for k in samples} == {0.9, 1.1}
    assert {k["max_output_tokens"] for k in samples} == {1000}


def test_other_models_fall_back_to_global_values():
    client = LLMClient(
        model_names=[CHAT, OTHER_CHAT],
        temperatures=[0.0, 0.5],
        max_tokens=4096,
        model_kwargs={CHAT: {"temperatures": 0.9}},
        verbose=False,
    )
    samples = draw(client)
    other = [k for k in samples if k["model_name"] == OTHER_CHAT]
    overridden = [k for k in samples if k["model_name"] == CHAT]
    assert other and overridden
    assert {k["temperature"] for k in other} == {0.0, 0.5}
    assert {k["max_output_tokens"] for k in other} == {4096}
    # A parameter the override leaves out falls back too.
    assert {k["max_output_tokens"] for k in overridden} == {4096}


def test_async_client_applies_overrides():
    client = AsyncLLMClient(
        config=async_config(2),
        model_names=[CHAT, OTHER_CHAT],
        temperatures=0.0,
        model_kwargs={OTHER_CHAT: {"temperatures": 0.7}},
        verbose=False,
    )
    samples = draw(client)
    by_model = {
        name: {k["temperature"] for k in samples if k["model_name"] == name}
        for name in (CHAT, OTHER_CHAT)
    }
    assert by_model == {CHAT: {0.0}, OTHER_CHAT: {0.7}}


def test_sampling_is_reproducible_with_a_seed():
    kwargs = dict(
        model_names=[CHAT, OTHER_CHAT],
        temperatures=[0.0, 0.5, 1.0],
        model_kwargs={CHAT: {"temperatures": [0.1, 0.2, 0.3]}},
    )
    random.seed(7)
    first = [sample_model_kwargs(**kwargs) for _ in range(20)]
    random.seed(7)
    second = [sample_model_kwargs(**kwargs) for _ in range(20)]
    assert first == second


def test_unknown_model_key_is_rejected():
    with pytest.raises(ValueError, match="not in model_names"):
        LLMClient(
            model_names=[CHAT],
            model_kwargs={"gpt-typo": {"temperatures": 0.5}},
            verbose=False,
        )
    with pytest.raises(ValueError, match="not in model_names"):
        AsyncLLMClient(
            config=async_config(1),
            model_names=[CHAT],
            model_kwargs={"gpt-typo": {"temperatures": 0.5}},
            verbose=False,
        )


def test_unknown_parameter_is_rejected():
    with pytest.raises(ValueError, match="unknown parameters"):
        validate_model_kwargs([CHAT], {CHAT: {"temperature": 0.5}})


@pytest.mark.parametrize("temperatures", [1, [0, 1], [0, 0.5]])
def test_int_temperatures_are_accepted(temperatures):
    client = LLMClient(
        model_names=[CHAT],
        temperatures=temperatures,
        model_kwargs={CHAT: {"max_tokens": 100}},
        verbose=False,
    )
    expected = {float(t) for t in ([temperatures] if isinstance(temperatures, int) else temperatures)}
    temps = {k["temperature"] for k in draw(client, 50)}
    assert temps == expected
    assert all(isinstance(t, float) for t in temps)
    # Also in an override, and with no client at all.
    assert sample_model_kwargs(CHAT, model_kwargs={CHAT: {"temperatures": 1}})["temperature"] == 1.0
    assert sample_model_kwargs(CHAT, temperatures=1)["temperature"] == 1.0


@pytest.mark.parametrize("temperatures", ["hot", True, [0.5, None], []])
def test_bad_temperatures_are_rejected(temperatures):
    with pytest.raises((TypeError, ValueError)):
        LLMClient(model_names=[CHAT], temperatures=temperatures, verbose=False)


def test_reasoning_model_temperature_rule_still_applies(caplog):
    with caplog.at_level(logging.WARNING, logger="shinka.llm.query"):
        client = LLMClient(
            model_names=[REASONING, CHAT],
            temperatures=0.3,
            model_kwargs={REASONING: {"temperatures": [0.0, 0.2]}},
            verbose=False,
        )
    assert any(
        REASONING in r.getMessage() and "temperature 1.0" in r.getMessage()
        for r in caplog.records
    )
    samples = draw(client)
    assert {k["temperature"] for k in samples if k["model_name"] == REASONING} == {1.0}
    assert {k["temperature"] for k in samples if k["model_name"] == CHAT} == {0.3}


def test_reasoning_model_override_of_one_does_not_warn(caplog):
    with caplog.at_level(logging.WARNING, logger="shinka.llm.query"):
        validate_model_kwargs([REASONING], {REASONING: {"temperatures": 1}})
    assert not caplog.records


def test_claude_rules_warn_and_still_apply(caplog):
    with caplog.at_level(logging.WARNING, logger="shinka.llm.query"):
        client = LLMClient(
            model_names=[ADAPTIVE_CLAUDE],
            model_kwargs={
                ADAPTIVE_CLAUDE: {"temperatures": 0.2, "max_tokens": [8192, 32000]}
            },
            verbose=False,
        )
    messages = [r.getMessage() for r in caplog.records]
    assert any("no temperature is sent" in m for m in messages)
    assert any("capped at 16384" in m for m in messages)
    samples = draw(client, 50)
    assert all("temperature" not in k for k in samples)
    assert {k["max_tokens"] for k in samples} == {8192, 16384}


def test_gemini_thinking_budget_warns_and_still_applies(caplog):
    with caplog.at_level(logging.WARNING, logger="shinka.llm.query"):
        client = LLMClient(
            model_names=[GEMINI],
            max_tokens=4096,
            model_kwargs={GEMINI: {"reasoning_efforts": "high"}},
            verbose=False,
        )
    assert any("1024 tokens" in r.getMessage() for r in caplog.records)
    kwargs = client.get_kwargs()
    budget = kwargs["extra_body"]["extra_body"]["google"]["thinking_config"]
    assert budget["thinking_budget"] == 1024


def test_unknown_thinking_effort_is_rejected():
    with pytest.raises(ValueError, match="no thinking budget"):
        validate_model_kwargs([GEMINI], {GEMINI: {"reasoning_efforts": "extreme"}})


def test_reasoning_effort_on_chat_model_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="shinka.llm.query"):
        validate_model_kwargs([CHAT], {CHAT: {"reasoning_efforts": "high"}})
    assert any("takes no reasoning effort" in r.getMessage() for r in caplog.records)


def test_hydra_yaml_config():
    cfg = OmegaConf.create(
        f"""
        llm_kwargs:
          temperatures: [0, 0.5]
          max_tokens: 4096
          model_kwargs:
            {CHAT}:
              temperatures: [0.9, 1]
            "bedrock/us.anthropic.claude-sonnet-4-20250514-v1:0":
              max_tokens: 8192
        """
    )
    client = LLMClient(
        model_names=[CHAT, "bedrock/us.anthropic.claude-sonnet-4-20250514-v1:0"],
        **cfg.llm_kwargs,
        verbose=False,
    )
    assert client.temperatures == [0.0, 0.5]
    assert client.model_kwargs == {
        CHAT: {"temperatures": [0.9, 1.0]},
        "bedrock/us.anthropic.claude-sonnet-4-20250514-v1:0": {"max_tokens": [8192]},
    }
    assert type(client.model_kwargs[CHAT]["temperatures"]) is list
