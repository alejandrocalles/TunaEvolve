"""Unit tests of per-model sampling parameters (`model_kwargs`)."""
import logging
import random

import pytest
from omegaconf import OmegaConf

from shinka.llm.llm import LLMClient
from shinka.llm.llm_async import AsyncClientConfig, AsyncLLMClient
from shinka.llm.query import sample_model_kwargs, validate_model_kwargs

CHAT = "azure-gpt-4.1-mini"  # not a reasoning model: takes temperature as given
OTHER_CHAT = "azure-gpt-4o-mini"
REASONING = "gpt-6.2-sol"  # OpenAI reasoning model: temperature forced to 1.0
ADAPTIVE_CLAUDE = "claude-opus-4-6"  # no temperature, max_tokens capped
GEMINI = "gemini-2.5-flash-lite"  # thinking budget from the reasoning effort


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
            "bedrock/us.anthropic.claude-sonnet-5-5":
              max_tokens: 8192
        """
    )
    client = LLMClient(
        model_names=[CHAT, "bedrock/us.anthropic.claude-sonnet-5-5"],
        **cfg.llm_kwargs,
        verbose=False,
    )
    assert client.temperatures == [0.0, 0.5]
    assert client.model_kwargs == {
        CHAT: {"temperatures": [0.9, 1.0]},
        "bedrock/us.anthropic.claude-sonnet-5-5": {"max_tokens": [8192]},
    }
    assert type(client.model_kwargs[CHAT]["temperatures"]) is list


# ---- thinking on and off ---------------------------------------------------

OFF_BY_DEFAULT_CLAUDE = "claude-opus-4-6"  # thinks only when asked
ON_BY_DEFAULT_CLAUDE = "claude-sonnet-5"  # thinks unless told not to
UP_TO_HIGH_CLAUDE = "claude-opus-5"  # thinking off only at effort <= high
BETWEEN_TOOLS_CLAUDE = "claude-sonnet-5-5"
ALWAYS_THINKING_CLAUDE = "claude-opus-5-5"
BUDGET_CLAUDE = "claude-haiku-4-5"
NO_REASONING_OAI = "gpt-5.1"
FLASH_LITE = "gemini-2.5-flash-lite"  # doesn't think by default
GEMINI_PRO = "gemini-3.1-pro-preview"  # always thinks


def one_model(name, n=20, **kwargs):
    client = LLMClient(model_names=[name], verbose=False, **kwargs)
    return draw(client, n)


def test_off_by_default_claude_thinks_when_given_an_effort():
    # The bug fix: an effort used to be sent without turning thinking on.
    (kwargs,) = one_model(OFF_BY_DEFAULT_CLAUDE, n=1, reasoning_efforts="high")
    assert kwargs["extra_body"] == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }
    (kwargs,) = one_model(OFF_BY_DEFAULT_CLAUDE, n=1, reasoning_efforts="auto")
    assert "extra_body" not in kwargs  # "auto": the model's default, no thinking


def test_on_by_default_claude_sends_no_thinking_by_default():
    (kwargs,) = one_model(ON_BY_DEFAULT_CLAUDE, n=1, reasoning_efforts="low")
    assert kwargs["extra_body"] == {"output_config": {"effort": "low"}}


@pytest.mark.parametrize(
    "name, thinking, expected",
    [
        (OFF_BY_DEFAULT_CLAUDE, True, {"type": "adaptive"}),
        (OFF_BY_DEFAULT_CLAUDE, False, {"type": "disabled"}),
        (ON_BY_DEFAULT_CLAUDE, "off", {"type": "disabled"}),
        (BETWEEN_TOOLS_CLAUDE, "off", {"type": "between_tools"}),
        (ALWAYS_THINKING_CLAUDE, "on", {"type": "adaptive"}),
    ],
)
def test_adaptive_claude_thinking(name, thinking, expected):
    samples = one_model(name, model_kwargs={name: {"thinking": thinking}})
    assert all(k["extra_body"]["thinking"] == expected for k in samples)
    assert all("temperature" not in k for k in samples)


def test_claude_that_always_thinks_rejects_thinking_off():
    with pytest.raises(ValueError, match="always thinks"):
        LLMClient(
            model_names=[ALWAYS_THINKING_CLAUDE],
            model_kwargs={ALWAYS_THINKING_CLAUDE: {"thinking": False}},
            verbose=False,
        )


@pytest.mark.parametrize("name", [UP_TO_HIGH_CLAUDE, BETWEEN_TOOLS_CLAUDE])
def test_thinking_off_rejects_high_efforts(name):
    with pytest.raises(ValueError, match="'high' or lower"):
        LLMClient(
            model_names=[name],
            reasoning_efforts=["high", "max"],
            model_kwargs={name: {"thinking": False}},
            verbose=False,
        )
    # Fine once the model's own efforts stay at "high" or lower.
    samples = one_model(
        name,
        reasoning_efforts=["high", "max"],
        model_kwargs={name: {"thinking": False, "reasoning_efforts": ["low", "high"]}},
    )
    assert {k["extra_body"]["output_config"]["effort"] for k in samples} <= {"low", "high"}


def test_budget_claude_thinking_off_uses_the_temperature(caplog):
    with caplog.at_level(logging.WARNING, logger="shinka.llm.query"):
        samples = one_model(
            BUDGET_CLAUDE,
            temperatures=0.3,
            reasoning_efforts="high",
            model_kwargs={BUDGET_CLAUDE: {"thinking": False, "temperatures": [0.2]}},
        )
    assert all("thinking" not in k for k in samples)
    assert {k["temperature"] for k in samples} == {0.2}
    assert not caplog.records  # the temperatures are used, not overridden


def test_budget_claude_thinking_on():
    samples = one_model(
        BUDGET_CLAUDE,
        max_tokens=16384,
        model_kwargs={BUDGET_CLAUDE: {"thinking": True, "reasoning_efforts": "medium"}},
    )
    assert all(k["thinking"] == {"type": "enabled", "budget_tokens": 4096} for k in samples)
    assert {k["temperature"] for k in samples} == {1.0}
    with pytest.raises(ValueError, match="needs a thinking budget"):
        LLMClient(
            model_names=[BUDGET_CLAUDE],
            model_kwargs={BUDGET_CLAUDE: {"thinking": True}},  # effort "auto"
            verbose=False,
        )


def test_openai_thinking():
    (kwargs,) = one_model(
        NO_REASONING_OAI, n=1, model_kwargs={NO_REASONING_OAI: {"thinking": "off"}}
    )
    assert kwargs["reasoning"] == {"effort": "none"}
    with pytest.raises(ValueError, match="'none'"):
        LLMClient(
            model_names=[REASONING],
            model_kwargs={REASONING: {"thinking": "off"}},
            verbose=False,
        )
    with pytest.raises(ValueError, match="may not reason by default"):
        LLMClient(
            model_names=[NO_REASONING_OAI],
            model_kwargs={NO_REASONING_OAI: {"thinking": "on"}},  # effort "auto"
            verbose=False,
        )


def test_gemini_thinking():
    (kwargs,) = one_model(GEMINI, n=1, model_kwargs={GEMINI: {"thinking": False}})
    config = kwargs["extra_body"]["extra_body"]["google"]["thinking_config"]
    assert config == {"thinking_budget": 0}
    (kwargs,) = one_model(FLASH_LITE, n=1, model_kwargs={FLASH_LITE: {"thinking": True}})
    config = kwargs["extra_body"]["extra_body"]["google"]["thinking_config"]
    assert config["thinking_budget"] == -1
    with pytest.raises(ValueError, match="always thinks"):
        LLMClient(
            model_names=[GEMINI_PRO],
            model_kwargs={GEMINI_PRO: {"thinking": False}},
            verbose=False,
        )


def test_thinking_on_models_without_thinking():
    # Off is already the case for a model that doesn't think...
    (kwargs,) = one_model(CHAT, n=1, model_kwargs={CHAT: {"thinking": False}})
    assert "reasoning" not in kwargs
    # ...but on can't be honoured, and local models get no setting at all.
    with pytest.raises(ValueError, match="doesn't think"):
        validate_model_kwargs([CHAT], {CHAT: {"thinking": True}})
    with pytest.raises(ValueError, match="local vLLM server"):
        validate_model_kwargs(["local-qwen"], {"local-qwen": {"thinking": False}})


@pytest.mark.parametrize("value", ["yes", 1, ["on"]])
def test_bad_thinking_values_are_rejected(value):
    with pytest.raises(ValueError, match="thinking must be"):
        validate_model_kwargs([GEMINI], {GEMINI: {"thinking": value}})


def test_thinking_in_hydra_yaml():
    # Unquoted on/off are YAML booleans; both spellings work.
    cfg = OmegaConf.create(
        f"""
        model_kwargs:
          {GEMINI}: {{thinking: off}}
          {NO_REASONING_OAI}: {{thinking: "off"}}
          {OFF_BY_DEFAULT_CLAUDE}: {{thinking: default}}
        """
    )
    resolved = validate_model_kwargs(
        [GEMINI, NO_REASONING_OAI, OFF_BY_DEFAULT_CLAUDE], cfg.model_kwargs
    )
    assert resolved == {
        GEMINI: {"thinking": "off"},
        NO_REASONING_OAI: {"thinking": "off"},
        OFF_BY_DEFAULT_CLAUDE: {},
    }


# ---- model catalog -----------------------------------------------------------

GEMINI_LEVELS = "gemini-3.8-flash"  # thinking levels: low, medium, high
GEMINI_LEVELS_XHIGH = "gemini-4-neon"  # thinking levels: low ... xhigh
DEEPSEEK = "deepseek-flash"
BEDROCK_SONNET = "bedrock/us.anthropic.claude-sonnet-5-5"


def thinking_config(kwargs):
    return kwargs["extra_body"]["extra_body"]["google"]["thinking_config"]


@pytest.mark.parametrize(
    "name, effort, level",
    [
        (GEMINI_LEVELS, "medium", "medium"),
        (GEMINI_LEVELS, "max", "high"),  # "max": the model's highest level
        (GEMINI_LEVELS_XHIGH, "max", "xhigh"),
        (GEMINI_LEVELS_XHIGH, "xhigh", "xhigh"),
    ],
)
def test_gemini_3_and_later_use_thinking_levels(name, effort, level):
    (kwargs,) = one_model(name, n=1, reasoning_efforts=effort)
    assert thinking_config(kwargs) == {"thinking_level": level, "include_thoughts": True}


def test_gemini_thinking_level_auto_sends_nothing():
    (kwargs,) = one_model(GEMINI_LEVELS, n=1, reasoning_efforts="auto")
    assert "extra_body" not in kwargs


def test_gemini_thinking_level_rejects_unknown_efforts():
    # Checked when the client is created, for the global efforts too.
    with pytest.raises(ValueError, match="not 'minimal'"):
        LLMClient(model_names=[GEMINI_LEVELS], reasoning_efforts="minimal", verbose=False)
    with pytest.raises(ValueError, match="not 'xhigh'"):
        LLMClient(
            model_names=[GEMINI_LEVELS, CHAT],
            model_kwargs={GEMINI_LEVELS: {"reasoning_efforts": ["low", "xhigh"]}},
            verbose=False,
        )


def test_deepseek_thinking_and_effort():
    (kwargs,) = one_model(DEEPSEEK, n=1, reasoning_efforts="high")
    assert kwargs["reasoning_effort"] == "high"
    assert "extra_body" not in kwargs  # thinks by default
    samples = one_model(
        DEEPSEEK,
        temperatures=0.4,
        model_kwargs={DEEPSEEK: {"thinking": False}},
    )
    assert all(k["extra_body"] == {"thinking": {"type": "disabled"}} for k in samples)
    assert {k["temperature"] for k in samples} == {0.4}
    (kwargs,) = one_model(DEEPSEEK, n=1, model_kwargs={DEEPSEEK: {"thinking": True}})
    assert kwargs["extra_body"] == {"thinking": {"type": "enabled"}}


def test_bedrock_claude_follows_the_same_rules():
    samples = one_model(
        BEDROCK_SONNET,
        max_tokens=32000,
        model_kwargs={BEDROCK_SONNET: {"thinking": False}},
    )
    assert all(k["extra_body"]["thinking"] == {"type": "between_tools"} for k in samples)
    assert {k["max_tokens"] for k in samples} == {16384}
    assert all("temperature" not in k for k in samples)


def test_prices_of_bedrock_and_azure_models():
    from shinka.llm.models.pricing import claude_prices, openai_prices

    # As the provider modules see them: without the bedrock/ or azure- prefix.
    assert claude_prices("us.anthropic.claude-sonnet-5-5") == claude_prices("claude-sonnet-5-5")
    # The Azure table is only read for Azure deployments...
    assert openai_prices("gpt-4.1", azure=True)["input_price"] == pytest.approx(2.0e-6)
    with pytest.raises(KeyError):
        openai_prices("gpt-4.1")
    # ...and one not listed there is priced as the OpenAI model.
    assert openai_prices("gpt-6.2-sol", azure=True) == openai_prices("gpt-6.2-sol")


def test_query_prices_azure_deployments_from_the_azure_table(monkeypatch):
    import shinka.llm.query as query_module

    seen = {}

    def fake_query_openai(client, model, *args, model_posteriors=None, azure=False, **kwargs):
        seen.update(model=model, azure=azure, kwargs=kwargs)
        return "result"

    monkeypatch.setattr(query_module, "query_openai", fake_query_openai)
    monkeypatch.setattr(
        query_module,
        "get_client_llm",
        lambda name, **kw: (object(), name.removeprefix("azure-")),
    )
    assert query_module.query("azure-gpt-4.1", "m", "s", temperature=0.5) == "result"
    assert seen == {"model": "gpt-4.1", "azure": True, "kwargs": {"temperature": 0.5}}
    query_module.query("gpt-6.2-sol", "m", "s")
    assert seen["azure"] is False


AZURE_REASONING = "azure-gpt-6.2-sol"  # an Azure deployment of an OpenAI reasoning model


def test_azure_deployment_of_a_reasoning_model_follows_its_rules():
    (kwargs,) = one_model(AZURE_REASONING, n=1, temperatures=0.0, reasoning_efforts="high")
    assert kwargs["temperature"] == 1.0
    assert kwargs["reasoning"] == {"effort": "high"}
    # Thinking on is accepted; off isn't, as for gpt-6.2-sol itself.
    LLMClient(
        model_names=[AZURE_REASONING],
        reasoning_efforts="high",
        model_kwargs={AZURE_REASONING: {"thinking": True}},
        verbose=False,
    )
    with pytest.raises(ValueError, match="'none'"):
        validate_model_kwargs([AZURE_REASONING], {AZURE_REASONING: {"thinking": False}})
    # A deployment of a model that accepts effort "none" can turn it off.
    (kwargs,) = one_model(
        "azure-gpt-6-luna", n=1, model_kwargs={"azure-gpt-6-luna": {"thinking": False}}
    )
    assert kwargs["reasoning"] == {"effort": "none"}


def test_old_azure_deployments_keep_their_classification():
    (kwargs,) = one_model(CHAT, n=1, temperatures=0.3)  # azure-gpt-4.1-mini
    assert kwargs["temperature"] == 0.3 and "reasoning" not in kwargs
    (kwargs,) = one_model("azure-o4-mini", n=1, temperatures=0.3, reasoning_efforts="low")
    assert kwargs["temperature"] == 1.0 and kwargs["reasoning"] == {"effort": "low"}


@pytest.mark.parametrize("name, effort", [(GEMINI, "xhigh"), (BUDGET_CLAUDE, "minimal")])
def test_global_efforts_without_a_thinking_budget_fail_at_start_up(name, effort):
    with pytest.raises(ValueError, match="no thinking budget"):
        LLMClient(model_names=[name, CHAT], reasoning_efforts=effort, verbose=False)
    # Its own efforts, or thinking off, make the global ones irrelevant.
    LLMClient(
        model_names=[name, CHAT],
        reasoning_efforts=effort,
        model_kwargs={name: {"reasoning_efforts": "low"}},
        verbose=False,
    )
    LLMClient(
        model_names=[name, CHAT],
        reasoning_efforts=effort,
        model_kwargs={name: {"thinking": False}},
        verbose=False,
    )
