# Available models and pricing (USD per token), checked 2027-01-02.
# Anthropic: https://platform.claude.com/docs/en/about-claude/models
# OpenAI: https://developers.openai.com/api/docs/pricing and .../docs/deprecations
# DeepSeek: https://api-docs.deepseek.com/quick_start/pricing
# Gemini: https://aistudio.google.com/docs/pricing and .../docs/deprecations
# Amazon Bedrock: https://docs.aws.amazon.com/bedrock/latest/userguide/model-lifecycle-legacy.md

M = 1000000

CLAUDE_MODELS = {
    "claude-fable-5-2": {
        "input_price": 8.0 / M,
        "output_price": 40.0 / M,
    },
    "claude-fable-5-1": {
        "input_price": 10.0 / M,
        "output_price": 50.0 / M,
    },
    "claude-fable-5": {
        "input_price": 10.0 / M,
        "output_price": 50.0 / M,
    },
    "claude-opus-5-5": {
        "input_price": 4.0 / M,
        "output_price": 20.0 / M,
    },
    "claude-opus-5": {
        "input_price": 5.0 / M,
        "output_price": 25.0 / M,
    },
    "claude-opus-4-8": {
        "input_price": 5.0 / M,
        "output_price": 25.0 / M,
    },
    "claude-opus-4-7": {
        "input_price": 5.0 / M,
        "output_price": 25.0 / M,
    },
    "claude-opus-4-6": {
        "input_price": 5.0 / M,
        "output_price": 25.0 / M,
    },
    "claude-sonnet-5-5": {
        "input_price": 2.0 / M,
        "output_price": 10.0 / M,
    },
    "claude-sonnet-5": {
        "input_price": 2.0 / M,
        "output_price": 10.0 / M,
    },
    "claude-sonnet-4-6": {
        "input_price": 3.0 / M,
        "output_price": 15.0 / M,
    },
    # Prompts up to 100K tokens; $0.50 / $2.50 beyond that.
    "claude-haiku-5-5": {
        "input_price": 0.1 / M,
        "output_price": 0.5 / M,
    },
    "claude-haiku-4-5": {
        "input_price": 1.0 / M,
        "output_price": 5.0 / M,
    },
}

# Rates are for prompts under 272K tokens; models with a long-context rate
# charge 2x input and 1.5x output above that.
OPENAI_MODELS = {
    # Deprecated: shuts down 2027-04-01 (replacement: gpt-6.2-sol).
    "gpt-5.1": {
        "input_price": 1.25 / M,
        "output_price": 10.0 / M,
    },
    "gpt-5.2": {
        "input_price": 1.75 / M,
        "output_price": 14.0 / M,
    },
    "gpt-5.2-pro": {
        "input_price": 21.0 / M,
        "output_price": 168.0 / M,
    },
    "gpt-5.4": {
        "input_price": 2.5 / M,
        "output_price": 15.0 / M,
    },
    "gpt-5.4-mini": {
        "input_price": 0.75 / M,
        "output_price": 4.5 / M,
    },
    "gpt-5.4-pro": {
        "input_price": 30.0 / M,
        "output_price": 180.0 / M,
    },
    "gpt-5.5": {
        "input_price": 5.0 / M,
        "output_price": 30.0 / M,
    },
    "gpt-5.5-pro": {
        "input_price": 30.0 / M,
        "output_price": 180.0 / M,
    },
    "gpt-5.6-sol": {
        "input_price": 5.0 / M,
        "output_price": 30.0 / M,
    },
    "gpt-5.6-terra": {
        "input_price": 2.0 / M,
        "output_price": 12.0 / M,
    },
    "gpt-5.6-luna": {
        "input_price": 0.2 / M,
        "output_price": 1.2 / M,
    },
    "gpt-6-astra": {
        "input_price": 10.0 / M,
        "output_price": 50.0 / M,
    },
    "gpt-6-sol": {
        "input_price": 2.0 / M,
        "output_price": 10.0 / M,
    },
    "gpt-6-luna": {
        "input_price": 0.1 / M,
        "output_price": 0.5 / M,
    },
    "gpt-6.1-sol": {
        "input_price": 2.0 / M,
        "output_price": 10.0 / M,
    },
    "gpt-6.1-terra": {
        "input_price": 1.0 / M,
        "output_price": 5.0 / M,
    },
    "gpt-6.2-astra": {
        "input_price": 8.0 / M,
        "output_price": 40.0 / M,
    },
    "gpt-6.2-sol": {
        "input_price": 2.0 / M,
        "output_price": 10.0 / M,
    },
    "gpt-6.3-astra": {
        "input_price": 8.0 / M,
        "output_price": 40.0 / M,
    },
}

# Azure OpenAI deployments whose base model OpenAI itself no longer serves.
# Azure retires models on its own schedule, which couldn't be checked; the
# prices are OpenAI's last ones for these models. An `azure-<name>` model not
# listed here is priced as `<name>` in OPENAI_MODELS.
AZURE_MODELS = {
    "azure-gpt-4o-mini": {
        "input_price": 0.15 / M,
        "output_price": 0.6 / M,
    },
    "azure-gpt-4.1": {
        "input_price": 2.0 / M,
        "output_price": 8.0 / M,
    },
    "azure-gpt-4.1-mini": {
        "input_price": 0.4 / M,
        "output_price": 1.6 / M,
    },
    "azure-o3-mini": {
        "input_price": 1.1 / M,
        "output_price": 4.4 / M,
    },
    "azure-o4-mini": {
        "input_price": 1.1 / M,
        "output_price": 4.4 / M,
    },
    "azure-gpt-5": {
        "input_price": 1.25 / M,
        "output_price": 10.0 / M,
    },
    "azure-gpt-5-mini": {
        "input_price": 0.25 / M,
        "output_price": 2.0 / M,
    },
    "azure-gpt-5-nano": {
        "input_price": 0.05 / M,
        "output_price": 0.4 / M,
    },
}

# DeepSeek bills peak hours (01:00-04:00 and 06:00-10:00 UTC, Mon-Fri) at
# twice the off-peak rate; the cache-miss peak rate is used as an upper bound.
DEEPSEEK_MODELS = {
    # Served by DeepSeek-V4.1-Flash.
    "deepseek-flash": {
        "input_price": 0.3 / M,
        "output_price": 1.2 / M,
    },
    "deepseek-v4-pro": {
        "input_price": 1.32 / M,
        "output_price": 3.96 / M,
    },
}

# gemini-3.1-pro-preview costs $4 / $18 for prompts over 200K tokens.
GEMINI_MODELS = {
    "gemini-4-carbon": {
        "input_price": 4.0 / M,
        "output_price": 20.0 / M,
    },
    "gemini-4-neon": {
        "input_price": 3.0 / M,
        "output_price": 15.0 / M,
    },
    "gemini-4-hydrogen": {
        "input_price": 1.5 / M,
        "output_price": 7.5 / M,
    },
    "gemini-helium": {
        "input_price": 1.5 / M,
        "output_price": 7.5 / M,
    },
    "gemini-3.8-flash": {
        "input_price": 1.5 / M,
        "output_price": 7.5 / M,
    },
    "gemini-3.6-flash": {
        "input_price": 1.5 / M,
        "output_price": 7.5 / M,
    },
    "gemini-3.5-flash-lite": {
        "input_price": 0.3 / M,
        "output_price": 2.5 / M,
    },
    "gemini-3.1-pro-preview": {
        "input_price": 2.0 / M,
        "output_price": 12.0 / M,
    },
    # Deprecated: shuts down 2027-05-07 (replacement: gemini-3.5-flash-lite).
    "gemini-3.1-flash-lite": {
        "input_price": 0.25 / M,
        "output_price": 1.5 / M,
    },
    "gemini-3-flash-preview": {
        "input_price": 0.5 / M,
        "output_price": 3.0 / M,
    },
    "gemini-2.5-flash-lite": {
        "input_price": 0.1 / M,
        "output_price": 0.4 / M,
    },
}

# Claude on Amazon Bedrock through `bedrock-runtime` (`bedrock/<inference
# profile id>`), mapped to the same model on the Claude API. Bedrock's prices
# couldn't be checked: the Claude API's are used.
BEDROCK_CLAUDE_MODELS = {
    "bedrock/us.anthropic.claude-opus-5-5": "claude-opus-5-5",
    "bedrock/us.anthropic.claude-sonnet-5-5": "claude-sonnet-5-5",
    "bedrock/us.anthropic.claude-haiku-5-5": "claude-haiku-5-5",
}
BEDROCK_MODELS = {
    name: CLAUDE_MODELS[base] for name, base in BEDROCK_CLAUDE_MODELS.items()
}


def _with_bedrock(claude_models):
    """`claude_models` and the Bedrock names of the same models."""
    return claude_models + [
        name for name, base in BEDROCK_CLAUDE_MODELS.items() if base in claude_models
    ]


def claude_prices(model: str) -> dict:
    """The prices of a Claude model, by its Claude API name or, for Bedrock,
    its inference profile id."""
    if model in CLAUDE_MODELS:
        return CLAUDE_MODELS[model]
    return BEDROCK_MODELS["bedrock/" + model]


def openai_prices(model: str, azure: bool = False) -> dict:
    """The prices of OpenAI model `model`, or, with `azure`, of the Azure
    deployment `azure-<model>`: from AZURE_MODELS if listed there, else as
    the same model on OpenAI."""
    if azure and "azure-" + model in AZURE_MODELS:
        return AZURE_MODELS["azure-" + model]
    return OPENAI_MODELS[model]


LOCAL_VLLM_MODELS = {
    "qwen/qwen3-4b" : {
        "input_price": 0.0 / M,
        "output_price": 0.0 / M,
    },
    "google/gemma-3-12b-it" : {
        "input_price": 0.0 / M,
        "output_price": 0.0 / M,
    },
}

REASONING_OAI_MODELS = [
    "gpt-5.1",
    "gpt-5.2",
    "gpt-5.2-pro",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-pro",
    "gpt-5.5",
    "gpt-5.5-pro",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-6-astra",
    "gpt-6-sol",
    "gpt-6-luna",
    "gpt-6.1-sol",
    "gpt-6.1-terra",
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-6.3-astra",
]

# Claude models that think with a `budget_tokens` budget.
REASONING_CLAUDE_MODELS = [
    "claude-haiku-4-5",
]

# Claude models that use adaptive thinking with `output_config.effort` instead
# of `budget_tokens`, and reject `temperature` / `top_p` / `top_k`.
ADAPTIVE_THINKING_CLAUDE_MODELS = _with_bedrock([
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-fable-5",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-5-5",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
    "claude-haiku-5-5",
])

# DeepSeek models think by default; thinking can be turned off per request.
REASONING_DEEPSEEK_MODELS = [
    "deepseek-flash",
    "deepseek-v4-pro",
]

REASONING_GEMINI_MODELS = [
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-helium",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-flash-lite",
]

# Gemini models whose thinking is set with `thinking_level`, and the levels
# each accepts, lowest first. The other Gemini reasoning models take a
# `thinking_budget`.
GEMINI_THINKING_LEVELS = {
    "gemini-4-carbon": ["low", "medium", "high"],
    "gemini-4-neon": ["low", "medium", "high", "xhigh"],
    "gemini-4-hydrogen": ["low", "medium", "high", "xhigh"],
    "gemini-helium": ["minimal", "low", "medium", "high", "xhigh"],
    "gemini-3.8-flash": ["low", "medium", "high"],
    "gemini-3.6-flash": ["minimal", "low", "medium", "high"],
    "gemini-3.5-flash-lite": ["minimal", "low", "medium", "high"],
    "gemini-3.1-pro-preview": ["low", "medium", "high"],
    "gemini-3.1-flash-lite": ["minimal", "low", "medium", "high"],
    "gemini-3-flash-preview": ["minimal", "low", "medium", "high"],
}

REASONING_AZURE_MODELS = [
    "azure-o3-mini",
    "azure-o4-mini",
    "azure-gpt-5",
    "azure-gpt-5-mini",
    "azure-gpt-5-nano",
]

# Claude models on Bedrock that think with a `budget_tokens` budget.
REASONING_BEDROCK_MODELS = [
    name for name, base in BEDROCK_CLAUDE_MODELS.items() if base in REASONING_CLAUDE_MODELS
]

# ---- Turning thinking on and off (the `thinking` key of `model_kwargs`) ----

# Adaptive-thinking Claude models that don't think unless
# `thinking: {type: "adaptive"}` is sent.
THINKING_OFF_BY_DEFAULT_CLAUDE_MODELS = _with_bedrock([
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
])

# Claude models whose thinking can't be turned off.
ALWAYS_THINKING_CLAUDE_MODELS = _with_bedrock([
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-fable-5",
    "claude-opus-5-5",
])

# Claude models that turn thinking off with `{type: "between_tools"}`, as
# they reject `{type: "disabled"}`.
BETWEEN_TOOLS_CLAUDE_MODELS = _with_bedrock([
    "claude-sonnet-5-5",
])

# Claude models that accept thinking off only at effort "high" or lower.
THINKING_OFF_UP_TO_HIGH_EFFORT_CLAUDE_MODELS = _with_bedrock([
    "claude-opus-5",
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
])

# OpenAI models known to accept `reasoning.effort: "none"`. Add a model here
# once you know it accepts "none"; thinking can't be turned off for the others.
NO_REASONING_OAI_MODELS = [
    "gpt-5.1",
    "gpt-5.2",
    "gpt-5.5",
    "gpt-6-luna",
    "gpt-6.1-terra",
]

# Gemini models whose thinking can be turned off (`thinking_budget: 0`).
THINKING_OPTIONAL_GEMINI_MODELS = [
    "gemini-2.5-flash-lite",
]

# Gemini models that don't think unless given a thinking budget.
THINKING_OFF_BY_DEFAULT_GEMINI_MODELS = [
    "gemini-2.5-flash-lite",
]
