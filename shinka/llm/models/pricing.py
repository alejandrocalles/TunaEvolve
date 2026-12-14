# Available models and pricing
# Anthropic: https://www.anthropic.com/pricing#anthropic-api
# OpenAI: https://platform.openai.com/docs/pricing
# DeepSeek: https://api-docs.deepseek.com/quick_start/pricing/
# Gemini: https://ai.google.dev/gemini-api/docs/pricing

M = 1000000

CLAUDE_MODELS = {
    "claude-3-5-haiku-20241022": {
        "input_price": 0.8 / M,
        "output_price": 4.0 / M,
    },
    "claude-3-5-sonnet-20241022": {
        "input_price": 3.0 / M,
        "output_price": 15.0 / M,
    },
    "claude-3-opus-20240229": {
        "input_price": 15.0 / M,
        "output_price": 75.0 / M,
    },
    "claude-3-7-sonnet-20250219": {
        "input_price": 3.0 / M,
        "output_price": 15.0 / M,
    },
    "us.anthropic.claude-3-7-sonnet-20250219-v1:0": {
        "input_price": 3.0 / M,
        "output_price": 15.0 / M,
    },
    "claude-4-sonnet-20250514": {
        "input_price": 3.0 / M,
        "output_price": 15.0 / M,
    },
    "us.anthropic.claude-sonnet-4-20250514-v1:0": {
        "input_price": 3.0 / M,
        "output_price": 15.0 / M,
    },
    "claude-sonnet-4-5-20250929": {
        "input_price": 3.0 / M,
        "output_price": 15.0 / M,
    },
    # Prices below are from Anthropic, Nov 2026.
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

OPENAI_MODELS = {
    "gpt-4o-mini": {
        "input_price": 0.15 / M,
        "output_price": 0.6 / M,
    },
    "gpt-4o-2024-08-06": {
        "input_price": 2.5 / M,
        "output_price": 10.0 / M,
    },
    "gpt-4o-mini-2024-07-18": {
        "input_price": 0.15 / M,
        "output_price": 0.6 / M,
    },
    "o1-2024-12-17": {
        "input_price": 15.0 / M,
        "output_price": 60.0 / M,
    },
    "o3-mini-2025-01-31": {
        "input_price": 1.1 / M,
        "output_price": 4.4 / M,
    },
    "o3-mini": {
        "input_price": 1.1 / M,
        "output_price": 4.4 / M,
    },
    "gpt-4.5-preview-2025-02-27": {
        "input_price": 75.0 / M,
        "output_price": 150.0 / M,
    },
    "gpt-4.1-2025-04-14": {
        "input_price": 2.0 / M,
        "output_price": 8.0 / M,
    },
    "gpt-4.1": {
        "input_price": 2.0 / M,
        "output_price": 8.0 / M,
    },
    "gpt-4.1-mini-2025-04-14": {
        "input_price": 0.4 / M,
        "output_price": 1.6 / M,
    },
    "gpt-4.1-mini": {
        "input_price": 0.4 / M,
        "output_price": 1.6 / M,
    },
    "gpt-4.1-nano-2025-04-14": {
        "input_price": 0.1 / M,
        "output_price": 0.4 / M,
    },
    "gpt-4.1-nano": {
        "input_price": 0.1 / M,
        "output_price": 0.4 / M,
    },
    "o3-2025-04-16": {
        "input_price": 10.0 / M,
        "output_price": 40.0 / M,
    },
    "o4-mini-2025-04-16": {
        "input_price": 1.1 / M,
        "output_price": 4.4 / M,
    },
    "o4-mini": {
        "input_price": 1.1 / M,
        "output_price": 4.4 / M,
    },
    "gpt-5": {
        "input_price": 1.25 / M,
        "output_price": 10.0 / M,
    },
    "gpt-5-mini": {
        "input_price": 0.25 / M,
        "output_price": 2.0 / M,
    },
    "gpt-5-nano": {
        "input_price": 0.05 / M,
        "output_price": 0.4 / M,
    },
    "gpt-5.1": {
        "input_price": 1.25 / M,
        "output_price": 10.0 / M,
    },
    "gpt-5.2": {
        "input_price": 1.75 / M,
        "output_price": 14.0 / M,
    },
    # Prices below are from OpenAI, Dec 2026.
    # rates are for prompts under 272K tokens; long-context rates are higher.
    "gpt-5.4": {
        "input_price": 2.5 / M,
        "output_price": 15.0 / M,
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


# DeepSeek bills peak hours (01:00-04:00 and 06:00-10:00 UTC, Mon-Fri) at
# twice the off-peak rate; the cache-miss peak rate is used as an upper bound.
DEEPSEEK_MODELS = {
    "deepseek-flash": {
        "input_price": 0.3 / M,
        "output_price": 1.2 / M,
    },
    "deepseek-v4-flash": {
        "input_price": 0.3 / M,
        "output_price": 1.2 / M,
    },
    "deepseek-v4-pro": {
        "input_price": 1.32 / M,
        "output_price": 3.96 / M,
    },
    "deepseek-reasoner": {
        "input_price": 0.55 / M,
        "output_price": 2.19 / M,
    },
}

GEMINI_MODELS = {
    "gemini-2.5-pro": {
        "input_price": 1.25 / M,
        "output_price": 10.0 / M,
    },
    "gemini-2.5-flash": {
        "input_price": 0.3 / M,
        "output_price": 2.5 / M,
    },
    "gemini-2.5-flash-lite-preview-06-17": {
        "input_price": 0.1 / M,
        "output_price": 0.4 / M,
    },
    "gemini-3-pro-preview" : {
        "input_price": 2.0 / M,
        "output_price": 12.0 / M,
    },
    "gemini-3-flash-preview" : {
        "input_price": 0.5 / M,
        "output_price": 3.0 / M,
    },
    # Prices below are from Google, Dec 2026.
    # gemini-3.8-flash and gemini-3.6-flash go up to $1.50 / $7.50 on 2027-01-01.
    # gemini-3.1-pro-preview costs $4 / $18 for prompts over 200K tokens.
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
    "gemini-3.8-flash": {
        "input_price": 0.75 / M,
        "output_price": 3.75 / M,
    },
    "gemini-3.6-flash": {
        "input_price": 0.75 / M,
        "output_price": 3.75 / M,
    },
    "gemini-3.5-flash-lite": {
        "input_price": 0.3 / M,
        "output_price": 2.5 / M,
    },
    "gemini-3.1-pro-preview": {
        "input_price": 2.0 / M,
        "output_price": 12.0 / M,
    },
    "gemini-3.1-flash-lite": {
        "input_price": 0.25 / M,
        "output_price": 1.5 / M,
    },
    "gemini-2.5-flash-lite": {
        "input_price": 0.1 / M,
        "output_price": 0.4 / M,
    },
}

BEDROCK_MODELS = {
    "bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0": CLAUDE_MODELS[
        "claude-3-5-sonnet-20241022"
    ],
    "bedrock/anthropic.claude-3-5-haiku-20241022-v1:0": CLAUDE_MODELS[
        "claude-3-5-haiku-20241022"
    ],
    "bedrock/anthropic.claude-3-opus-20240229-v1:0": CLAUDE_MODELS[
        "claude-3-opus-20240229"
    ],
    "bedrock/us.anthropic.claude-3-7-sonnet-20250219-v1:0": CLAUDE_MODELS[
        "claude-3-7-sonnet-20250219"
    ],
    "bedrock/us.anthropic.claude-sonnet-4-20250514-v1:0": CLAUDE_MODELS[
        "claude-4-sonnet-20250514"
    ],
}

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
    "o3-mini-2025-01-31",
    "o1-2024-12-17",
    "o3-2025-04-16",
    "o4-mini-2025-04-16",
    "o4-mini",
    "o3-mini",
    "gpt-5",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-5.1",
    "gpt-5.2",
    "gpt-5.4",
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

REASONING_CLAUDE_MODELS = [
    "claude-3-7-sonnet-20250219",
    "claude-4-sonnet-20250514",
    "claude-sonnet-4-5-20250929",
    "claude-haiku-4-5",
]

# Claude models that use adaptive thinking with `output_config.effort` instead
# of `budget_tokens`, and reject `temperature` / `top_p` / `top_k`.
ADAPTIVE_THINKING_CLAUDE_MODELS = [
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
]

REASONING_DEEPSEEK_MODELS = [
    "deepseek-reasoner",
]

REASONING_GEMINI_MODELS = [
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite-preview-06-17",
    "gemini-3-pro-preview",
    "gemini-3-flash-preview",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
]

REASONING_AZURE_MODELS = [
    "azure-o3-mini",
    "azure-o4-mini",
    "azure-gpt-5",
    "azure-gpt-5-mini",
    "azure-gpt-5-nano",
]

REASONING_BEDROCK_MODELS = [
    "bedrock/us.anthropic.claude-3-7-sonnet-20250219-v1:0",
    "bedrock/us.anthropic.claude-sonnet-4-20250514-v1:0",
]
