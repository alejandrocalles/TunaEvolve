from typing import Any, Iterable, Optional, Set, Tuple
import os
import anthropic
import openai
import instructor
from pathlib import Path
from dotenv import load_dotenv
from .models.pricing import (
    CLAUDE_MODELS,
    BEDROCK_MODELS,
    OPENAI_MODELS,
    DEEPSEEK_MODELS,
    GEMINI_MODELS,
    LOCAL_VLLM_MODELS,
)

env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

# Where the local vLLM server is: changed with `set_local_vllm_server` by
# whoever starts it, since its host, port and API key are configurable
_local_vllm_base_url = "http://127.0.0.1:8000/v1"
_local_vllm_api_key: Optional[str] = None


def set_local_vllm_server(base_url: str, api_key: Optional[str] = None) -> None:
    """Sets the address and API key of the local vLLM server for the clients
    created afterwards, in this process and in processes forked from it.

    Args:
        base_url:
            The URL of its OpenAI-compatible API, e.g. "http://127.0.0.1:8000/v1".
        api_key:
            The key the server requires, if any.
    """
    global _local_vllm_base_url, _local_vllm_api_key
    _local_vllm_base_url = base_url
    _local_vllm_api_key = api_key


def is_local_vllm_model(model_name: str) -> bool:
    """Whether `model_name` is served by the local vLLM server."""
    return model_name in LOCAL_VLLM_MODELS.keys() or model_name.startswith("local-")


def local_vllm_model_id(model_name: str) -> str:
    """The name the local vLLM server serves `model_name` under: without its `local-` prefix."""
    return model_name.removeprefix("local-")


def local_vllm_model_ids(model_names: Iterable[str]) -> Set[str]:
    """The models among `model_names` that the local vLLM server must serve."""
    return {local_vllm_model_id(name) for name in model_names if is_local_vllm_model(name)}


def get_client_llm(
    model_name: str,
    structured_output: bool = False,
    async_client: bool = False
) -> Tuple[Any, str]:
    """Get the client and model for the given model name.

    Args:
        model_name (str): The name of the model to get the client.

    Raises:
        ValueError: If the model is not supported.

    Returns:
        The client and model for the given model name.
    """
    # print(f"Getting client for model {model_name}")
    if model_name in CLAUDE_MODELS.keys():
        client = anthropic.AsyncAnthropic() if async_client else anthropic.Anthropic()
        if structured_output:
            client = instructor.from_anthropic(
                client, mode=instructor.mode.Mode.ANTHROPIC_JSON
            )
    elif model_name in BEDROCK_MODELS.keys():
        model_name = model_name.split("/")[-1]
        aws_access_key=os.getenv("AWS_ACCESS_KEY_ID")
        aws_secret_key=os.getenv("AWS_SECRET_ACCESS_KEY")
        aws_region=os.getenv("AWS_REGION_NAME")
        client = anthropic.AsyncAnthropicBedrock(
            aws_access_key=aws_access_key,
            aws_secret_key=aws_secret_key,
            aws_region=aws_region
        ) if async_client else anthropic.AnthropicBedrock(
            aws_access_key=aws_access_key,
            aws_secret_key=aws_secret_key,
            aws_region=aws_region
        )
        if structured_output:
            client = instructor.from_anthropic(
                client, mode=instructor.mode.Mode.ANTHROPIC_JSON
            )
    elif model_name in OPENAI_MODELS.keys():
        client = openai.AsyncOpenAI() if async_client else openai.OpenAI()
        if structured_output:
            client = instructor.from_openai(client, mode=instructor.Mode.TOOLS_STRICT)
    elif model_name.startswith("azure-"):
        # get rid of the azure- prefix
        model_name = model_name.split("azure-")[-1]
        api_key=os.getenv("AZURE_OPENAI_API_KEY")
        api_version=os.getenv("AZURE_API_VERSION")
        azure_endpoint=os.environ["AZURE_API_ENDPOINT"]
        client = openai.AsyncAzureOpenAI(
            api_key=api_key,
            api_version=api_version,
            azure_endpoint=azure_endpoint,
        ) if async_client else openai.AzureOpenAI(
            api_key=api_key,
            api_version=api_version,
            azure_endpoint=azure_endpoint
        )
        if structured_output:
            client = instructor.from_openai(client, mode=instructor.Mode.TOOLS_STRICT)
    elif model_name in DEEPSEEK_MODELS.keys():
        api_key=os.environ["DEEPSEEK_API_KEY"]
        base_url="https://api.deepseek.com"
        client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
        ) if async_client else openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        if structured_output:
            client = instructor.from_openai(client, mode=instructor.Mode.MD_JSON)
    elif model_name in GEMINI_MODELS.keys():
        api_key=os.environ["GEMINI_API_KEY"]
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
        client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
        ) if async_client else openai.OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        if structured_output:
            client = instructor.from_openai(
                client,
                mode=instructor.Mode.GEMINI_JSON,
            )
    elif is_local_vllm_model(model_name):
        # the OpenAI client requires a key: a placeholder if the server needs none
        api_key = _local_vllm_api_key or "EMPTY"
        base_url = _local_vllm_base_url
        client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
        ) if async_client else openai.OpenAI(
            api_key = api_key,
            base_url=base_url,
        )
        if structured_output:
            client = instructor.from_openai(client, mode=instructor.Mode.MD_JSON)
        if model_name.startswith("local-"):
            model_name = local_vllm_model_id(model_name)
            setattr(client, "_has_local_provider", True)
    else:
        raise ValueError(f"Model {model_name} not supported.")

    return client, model_name
