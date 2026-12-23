import pytest

from shinka.llm import client as client_module
from shinka.llm.client import get_client_llm, local_vllm_model_ids, set_local_vllm_server


@pytest.fixture(autouse=True)
def restore_local_server():
    base_url, api_key = client_module._local_vllm_base_url, client_module._local_vllm_api_key
    yield
    set_local_vllm_server(base_url, api_key)


def test_clients_use_the_server_that_was_set():
    set_local_vllm_server("http://127.0.0.1:9123/v1", "secret")
    client, model_name = get_client_llm("local-some/model")
    assert str(client.base_url).rstrip("/") == "http://127.0.0.1:9123/v1"
    assert client.api_key == "secret"
    assert model_name == "some/model"


def test_placeholder_key_without_api_key():
    set_local_vllm_server("http://127.0.0.1:8000/v1", None)
    client, _ = get_client_llm("local-some/model", async_client=True)
    assert client.api_key == "EMPTY"


def test_local_model_ids():
    assert local_vllm_model_ids(["gemini-3-flash-preview", "local-a/b", "qwen/qwen3-4b"]) == {"a/b", "qwen/qwen3-4b"}
