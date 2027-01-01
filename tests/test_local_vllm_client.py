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


def fake_response(text: str, reasoning: str = ""):
    from types import SimpleNamespace

    output = []
    if reasoning:
        output.append(SimpleNamespace(type="reasoning", summary=[], content=[SimpleNamespace(type="reasoning_text", text=reasoning)]))
    output.append(SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text=text)]))
    return SimpleNamespace(status="completed", output=output, output_text=text, usage=SimpleNamespace(output_tokens=10))


def test_parsed_reasoning_is_kept_apart_from_the_text():
    from shinka.llm.models.local_vllm import parse_vllm_response, reasoning_text

    response = fake_response("<NAME>x</NAME>", reasoning="Let me think.")
    assert reasoning_text(response) == "Let me think."
    assert parse_vllm_response(response, "m", {})[0] == "<NAME>x</NAME>"
    assert reasoning_text(fake_response("answer")) == ""


def test_inline_reasoning_is_reported(caplog):
    from shinka.llm.models.local_vllm import parse_vllm_response

    with caplog.at_level("WARNING"):
        content, _ = parse_vllm_response(fake_response("<think>hmm</think><NAME>x</NAME>"), "m", {})
    assert content == "<think>hmm</think><NAME>x</NAME>"
    assert "<think>" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING"):
        parse_vllm_response(fake_response("<NAME>x</NAME>"), "m", {})
    assert caplog.text == ""


def test_query_result_keeps_the_reasoning():
    from types import SimpleNamespace

    from shinka.llm.models.local_vllm import query_local_vllm

    response = fake_response("<NAME>x</NAME>", reasoning="Let me think.")
    response.usage.input_tokens = 5
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: response))
    result = query_local_vllm(client, "m", "msg", "system", [], None)
    assert result.content == "<NAME>x</NAME>" and result.thought == "Let me think."
    assert result.to_dict()["thought"] == "Let me think."
