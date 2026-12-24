"""Shared fixtures of the unit tests."""
import pathlib

import pytest

TINY_WORDS = ["<pad>", "<unk>", "<s>", "</s>"] + [f"w{i}" for i in range(60)]
TINY_CHAT_TEMPLATE = (
    "{% for m in messages %}<{{ m['role'] }}> {{ m['content'] }} </s> {% endfor %}"
    "{% if add_generation_prompt %}<assistant> {% endif %}"
)


def build_tiny_model(directory: pathlib.Path) -> pathlib.Path:
    """Saves a tiny, randomly initialized Llama model and its tokenizer (with
    a chat template) to `directory`, without downloading anything."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    words = TINY_WORDS + ["<system>", "<user>", "<assistant>"]
    tokenizer = Tokenizer(models.WordLevel({word: index for index, word in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<pad>", bos_token="<s>", eos_token="</s>"
    )
    fast_tokenizer.chat_template = TINY_CHAT_TEMPLATE
    fast_tokenizer.save_pretrained(directory)

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=len(words),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
    )
    LlamaForCausalLM(config).save_pretrained(directory)
    return directory


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory) -> pathlib.Path:
    return build_tiny_model(tmp_path_factory.mktemp("tiny_model"))


@pytest.fixture
def tiny_preference_dataset():
    """A preference dataset in the format of `build_dpo_dataset` (conversational)."""
    import datasets

    rows = [
        dict(
            prompt=[{"role": "system", "content": "w0"}, {"role": "user", "content": f"w{i} w{i + 1}"}],
            chosen=[{"role": "assistant", "content": f"w{i + 2} w{i + 3} w4"}],
            rejected=[{"role": "assistant", "content": f"w{i + 20}"}],
        )
        for i in range(8)
    ]
    return datasets.Dataset.from_list(rows)
