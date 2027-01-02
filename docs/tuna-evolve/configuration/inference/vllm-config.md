# `VLLMConfig`

How the local model is served with vLLM: where the server listens, how it
uses the GPUs, its context length, and any other flag of `vllm serve`.

| | |
|---|---|
| Class | `shinka.vllm.VLLMConfig` ([`shinka/vllm.py`](../../../../shinka/vllm.py)) |
| YAML key | `vllm_config` |
| Set in | [`configs/inference/single_gpu.yaml`](../../../../configs/inference/single_gpu.yaml), [`single_node.yaml`](../../../../configs/inference/single_node.yaml) |
| Read by | `VLLMServer` ([`shinka/vllm.py`](../../../../shinka/vllm.py)), started by `TunaEvolveLauncher` |
| Origin | TunaEvolve |

```yaml
vllm_config:
  _target_: shinka.vllm.VLLMConfig
  host: 127.0.0.1
  port: 8000
  gpu_memory_utilization: 0.9
  tensor_parallel_size: 1
  pipeline_parallel_size: 1
  trust_remote_code: false
  dtype: auto
  max_model_len: 8K
  extra_args: {}
  env: {}
  log_dir: ${output_dir}/vllm_logs
```

## When the server runs

The launcher starts a server only if a `local-` model is used:

- **With training,** a new server is started for each evolution period. It
  serves that period's checkpoint (`checkpoints_for_period_<p>/latest`) under
  the name `training_config.model_id`, and it is stopped before the training
  period that follows. The start-up time (loading the weights, compiling,
  capturing CUDA graphs) is paid once per period.
- **Without training,** one server serves the `local-` model for the whole
  run.

It is started as:

```bash
python -m vllm.entrypoints.cli.main serve <model folder or id> \
    --served-model-name <model id> --port <port> --host <host> <the flags from this configuration>
```

The clients of `local-` models are pointed at it (`http://<host>:<port>/v1`)
once it is ready. It is ready when it listens on its port, which vLLM does
only once the model is loaded. If the server exits, or isn't ready within
`default_startup_timeout`, the run stops with the location of the logs. If
the logs show a CUDA or `nvcc` problem, the error also gives a hint (see
[troubleshooting.md](../../troubleshooting.md)).

TunaEvolve sets `VLLM_USE_FLASHINFER_SAMPLER=0` for the server unless the
environment sets it. FlashInfer's sampler is compiled with `nvcc` at
start-up, which fails without a CUDA toolkit.

## Network

### `host`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `"127.0.0.1"` | `127.0.0.1` |

The address the server listens on. The default only accepts connections
from this machine, which is all TunaEvolve needs. `0.0.0.0` (or `::`)
accepts them from any machine that can reach it, e.g. to query the model
from a notebook elsewhere. Set an API key then. The runner always connects
through the loopback address when the server listens on all addresses.

### `port`

| Type | Default | In `configs/` |
|---|---|---|
| `int \| "auto"` | `8000` | `8000` |

The port the server listens on (1–65535), or `auto` to have the OS pick a
free one at each start. If another process already listens on the port,
such as a vLLM server left over from another run, the start fails with an
error rather than sending queries to the wrong server. Use `auto` when
several runs share a machine.

### `api_key_env_name`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `"VLLM_API_KEY"` | not set |

The environment variable (e.g. set in `.env`) that holds the key the server
requires from clients. When it is unset or empty, the server requires no key:
`VLLM_API_KEY` is ignored when `api_key_env_name` names another variable.
The key is passed to vLLM through `VLLM_API_KEY`, so it appears neither in
the logged command nor in the process list, and the clients of `local-`
models send it.

The key itself is never a setting: the configuration is printed at start-up
and saved with each launch. Worth setting with `host: 0.0.0.0`.

## GPUs and memory

### `gpu_memory_utilization`

| Type | Default | In `configs/` |
|---|---|---|
| `float \| None` | `None` (vLLM's default, 0.92 in vLLM 0.32) | `0.9` |

The fraction of each GPU's memory vLLM may use: the weights, activations,
and a KV cache that fills the rest. vLLM takes it all at start-up, whatever
the load. During evolution periods, anything else that needs the same GPUs
must fit in the remainder, such as an evaluator that uses CUDA. Lower it to
leave room. If vLLM fails to start because the memory is already in use,
check for other processes on the GPU.

Training doesn't share the GPUs with vLLM: the server is stopped first.

### `tensor_parallel_size`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `1` | `1` (`single_gpu`), `8` (`single_node`) |

The number of GPUs the model is split across, each layer divided between
them. On one machine, use the number of GPUs, if the model is too large for
one GPU or to serve faster. It must divide the model's number of attention
heads. The GPUs used are the first visible ones.

### `pipeline_parallel_size`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `1` | `1` |

The number of pipeline stages, each with a share of the layers, usually one
per node when a model spans several machines. TunaEvolve starts the server
on one machine, so keep `1`. Multi-node serving needs a Ray cluster set up
outside TunaEvolve.

For more on both kinds of parallelism, see vLLM's
[parallelism and scaling guide](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/).

### `dtype`

| Type | Default | In `configs/` |
|---|---|---|
| `"auto" \| "bfloat16" \| "float16" \| "half" \| "float" \| "float32"` | `"auto"` | `auto` |

The dtype of the weights and activations in vLLM. `auto` follows the dtype in
the model's configuration. A float32 checkpoint is served in the GPU's
preferred 16-bit dtype: bfloat16 on GPUs of compute capability 8.0 or newer,
float16 on older ones. vLLM 0.32 refuses float16 for Gemma 2 and 3 and GLM-4,
for numerical stability.

Each period serves the model in the dtype the training saved it in (see
[hardware-config.md](../training/hardware-config.md#precision)). With `auto`,
a bfloat16 base model trained in float32 is still served in bfloat16 on
recent GPUs. Set `dtype` explicitly to serve every period in the same
precision whatever the GPU.

### `max_num_seqs`

| Type | Default | In `configs/` |
|---|---|---|
| `int \| None` | `None` (vLLM's default) | not set |

The most requests vLLM processes at once, with the others queued. A lower
value frees KV-cache memory for long contexts. TunaEvolve's concurrency is
bounded by `async_llm_client_config.max_parallel_queries` and
`evo_config.max_parallel_jobs`, so the default is rarely reached.

### `enforce_eager`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `False` | not set |

Run the model without CUDA graphs: the server starts faster, and generates
more slowly. With training, the server restarts at every period, so the
start-up adds up. Worth trying for short periods or smoke tests, or to rule
out a problem with CUDA graphs.

## The model

### `max_model_len`

| Type | Default | In `configs/` |
|---|---|---|
| `int \| str` | `"8K"` | `8K` |

The longest context vLLM accepts: prompt and reply together, in tokens, or
in vLLM's shorthand (`8K`, `16k`, `1M`). A request whose prompt plus
`max_tokens` doesn't fit is refused, and a patch attempt is lost.

- TunaEvolve's prompts include the parent program and the inspirations, so
  they grow during a run. Leave room for the largest programs you expect,
  plus `llm_kwargs.max_tokens`.
- It can't exceed the model's own context length.
- The KV cache must hold at least one full context. If vLLM fails to start
  with a KV-cache memory error, lower it, or raise `gpu_memory_utilization`.
- With training, set `hyperparameters.max_length` to at most this value: a
  pair longer than any context vLLM served can't exist.

### `trust_remote_code`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `False` | `false` |

Run code from the model's repository, for architectures that aren't part of
vLLM or transformers. This executes code you haven't reviewed, so only use it
for models you trust. Training doesn't read this setting. A model that
needs it may not train.

### `seed`

| Type | Default | In `configs/` |
|---|---|---|
| `int \| None` | `None` (vLLM's default, 0 in vLLM 0.32) | not set |

The random seed of sampling. It fixes the server's random state, not
individual replies: concurrent requests are batched in an order that varies,
so runs still differ.

### `generation_config`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| None` | `None` (vLLM's default, `auto`) | not set |

Where vLLM takes its default sampling parameters from:

- `auto`: the model's `generation_config.json`. Many instruction-tuned
  models set `top_p`, `top_k` or a repetition penalty there.
- `vllm`: vLLM's own defaults (no `top_p` or `top_k` limit).
- a folder that contains a `generation_config.json`.

Parameters that a request sends take precedence. TunaEvolve sends the
temperature and the output limit (`llm_kwargs`), so the rest comes from
here. Period 0 serves a copy of the base model's files, and each trained
model is saved with the generation configuration it was loaded with, so
`auto` should keep the base model's settings throughout the run.

## Other flags and environment

### `extra_args`

| Type | Default | In `configs/` |
|---|---|---|
| `dict` | `{}` | `{}` |

Any other flag of [`vllm serve`](https://docs.vllm.ai/en/latest/configuration/serve_args.html),
by name without the leading dashes (`_` and `-` are equivalent):

| Value | Passed as |
|---|---|
| `true` | `--flag` |
| `false` | `--no-flag` |
| `null` | left out |
| a list | `--flag item1 item2 ...` |
| a mapping | `--flag '<JSON>'` |
| anything else | `--flag value` |

```yaml
vllm_config:
  extra_args:
    enable-prefix-caching: false
    max-num-batched-tokens: 8192
    compilation-config: {cudagraph_capture_sizes: [1, 2, 4, 8]}
    reasoning-parser: qwen3
```

Refused at start-up:

- the flags that are fields of this class (`seed`, `dtype`,
  `max-model-len`, ...), and their `no-` forms: set the field;
- the flags TunaEvolve sets itself: `model`, `served-model-name`, `host`,
  `port`, `api-key`, `uds`.

For models that reason before replying, see
[Models that think](#models-that-think) below.

On the command line, add a flag with `+`:
`uv run main.py +vllm_config.extra_args.max-num-batched-tokens=8192`.

### `env`

| Type | Default | In `configs/` |
|---|---|---|
| `dict` | `{}` | `{}` |

Environment variables of the server, e.g. `VLLM_LOGGING_LEVEL: DEBUG` or
`VLLM_USE_FLASHINFER_SAMPLER: 1`. They take precedence over the environment
TunaEvolve runs in (the shell and `.env`), which the server inherits. `true`
and `false` are passed as `1` and `0`, and other values as strings.

They are logged with their values in the server's command, and saved with the
configuration of each launch: never put secrets here, put them in `.env`.
`VLLM_API_KEY` and the variable named by `api_key_env_name` are refused.

### `env_values_to_log`

| Type | Default | In `configs/` |
|---|---|---|
| `list[str]` | `[]` | not set |

The variables of the environment TunaEvolve runs in (the shell and `.env`)
whose values are logged with the server's command, e.g.
`[CUDA_VISIBLE_DEVICES]`. The others are logged by name only, since they may
hold secrets. The variables of `env` are always logged with their values.
The key's variables (`VLLM_API_KEY`, `api_key_env_name`) are refused.

## Logs and start-up

### `log_dir`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| None` | `None` | `${output_dir}/vllm_logs` |

The folder of the server's output, `vllm.out` and `vllm.err`. With training,
each period has its own folder (`vllm_logs/period_<p>/`), named like the
training log folders (`period_<p>` serves the model trained in
`training_logs/period_<p>`). With `null`, the output is discarded, and a
failed start-up can't be diagnosed. Keep it set.

### `default_startup_timeout`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `300` | not set |

How long to wait for the server to be ready, in seconds. Loading a large
model, compiling, and capturing CUDA graphs can take longer, especially the
first time (downloading, filling the compile caches), or on a slow
filesystem. Raise it if the run stops with "vLLM server failed to start in
300s" while `vllm.err` shows normal progress.

## Models that think

Some models (e.g. Qwen3) reason in a `<think>` block before replying.
Without a reasoning parser, that block is part of the reply, where it can
break the parsing of patches. A warning is logged when a reply contains
`<think>`. Two flags of `vllm serve` deal with it:

```yaml
vllm_config:
  extra_args:
    reasoning-parser: qwen3                                # returns the reasoning apart from the reply
    default-chat-template-kwargs: {enable_thinking: false} # or: turns thinking off by default
```

With a reasoning parser, the reasoning is stored with the program, in
`metadata["llm_result"]["thought"]`, and isn't part of the reply.
`enable_thinking` only works with chat templates that read it.

**Recommendation (untested):** turn thinking off for a model that is
trained. DPO trains on the stored replies. With a reasoning parser, they lack
the reasoning the model generated before them. Without one, the reasoning
makes them longer, so they are more often cut off by `max_model_len` or
truncated to the training's `max_length`. Neither effect has been measured.

## Checked at start-up

- `port` must be a port number or `auto`.
- `extra_args` and `env` must be mappings, and may not set the flags and
  variables listed above.
- `api_key_env_name` must be a variable name, and `env_values_to_log` a list
  of names without the key's variables.
- When the server starts: the port must be free, and the server must be
  ready within `default_startup_timeout`.

## See also

- [dpo-training-config.md](../training/dpo-training-config.md): which model
  each period serves.
- [async-client-config.md](../evolution/async-client-config.md): how many
  queries the runner sends at once.
- [troubleshooting.md](../../troubleshooting.md): CUDA and driver problems.
