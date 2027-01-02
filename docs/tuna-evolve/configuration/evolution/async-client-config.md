# `AsyncClientConfig`

Per-model limits on the queries of TunaEvolve's asynchronous LLM client: how
many can run at once, and how often a new one may start.

| | |
|---|---|
| Class | `shinka.llm.AsyncClientConfig` ([`shinka/llm/llm_async.py`](../../../../shinka/llm/llm_async.py)) |
| YAML keys | `evo_config.async_llm_client_config` (the patch models, `llm_models`), `evo_config.novelty_async_llm_client_config` (the novelty models, `novelty_llm_models`) |
| Set in | `configs/evolution/tuna_small_budget.yaml` |
| Read by | `AsyncLLMClient`, created by `TunaEvolutionRunner` |
| Origin | TunaEvolve |

```yaml
evo_config:
  llm_models:
    - "gemini-3-flash-preview"        # entry 0
    - "local-google/gemma-3-12b-it"   # entry 1
  async_llm_client_config:
    _target_: shinka.llm.AsyncClientConfig
    max_parallel_queries: [4, 4]
    min_seconds_between_api_requests: [10, 1]
```

Both lists are matched to the models by position: entry *i* applies to the
*i*-th model of `llm_models` (or of `novelty_llm_models`). Each must have
exactly one entry per model, and neither has a default. When you add or
remove a model, update both lists.

The limits apply per model, and to each client separately: the patch client
and the novelty client keep their own limits, even for a model they share.
The meta-recommendation models don't use this class.

## Parameters

### `max_parallel_queries`

| Type | Default | In `configs/` |
|---|---|---|
| `list[int]` | none (required) | `[4, 4]` |

The most queries to each model that may be in flight at once. A branch that
draws a model whose queries are all taken waits for one to finish. A query
holds its place for the whole request, including its retries (up to 3, one
second apart, on errors).

How to choose it:

- **API models:** the concurrency the provider's rate limits allow. Too high
  and requests fail with rate-limit errors. A failed query uses a patch
  attempt, so errors cost evolution progress, not only time.
- **The local model:** vLLM batches the requests it receives, so a few
  queries at once use the GPU better than one. The server processes at most
  `vllm_config.max_num_seqs` requests at once and queues the others.
- The total in flight is also bounded by `evo_config.max_parallel_jobs`,
  the number of branches generating a patch at once. A value above it has no
  effect for the patch client.

### `min_seconds_between_api_requests`

| Type | Default | In `configs/` |
|---|---|---|
| `list[float]` | none (required) | `[10, 1]` |

The least time between the starts of two requests to each model, in seconds:
at most one request per this many seconds. It spaces out requests, where
`max_parallel_queries` only caps how many run at once.

- **Rate-limited APIs:** a value that keeps the request rate below the
  provider's limit, e.g. `10` for a model with a low requests-per-minute
  quota.
- **The local model:** a low value, e.g. `1`, or less. A high one throttles a
  local server that could answer faster.

Use a positive number: `0` fails at start-up with a `ZeroDivisionError`
from the rate limiter (`aiolimiter`). For no practical limit, use a small
value such as `0.01`.

## Checked at start-up

- `TunaEvolutionRunner` refuses `async_llm_client_config: null`, and
  `novelty_async_llm_client_config: null` when `novelty_llm_models` is set.
- `AsyncLLMClient` refuses a list whose length differs from the number of
  models: "the length of max_parallel_queries should match the number of
  model names provided".

## See also

- [evolution-config.md](./evolution-config.md#llm_models): the models these
  limits apply to.
- [vllm-config.md](../inference/vllm-config.md#max_num_seqs): the local
  server's own limit on concurrent requests.
