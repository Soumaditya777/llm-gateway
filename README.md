# LLM Gateway

A production-inspired, multi-tenant LLM gateway built with **FastAPI (Python 3.12+)**, **PostgreSQL**, **Redis (Lua)**, and **Docker Compose**. It exposes an OpenAI-compatible API, enforces per-team rate limits and monthly token budgets atomically, routes requests across multiple providers/models, fails over safely, and ships with Prometheus metrics, alerts, a provisioned Grafana dashboard, and optional OpenTelemetry tracing.

Repository: [github.com/Soumaditya777/llm-gateway](https://github.com/Soumaditya777/llm-gateway)

---

## Features

### API compatibility
- `POST /v1/chat/completions` — JSON and SSE streaming, OpenAI-compatible request/response shapes and error envelope.
  - Supports `stream: true` and `stream_options.include_usage`.
  - Validates unsupported parameters (`tools`, `functions`, `logprobs`, `n != 1`, etc.) and returns HTTP 400 without charging usage.
- `GET /v1/models` — models visible to the calling team.
- `GET /health`, `GET /health/providers`, `GET /metrics`.
- Admin API (requires `X-Admin-Key`): teams, API keys, rotation/revocation, routing policies, usage summaries, provider diagnostics.
- Interactive OpenAPI docs at `/docs` and `/openapi.json`.

### Tenants, authentication and API keys
- Per-team API keys (`lgw_...`) stored only as SHA-256 hashes with a display prefix; plaintext is shown once at creation/rotation.
- Team isolation for keys, rate limits, budgets, usage and model allow-lists.
- Key lifecycle: issue additional keys, revoke a key, rotate all active keys, suspend/reactivate a team.
- Admin key compared in constant time; admin endpoints return `503 admin_disabled` when no admin key is configured.
- Request IDs are propagated or generated; logs never include API keys or prompt/response bodies.

### Distributed rate limiting
- Dual token bucket per team: **RPM (requests)** and **TPM (tokens)**.
- Implemented as a single atomic Redis Lua script (`rate_limit_acquire.lua`) so concurrent gateway instances cannot overspend capacity.
- Token cost is the request's estimated input + resolved `max_tokens`; unused reservation is refunded atomically after settlement (`rate_limit_reconcile.lua`).
- Atomic rejection: if either bucket is insufficient, neither bucket is charged. Returns HTTP 429 with `Retry-After` and `X-RateLimit-*` headers.

### Monthly token budgets
- Team-configured monthly token budget in PostgreSQL; live state in Redis.
- Per-request flow: `reserve` (atomic Lua) → persist reservation row → inference → `reconcile` (actual usage) or `release` (definite pre-inference failure).
- Idempotent operations by UUID reservation ID; expiry sweep releases abandoned reservations and marks durable rows `expired`.
- Usage source is tracked explicitly: `provider` (both token fields reported by provider), `estimated` (fallback estimation or partial report), or `none` (no tokens charged).
- Durable usage ledger in PostgreSQL (`usage_records`) with best-effort retries; failed writes are appended to a Redis dead-letter list (`usage:deadletter`).

### Providers and routing
- Provider abstraction with normalized request/response/error types and adapters for:
  - **Ollama** (native `/api/chat`, `/api/tags`)
  - **OpenAI-compatible** (`/chat/completions`)
  - **Anthropic Messages** (`/v1/messages`)
  - **Google Gemini** (`generateContent` / `streamGenerateContent`)
- Multiple instances of the same provider type (e.g., `ollama-primary`, `ollama-secondary`) configured from a YAML catalog synced into PostgreSQL at startup and loaded into an in-memory registry.
- Routing strategies: `priority` and `health_aware`; per-team routing policies for an exact logical model or `*` wildcard can override strategy and provider order.
- Health monitor: startup/periodic active checks plus passive success/failure feedback; feeds `health_aware` ordering and `/health/providers`.

### Reliability and failover
- Same-target retries with exponential backoff and full jitter for retryable non-ambiguous failures.
- Fallback across ordered provider/model candidates.
- Distributed Redis circuit breaker per `(provider, provider_model)` with `CLOSED`, `OPEN`, `HALF_OPEN` states and single-probe half-open by default; open candidates are skipped.
- Ambiguous failures (read timeout, connection lost after send, invalid provider response) are **never retried or failed over**, preventing duplicate inference; they are surfaced as 504/502 and charged estimated input tokens.
- Streaming commits after the first meaningful chunk. Failures before commit may retry/fall back; failures after commit emit an SSE error object then `[DONE]` and never restart the stream.
- Request deadlines plus separate mid-stream idle timeout and maximum stream duration.

### Observability
- Prometheus metrics via `/metrics` with bounded labels.
- Grafana datasource and dashboard auto-provisioned from `config/grafana/`.
- Prometheus alert rules in `config/alert_rules.yml`.
- Optional OpenTelemetry tracing (FastAPI, HTTPX, SQLAlchemy instrumentation plus manual spans across routing, budget, rate limiting, circuit breaking, provider calls, and admin operations).
- Structured JSON logs with request ID/team/provider/model context.

### Infrastructure
- `Dockerfile` (non-root, health-checked) and `docker-compose.yml` with PostgreSQL 16, Redis 7, gateway, two Ollama instances with model-pull init jobs, Prometheus, and Grafana.
- Alembic migration for the full schema.

---

## Architecture

```mermaid
flowchart LR
    client[Client / SDK] -->|Authorization: Bearer lgw_...| gw[FastAPI Gateway]

    subgraph Gateway["Gateway process"]
        mw[Request ID + security headers\nstructured access log]
        auth[Auth service\nhash lookup + team status]
        val[Request validation\nmodel catalog + token estimate]
        rl[Rate limiter\nRedis Lua dual bucket]
        budget[Budget service\nreserve / reconcile / release / sweep]
        route[Routing engine\npriority / health_aware / team policy]
        orch[Inference orchestrator\nretries · fallback · deadlines]
        cb[Circuit breaker\nRedis Lua state machine]
        chat[Chat service\nusage settlement + SSE]
        adm[Admin service]
        pv[Provider registry & adapters]
        mw --> auth --> val --> rl --> budget --> route --> orch
        orch --> cb
        orch --> pv
        chat --> budget
        chat --> rl
        adm --> route
    end

    gw --> mw
    pv --> p1[Ollama primary]
    pv --> p2[Ollama secondary]
    pv -.-> hosted[OpenAI / Anthropic / Gemini\noptional]
    rl --> redis[(Redis\nLua scripts)]
    budget --> redis
    cb --> redis
    auth --> pg[(PostgreSQL\nteams · keys · usage · reservations)]
    budget --> pg
    route --> pg
    chat --> pg
    gw -->|/metrics| prom[Prometheus]
    prom --> graf[Grafana]
    prom --> alerts[Alert rules]
```

### Request lifecycle

1. **Auth**: resolve `lgw_` key hash to an active key and active team; unknown/revoked/suspended teams are rejected before consuming capacity.
2. **Validation**: verify logical model exists and is allowed for the team; normalize messages (`developer` → `system`, text content parts); resolve `max_tokens` / `max_completion_tokens` with configured defaults/limits.
3. **Estimate tokens**: heuristic input estimate for budgeting and rate-limit cost.
4. **Rate limit**: acquire the team's request + token bucket atomically in Redis. Denied requests return 429 with headers; no budget reservation is attempted.
5. **Budget reserve**: atomically reserve `estimated_input + max_tokens` from the monthly budget. Budget rejection refunds the rate-limit token bucket and returns 429 `budget_exceeded`.
6. **Persist reservation**: insert `budget_reservations` row (best-effort; reconciliation still works through Redis and settlement retries).
7. **Route**: resolve team routing policy (exact logical model, then `*`, else team settings), order candidates by strategy/priority/health.
8. **Inference**: orchestrator checks circuit breaker, runs retries/fallback under a deadline; streaming commits after first meaningful chunk.
9. **Settle**:
   - Reconcile budget and rate-limit token bucket with actual usage.
   - Write immutable `usage_records` row with status, provider, attempts, fallback trail, usage source and token counts.
   - Record Prometheus metrics, duration histogram, OTel spans.
   - Emit OpenAI response or finish SSE stream (optional usage chunk then `[DONE]`).

---

## Project structure

```text
Gateway/
├── app/
│   ├── api/
│   │   ├── app.py                  # create_app(), exception handlers, middleware, routers
│   │   ├── deps.py                 # container/admin dependencies
│   │   ├── middleware.py           # request ID, access logs, security headers
│   │   └── routes/
│   │       ├── chat.py             # POST /v1/chat/completions (JSON + SSE)
│   │       ├── models.py           # GET /v1/models
│   │       ├── admin.py            # /admin/* endpoints
│   │       ├── health.py           # /health, /health/providers
│   │       └── metrics.py          # GET /metrics
│   ├── core/
│   │   ├── config.py               # pydantic-settings configuration
│   │   ├── errors.py               # GatewayError hierarchy + OpenAI error envelopes
│   │   ├── logging.py              # JSON logging/context
│   │   ├── metrics.py              # Prometheus metrics registry
│   │   ├── security.py             # key generation/hashing, sanitization
│   │   └── tracing.py              # OpenTelemetry setup/instrumentation
│   ├── db/
│   │   ├── base.py                 # SQLAlchemy declarative base
│   │   ├── models.py               # Team, ApiKey, Provider, ModelConfig, RoutingPolicy,
│   │   │                           # BudgetReservation, UsageRecord
│   │   └── session.py              # async engine/session factory
│   ├── providers/
│   │   ├── base.py                 # normalized types, error taxonomy/policies, base HTTP adapter
│   │   ├── registry.py             # DB → runtime provider/model catalog and adapter factory
│   │   ├── ollama.py               # Ollama adapter
│   │   ├── openai.py               # OpenAI-compatible adapter
│   │   ├── anthropic.py            # Anthropic adapter
│   │   └── gemini.py               # Gemini adapter
│   ├── services/
│   │   ├── auth.py                 # API key/admin authentication + TeamContext
│   │   ├── config_sync.py          # YAML catalog validation + PostgreSQL sync
│   │   ├── rate_limiter.py         # Redis dual token bucket wrapper
│   │   ├── budget.py               # Redis monthly budget state machine
│   │   ├── circuit_breaker.py      # Redis circuit breaker wrapper
│   │   ├── health_monitor.py       # active/passive provider health
│   │   ├── routing.py              # candidate planning and policies
│   │   ├── orchestrator.py         # retries, fallback, deadlines, stream commit boundary
│   │   ├── token_estimator.py      # heuristic estimation + provider usage merge
│   │   ├── usage_repository.py     # durable settlement, retries, dead-letter
│   │   ├── chat.py                 # end-to-end completion + SSE generator
│   │   └── admin.py                # team/key/policy/usage/provider admin operations
│   ├── schemas/
│   │   ├── openai.py               # OpenAI request/response schemas
│   │   └── admin.py                # admin request/response schemas
│   ├── lua/
│   │   ├── rate_limit_acquire.lua
│   │   ├── rate_limit_reconcile.lua
│   │   ├── budget_reserve.lua
│   │   ├── budget_reconcile.lua
│   │   ├── budget_release.lua
│   │   ├── circuit_before.lua
│   │   ├── circuit_success.lua
│   │   ├── circuit_failure.lua
│   │   └── circuit_neutral.lua
│   ├── container.py                # composition root + lifecycle + background tasks
│   ├── main.py                     # uvicorn entry point (`app.main:app`)
│   └── cli.py                      # `llm-gateway-admin` operator CLI
├── alembic/                        # migration environment + 0001_initial_schema
├── config/
│   ├── providers.yaml              # local provider catalog (Ollama on 11434/11435)
│   ├── providers.docker.yaml       # Compose provider catalog
│   ├── prometheus.yml              # scrape config
│   ├── alert_rules.yml             # Prometheus alert rules
│   └── grafana/
│       ├── provisioning/datasources/prometheus.yml
│       ├── provisioning/dashboards/dashboards.yml
│       └── dashboards/llm-gateway-dashboard.json
├── tests/                          # integration + adapter contract tests
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .dockerignore
├── pyproject.toml
├── alembic.ini
└── README.md
```

---

## Architecture decisions and reliability policies

### Distributed state in Redis

| Concern | Redis key | Script(s) | Notes |
|---|---|---|---|
| Rate limit | `rl:{team_id}` hash | `rate_limit_acquire.lua`, `rate_limit_reconcile.lua` | Hash-tagged key for Redis Cluster safety; refill by elapsed time; refill cap fixed at configured burst capacity. |
| Monthly budget | `budget:{team_id}:{YYYY-MM}` hash, `budget:{team_id}:resv:{reservation_id}` hash, `budget:{team_id}:expirations` zset | `budget_reserve.lua`, `budget_reconcile.lua`, `budget_release.lua` | Reservation TTL covers deadline + streaming maximum; expiry zset enables atomic sweep. |
| Circuit breaker | `cb:{provider}:{provider_model}` hash | `circuit_before.lua`, `circuit_success.lua`, `circuit_failure.lua`, `circuit_neutral.lua` | Threshold 3 failures, 30s recovery, 1 half-open probe by default; state exposed as bounded gauge. |
| Usage dead-letter | `usage:deadletter` list | — | Appended when durable usage write exhausts retries. |

### Rate limiting semantics
- Bucket capacity = `quota * rate_limit_burst_multiplier`; refill per second = `quota / rate_limit_window_seconds`.
- A request always costs 1 request token and `estimated_input + max_tokens` token tokens (the reservation amount).
- Rate-limit token bucket is reconciled after settlement: success refunds unused maximum or charges overage; definite pre-provider failures refund in full; budget rejection refunds in full.
- Headers: `X-RateLimit-Limit-Requests`, `X-RateLimit-Remaining-Requests`, `X-RateLimit-Limit-Tokens`, `X-RateLimit-Remaining-Tokens`; 429s add `Retry-After` and `X-RateLimit-Reset-Requests`.
- Oversized single requests larger than the bucket capacity are rejected rather than bypassing the limiter.

### Failure classification, retries and charging

| Failure class | Same-target retry | Fallback | Ambiguous? | Budget/usage treatment |
|---|---|---|---|---|
| Connection error / connect timeout | Yes, up to `provider_max_retries` | Yes | No | No charge if all attempts fail before provider work; `usage_source=none`, reservation released |
| HTTP 5xx / 429 | Yes, up to retries (respects provider `Retry-After` in response) | Yes | No | Same as above if terminal |
| Provider auth error / model not found | No | Yes | No | Same as above if terminal |
| Provider 400 / invalid request | No | No | No | No charge, surfaced as HTTP 400 |
| Read timeout / connection lost / invalid response | **No** | **No** | **Yes** | Charge estimated input tokens (`usage_source=estimated`), reconcile reservation; surfaces 504/502 |
| Deadline exceeded before an attempt completes | No | n/a | No | No charge; 504 `deadline_exceeded` |
| SSE failure before first meaningful chunk | Same retry rules as above | Allowed (no client data emitted yet) | Read timeout is still ambiguous | Same rules as above |
| SSE failure after first meaningful chunk | **No** | **No** | Committed | Surface SSE error object (`stream_interrupted`) then `[DONE]`; charge estimated input + partial output (`usage_source=estimated`) |
| Client disconnect after stream commit | No | No | Committed | Charge estimated input + partial output; status `client_disconnected` |
| Provider omits usage | n/a | n/a | n/a | Success still returns 200; tokens estimated; `usage_source=estimated` |

Retry backoff is exponential from `retry_backoff_base_seconds` with full jitter, capped at `retry_backoff_max_seconds`; all attempts share `request_deadline_seconds`.

### Routing
- Default candidate ordering: `priority` strategy sorts by `(provider_priority, model_target_priority, provider_name, provider_model)`; `health_aware` groups healthy (0) → unknown (1) → unhealthy (2) first, then the same deterministic tie-breakers.
- Team policy resolution: exact logical model row → `*` wildcard row → team `routing_strategy` setting. Only enabled policies apply. `provider_order` restricts and prioritizes the named providers (unknown providers rejected on write).
- Open circuit candidates are skipped; if the first candidate is open, the next eligible candidate is tried without a fallback event for the skipped provider.

### Streaming contract
- SSE events are OpenAI-compatible `chat.completion.chunk` objects with the same `id` across the stream.
- Normal sequence: zero or more content delta chunks → finish chunk (`finish_reason`) → optional usage-only chunk (`choices: []`, `usage` present) when `stream_options.include_usage=true` → `data: [DONE]`.
- If the provider finishes without complete usage, the usage chunk and ledger use resolved estimated counts.
- Mid-stream failures after commit emit `data: {"error": {...}}` and then `data: [DONE]`; the stream is never restarted on another provider.

### Usage accounting
- Provider-reported usage is considered complete only when both input and output counts are present. Complete provider usage is recorded as `usage_source=provider`.
- If either field is missing, missing pieces are estimated and the record is marked `usage_source=estimated`; a partially reported field is preserved.
- Every request that acquired a rate-limit slot and budget reservation writes a usage record (including failures), except requests rejected before reservation (auth, validation, rate limit, budget).
- Usage aggregation endpoint reports `provider_reported_tokens` vs `estimated_tokens`, per-model, per-provider, status counts and recent requests (never raw prompts).

### Security and logging
- API keys: 256-bit random (`secrets.token_urlsafe(32)`); fast SHA-256 is appropriate for high-entropy tokens and avoids slow KDF overhead on every request. Only prefix and hash stored.
- Admin endpoints require `X-Admin-Key`; runtime API keys cannot access `/admin/*`.
- Error responses use the OpenAI error envelope: `{"error": {"message", "type", "param", "code"}}`; provider body snippets are sanitized/truncated.
- Access logs include method, path, status, duration, request ID, team/provider/model but never headers, keys or bodies.

---

## Quick start with Docker Compose

Prerequisites: Docker Desktop/Engine with Compose v2, and enough disk/RAM for two tiny Ollama models (`llama3.2:1b` ~1.3 GB and `qwen2.5:0.5b` ~0.4 GB per instance, downloaded once per Ollama volume).

```bash
git clone https://github.com/Soumaditya777/llm-gateway.git
cd llm-gateway

cp .env.example .env
# Set a strong admin key in .env (or export it in your shell; Compose reads it from there):
export ADMIN_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
# Optional: override host ports if 5432/6379/11434/11435/3000/9090 are already in use
# export POSTGRES_PORT=15432

docker compose up --build -d
# First start downloads models in the one-shot ollama-pull-* services; follow progress:
docker compose logs -f ollama-pull-primary ollama-pull-secondary gateway
```

Compose defines:

| Service | Host port | Purpose |
|---|---|---|
| `gateway` | `8080` | FastAPI gateway (`/v1/...`, `/admin/...`, `/metrics`) |
| `postgres` | `5432` | PostgreSQL 16 (`gateway`/`gateway`, DB `llm_gateway`) |
| `redis` | `6379` | Redis 7 (AOF persistence) |
| `ollama-primary` | `11434` | First Ollama instance |
| `ollama-secondary` | `11435` | Second Ollama instance |
| `prometheus` | `9090` | Metrics scraping + alert rules |
| `grafana` | `3000` | Grafana with auto-provisioned Prometheus datasource and dashboard |

The gateway container runs `alembic upgrade head` before starting uvicorn and uses `config/providers.docker.yaml` (mounted read-only from `./config`). Host ports can be changed with `POSTGRES_PORT`, `REDIS_PORT`, `OLLAMA_PRIMARY_PORT`, and `OLLAMA_SECONDARY_PORT` if the defaults conflict with local services.

After startup, create a team inside the gateway container:

```bash
docker compose exec gateway llm-gateway-admin create-team \
  --name acme \
  --budget 500000 \
  --rpm 120 \
  --tpm 200000 \
  --allowed-models llama3.2:1b,qwen2.5:0.5b
```

The command prints a `team_id` and a one-time `api_key` (`lgw_...`). Use it with `curl` below. Grafana is at <http://localhost:3000> (default `admin`/`admin` unless `GRAFANA_ADMIN_PASSWORD` is set), dashboard folder **LLM Gateway** → **LLM Gateway Overview**. Prometheus is at <http://localhost:9090>; alerts appear under `/alerts`.

> Compose interpolation reads variables from your shell or a `.env` in the repository root. The local `.env.example` contains both local-dev and Compose URL comments; the Compose service explicitly overrides database/Redis/provider URLs so local-dev URLs in `.env` do not break the stack.

---

## Local development (without Docker)

1. Start PostgreSQL 16 and Redis locally. Example (Homebrew on macOS):

   ```bash
   export PATH="/opt/homebrew/bin:$PATH"
   # PostgreSQL 16, e.g. via brew services or a local data directory
   initdb -D .local/pgdata -U gateway --auth=trust
   pg_ctl -D .local/pgdata -l .local/postgres.log -o "-p 55432 -k /tmp" start
   createdb -h 127.0.0.1 -p 55432 -U gateway llm_gateway
   createdb -h 127.0.0.1 -p 55432 -U gateway llm_gateway_test
   redis-server --port 6379 --dir .local/redis --appendonly yes --daemonize yes
   ```

2. Run two Ollama servers or point `config/providers.yaml` at your servers:

   ```bash
   OLLAMA_HOST=127.0.0.1:11434 ollama serve &
   OLLAMA_HOST=127.0.0.1:11435 ollama serve &
   OLLAMA_HOST=127.0.0.1:11434 ollama pull llama3.2:1b
   OLLAMA_HOST=127.0.0.1:11434 ollama pull qwen2.5:0.5b
   OLLAMA_HOST=127.0.0.1:11435 ollama pull llama3.2:1b
   OLLAMA_HOST=127.0.0.1:11435 ollama pull qwen2.5:0.5b
   ```

3. Create the virtualenv and install the package:

   ```bash
   python3.12 -m venv .venv
   .venv/bin/pip install --no-cache-dir -e ".[dev]"
   ```

4. Configure `.env` (local defaults in `.env.example` use port `55432` for PostgreSQL and `6379` for Redis):

   ```bash
   cp .env.example .env
   # Edit DATABASE_URL / REDIS_URL if your local ports differ, and set ADMIN_API_KEY.
   .venv/bin/alembic upgrade head
   ```

5. Start the gateway:

   ```bash
   .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8080 --reload
   ```

The app syncs `PROVIDERS_CONFIG_PATH` (`config/providers.yaml`) into PostgreSQL at startup, runs migrations separately as shown, then loads providers from PostgreSQL.

### Operator CLI

After installation, `llm-gateway-admin` is available in `.venv/bin/` (or inside the container). It loads the same `.env` settings:

```bash
llm-gateway-admin generate-admin-key
llm-gateway-admin create-team --name acme --budget 500000 --rpm 120 --tpm 200000 --allowed-models llama3.2:1b
llm-gateway-admin list-teams
llm-gateway-admin issue-key --team-id <team_id> --name ci
llm-gateway-admin rotate-key --team-id <team_id> --name rotated
llm-gateway-admin revoke-key --team-id <team_id> --key-id <key_id>
llm-gateway-admin usage --team-id <team_id> --period 2026-12
llm-gateway-admin providers
llm-gateway-admin sync-providers
```

---

## API usage

Set convenience variables after creating a team:

```bash
export GATEWAY=http://localhost:8080
export ADMIN_KEY="<same ADMIN_API_KEY configured for the gateway>"
export TEAM_KEY="lgw_..."   # returned once by create-team / issue-key
```

### Create a team and API key (admin)

```bash
curl -sS -X POST "$GATEWAY/admin/teams" \
  -H "X-Admin-Key: $ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "acme",
    "monthly_token_budget": 500000,
    "rpm_quota": 120,
    "tpm_quota": 200000,
    "allowed_models": ["llama3.2:1b", "qwen2.5:0.5b"],
    "routing_strategy": "priority"
  }'
```

### List models visible to the team

```bash
curl -sS "$GATEWAY/v1/models" -H "Authorization: Bearer $TEAM_KEY"
```

### Chat completion (non-streaming)

```bash
curl -sS -X POST "$GATEWAY/v1/chat/completions" \
  -H "Authorization: Bearer $TEAM_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3.2:1b",
    "messages": [
      {"role": "system", "content": "Answer concisely."},
      {"role": "user", "content": "Explain circuit breakers in one sentence."}
    ],
    "max_tokens": 64,
    "temperature": 0.2
  }'
```

Response is OpenAI-compatible:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1798055864,
  "model": "llama3.2:1b",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "..."},
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 20, "completion_tokens": 18, "total_tokens": 38}
}
```

### Streaming with usage chunk

```bash
curl -N -sS -X POST "$GATEWAY/v1/chat/completions" \
  -H "Authorization: Bearer $TEAM_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3.2:1b",
    "messages": [{"role": "user", "content": "Count from 1 to 5."}],
    "max_tokens": 64,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

Stream sequence (`text/event-stream`):

```text
data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"content":"1"},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[],"usage":{"prompt_tokens":15,"completion_tokens":9,"total_tokens":24}}

data: [DONE]
```

Mid-stream provider failure after output has started yields an SSE error object followed by `[DONE]` and never restarts inference:

```text
data: {"error":{"message":"The provider stream failed after output was committed; the stream was not restarted.","type":"server_error","param":null,"code":"stream_interrupted"}}

data: [DONE]
```

### Usage and provider diagnostics (admin)

```bash
curl -sS "$GATEWAY/admin/teams/<team_id>/usage?period=2026-12" -H "X-Admin-Key: $ADMIN_KEY"
curl -sS "$GATEWAY/admin/providers" -H "X-Admin-Key: $ADMIN_KEY"
curl -sS "$GATEWAY/health/providers"
curl -sS "$GATEWAY/metrics"
```

### Routing policy example (admin)

Force a team's `llama3.2:1b` traffic to try `ollama-secondary` first:

```bash
curl -sS -X PUT "$GATEWAY/admin/teams/<team_id>/routing-policies/llama3.2:1b" \
  -H "X-Admin-Key: $ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"strategy":"priority","provider_order":["ollama-secondary"],"enabled":true}'
```

Use `*` as the logical model for a team-wide default policy. Delete with `DELETE /admin/teams/{team_id}/routing-policies/{logical_model}`.

### Error envelopes and status codes

All gateway errors use:

```json
{"error": {"message": "...", "type": "invalid_request_error", "param": null, "code": "model_not_found"}}
```

| HTTP | Example `code` | Meaning |
|---|---|---|
| 400 | `invalid_request`, `provider_bad_request` | Validation failure or provider rejected request as invalid (not charged) |
| 401 | `invalid_api_key`, `admin_unauthorized` | Missing/unknown/revoked API key or bad admin key |
| 403 | `model_not_allowed`, `team_suspended` | Team cannot use model or is suspended |
| 404 | `model_not_found`, `not_found` | Unknown logical model / admin resource |
| 409 | `conflict` | Duplicate team name |
| 429 | `rate_limit_exceeded_requests`, `rate_limit_exceeded_tokens`, `rate_limit_exceeded_both`, `budget_exceeded` | Distributed rate limit or monthly budget exhausted |
| 502 | `provider_bad_response` | Provider returned invalid response after request sent (ambiguous; not retried) |
| 503 | `provider_unavailable`, `circuit_open`, `admin_disabled` | All candidates failed/circuit open; admin disabled |
| 504 | `upstream_timeout`, `deadline_exceeded` | Ambiguous provider timeout (not retried) or request deadline exceeded |
| 500 | `internal_error` | Unexpected server error (generic message, no internals) |

Rate-limited responses include `Retry-After` and `X-RateLimit-*` headers. Successful requests include the current remaining `X-RateLimit-*` headers and `X-Request-ID`.

---

## Configuration reference

All settings are environment variables (`.env` supported locally). See `.env.example` for the full list and descriptions. Important groups:

| Setting | Default | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://gateway:gateway@localhost:5432/llm_gateway` | Async SQLAlchemy URL; plain `postgresql://`/`postgres://` are normalized to asyncpg |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL |
| `ADMIN_API_KEY` | empty | Required for `/admin/*`; empty disables admin with 503 |
| `PROVIDERS_CONFIG_PATH` | `config/providers.yaml` | YAML provider/model catalog |
| `SYNC_PROVIDER_CONFIG_ON_STARTUP` | `true` | Sync catalog into PostgreSQL before loading registry |
| `PROVIDER_MAX_RETRIES` | `2` | Same-target retries for retryable failures (total attempts = 1 + retries) |
| `RETRY_BACKOFF_BASE_SECONDS` / `RETRY_BACKOFF_MAX_SECONDS` | `0.2` / `2.0` | Exponential full-jitter backoff bounds |
| `REQUEST_DEADLINE_SECONDS` | `120` | Overall deadline covering attempts, retries, fallback |
| `STREAM_IDLE_TIMEOUT_SECONDS` / `STREAM_MAX_DURATION_SECONDS` | `60` / `300` | Mid-stream idle limit and overall stream limit |
| `CIRCUIT_FAILURE_THRESHOLD` | `3` | Failures before opening breaker |
| `CIRCUIT_RECOVERY_TIMEOUT_SECONDS` | `30` | Time before OPEN → HALF_OPEN probe |
| `CIRCUIT_HALF_OPEN_MAX_CALLS` | `1` | Concurrent half-open probes allowed |
| `HEALTH_CHECK_INTERVAL_SECONDS` | `15` | Periodic provider health check period |
| `STARTUP_HEALTH_CHECK` / `BACKGROUND_TASKS_ENABLED` | `true` / `true` | Can be disabled for tests or single-shot CLI |
| `RATE_LIMIT_WINDOW_SECONDS` / `RATE_LIMIT_BURST_MULTIPLIER` | `60` / `1.0` | Token bucket refill window and capacity multiplier |
| `DEFAULT_MAX_TOKENS` / `MAX_OUTPUT_TOKENS_LIMIT` | `1024` / `8192` | Applied when request omits/passes max tokens |
| `INPUT_BYTES_PER_TOKEN`, `MESSAGE_OVERHEAD_TOKENS`, `TOKEN_ESTIMATE_SAFETY_FACTOR` | `4.0`, `4`, `1.15` | Heuristic input/output token estimation |
| `RESERVATION_TTL_SECONDS` / `RESERVATION_SWEEP_INTERVAL_SECONDS` | `300` / `15` | Reservation expiry floor and sweeper period (streaming/deadline floors applied automatically) |
| `OTEL_TRACING_ENABLED`, `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_TRACES_SAMPLER_RATIO` | `true`, empty, `1.0` | Tracing; empty endpoint keeps spans in-process without exporter |
| `USAGE_WRITE_RETRIES`, `USAGE_WRITE_BACKOFF_SECONDS` | `3`, `0.1` | Durable usage write retry policy before dead-letter |

### Provider catalog (`config/providers.yaml`)

```yaml
providers:
  - name: ollama-primary
    type: ollama
    base_url: http://127.0.0.1:11434
    priority: 10
    connect_timeout_seconds: 5
    read_timeout_seconds: 90
    config:
      keep_alive: 5m
      options:
        num_ctx: 4096

  - name: openai
    type: openai
    base_url: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY
    priority: 30
    enabled: true

  - name: anthropic
    type: anthropic
    base_url: https://api.anthropic.com
    api_key_env: ANTHROPIC_API_KEY
    priority: 40
    config:
      api_version: "2023-06-01"

  - name: gemini
    type: gemini
    base_url: https://generativelanguage.googleapis.com
    api_key_env: GEMINI_API_KEY
    priority: 50
    config:
      api_version: v1beta

models:
  - model_name: llama3.2:1b        # logical model exposed to clients
    provider: ollama-primary
    provider_model: llama3.2:1b    # provider-side model name
    priority: 10                   # lower number = earlier candidate
  - model_name: llama3.2:1b
    provider: ollama-secondary
    provider_model: llama3.2:1b
    priority: 10
```

- `api_key_env` names an environment variable holding the provider secret; secrets are never written to the catalog or database.
- `enabled: false` keeps a provider in the catalog but excludes it from routing.
- To add another provider type: implement an adapter subclassing `BaseHTTPProvider` in `app/providers/`, add it to `ADAPTERS` in `app/providers/registry.py`, then reference the new `type` in YAML.
- Restart the gateway (or run `llm-gateway-admin sync-providers`) after catalog edits. Removing a provider/model from the catalog removes it from PostgreSQL and active routes on the next sync.
- `.env.example` also lists optional hosted provider env vars; `config/providers.docker.yaml` includes disabled OpenAI/Anthropic/Gemini entries ready to enable.

---

## Observability

### Required Prometheus metrics

| Metric | Type | Labels |
|---|---|---|
| `llm_gateway_requests_total` | Counter | `team_id`, `model`, `provider`, `status`, `streaming` |
| `llm_gateway_request_duration_seconds` | Histogram | `team_id`, `provider`, `model`, `streaming` |
| `llm_gateway_input_tokens_total` | Counter | `team_id`, `provider`, `model` |
| `llm_gateway_output_tokens_total` | Counter | `team_id`, `provider`, `model` |
| `llm_gateway_budget_remaining` | Gauge | `team_id` |
| `llm_gateway_rate_limit_exceeded_total` | Counter | `team_id`, `scope` |
| `llm_gateway_provider_errors_total` | Counter | `provider`, `model`, `error_type`, `retryable` |
| `llm_gateway_fallback_total` | Counter | `from_provider`, `to_provider`, `reason` |
| `llm_gateway_circuit_breaker_state` | Gauge | `provider`, `model` (0=closed, 1=half_open, 2=open) |

Additional metrics: `llm_gateway_budget_utilization`, `llm_gateway_budget_reserved`, `llm_gateway_budget_exceeded_total`, `llm_gateway_provider_retries_total`, `llm_gateway_fallback_exhausted_total`, `llm_gateway_provider_health`.

Bounded-label rules:
- `team_id` only contains configured team IDs or `anonymous`.
- `model` on request/token metrics is a validated logical model or `unknown`; on provider/error/circuit metrics it is the configured provider-side model.
- `provider` is a configured provider name or `none`.
- `error_type`, `reason`, `scope`, `status` come from closed taxonomies.

### Grafana dashboard and alerts
- `config/grafana/provisioning/datasources/prometheus.yml` provisions Prometheus (`uid: prometheus`).
- `config/grafana/provisioning/dashboards/dashboards.yml` loads `/var/lib/grafana/dashboards`.
- `config/grafana/dashboards/llm-gateway-dashboard.json` provides the **LLM Gateway Overview** dashboard: request rate by status/provider, non-success rate, p50/p95/p99 latency, input/output token throughput, budget remaining and utilization, rate-limit rejections, provider errors, fallback/retry rates, circuit breaker state, provider health, **Team** and **Provider** template variables.
- `config/alert_rules.yml` defines alerts for open circuit breakers, elevated provider errors, exhausted fallbacks, budget >90% utilization and sustained rate limiting.

### Tracing
- Set `OTEL_TRACING_ENABLED=true` (default) and optionally `OTEL_EXPORTER_OTLP_ENDPOINT` (HTTP OTLP collector endpoint; `/v1/traces` is appended if missing). With no endpoint, spans stay in-process.
- Manual spans: `chat.completion`, `chat.completion.stream`, `routing.plan`, `budget.reserve/reconcile/release`, `redis.rate_limit.acquire/reconcile`, `circuit_breaker.before_attempt`, `circuit_breaker.record_failure`, `provider.chat`, `provider.stream.open`, `admin.providers`, plus FastAPI/HTTPX/SQLAlchemy auto-instrumentation when enabled. Attributes include team/model/provider/attempt/circuit state and never prompt text.

---

## Testing

Tests require a real PostgreSQL test database and a real Redis database for the integration behavior (Lua atomicity, budgets, circuit breakers). They do **not** require Ollama: provider adapters are replaced with deterministic mocks in integration tests, and HTTP adapter contracts are tested via `httpx.MockTransport`.

### Prerequisites
- PostgreSQL test DB, default: `postgresql+asyncpg://gateway@127.0.0.1:55432/llm_gateway_test`
- Redis DB for tests, default: `redis://127.0.0.1:6379/15`
- Override with `TEST_DATABASE_URL` / `TEST_REDIS_URL` if needed.

The test fixtures:
1. Run `alembic upgrade head` against the test database once per test session.
2. Truncate application tables before/after each test.
3. `FLUSHDB` the configured Redis test DB before/after each test. **Use a dedicated Redis DB**, never a shared DB.

```bash
export PATH="/opt/homebrew/bin:$PATH"
# Ensure PostgreSQL and Redis are running and the test DB exists.
.venv/bin/pytest -q
.venv/bin/pytest -q --cov=app --cov-report=term-missing   # optional coverage
.venv/bin/ruff check app tests
.venv/bin/mypy app
```

Current suite: **78 tests passing**, `ruff check app tests` clean, `mypy app` clean (50 source files). When PostgreSQL runs in Compose on a non-default host port, point tests at it with `TEST_DATABASE_URL=postgresql+asyncpg://gateway:gateway@127.0.0.1:<POSTGRES_PORT>/llm_gateway_test` and create `llm_gateway_test` once (`docker compose exec postgres createdb -U gateway llm_gateway_test`).

Test modules cover:
- `tests/test_auth_and_validation.py`: auth failures, key hashing/rotation/revocation, team suspension, admin auth, allowed models, OpenAI validation errors, team isolation.
- `tests/test_chat_completions.py`: non-streaming success, retries with same target, fallback, connect errors, auth errors, exhausted providers, budget release, ambiguous timeout charging, invalid response, provider 400, team routing policies, health-aware routing, streaming usage chunk, missing usage estimation, pre-commit streaming fallback, mid-stream failure no-restart, idle timeout, client disconnect.
- `tests/test_rate_limiting.py`: atomic concurrent Lua acquisition, reconciliation refund/overage, HTTP 429 headers/metrics, RPM/TPM limits, concurrent requests, budget rejection refund.
- `tests/test_budgets.py`: budget exhaustion metrics, estimated/partial usage, ambiguous timeout reconciliation, concurrent budget protection, idempotent reserve/reconcile/release, sweeper expiry, dead-letter persistence.
- `tests/test_circuit_breaker_and_routing.py`: state machine (closed/open/half-open/success/failure/neutral), metrics, failed request opening, all-open response, recovery probe, mid-stream breaker accounting.
- `tests/test_admin_api.py`: team CRUD/duplicate, API key scoping, routing policy CRUD/validation, usage validation/empty period, provider diagnostics.
- `tests/test_observability.py`: health endpoints, metrics exposition, bounded labels, security headers/request ID, manual tracing spans.
- `tests/test_provider_adapters.py`: request payloads, auth headers, response/usage mapping, streaming event parsing, HTTP error mapping for Ollama, OpenAI, Anthropic and Gemini.

---

## Verification status and known limitations

Verified locally on macOS (Python 3.13, Docker Desktop, PostgreSQL 16, Redis 7):

- **Tests and static checks:** `pytest -q` → 78 passed; `ruff check app tests` clean; `mypy app` clean across 50 source files.
- **Full Compose stack:** PostgreSQL, Redis, gateway, both Ollama instances (models pulled), Prometheus and Grafana built and ran healthy. `POST /v1/chat/completions` was exercised against live Ollama for both JSON and SSE (`stream_options.include_usage`), and usage was recorded as provider-reported.
- **Live failover:** stopping `ollama-primary` still returned HTTP 200 for `qwen2.5:0.5b` via `ollama-secondary`; `/metrics` showed provider connection errors, fallback transitions and an OPEN breaker for the failed provider/model. The primary restarted and the breaker recovers after its timeout.
- **Observability:** `/metrics` exposed all required series, the Prometheus `llm-gateway` target scraped successfully, and the `LLM Gateway Overview` Grafana dashboard was provisioned with live panels.

Not exercised / known limitations:

1. **Hosted provider live calls**: OpenAI, Anthropic and Gemini adapters are covered by mock HTTP contract tests only; they were not called against real vendor APIs (no API keys). Check provider-specific quirks/rate limits before production use.
2. **Token estimation is heuristic**: input/output estimates use UTF-8 byte length (default 4 bytes/token), message overhead and a safety factor, not a model tokenizer. Reservations are deliberately conservative/reconciled; provider-reported usage is preferred whenever complete. Estimated counts may differ from true tokenization.
3. **Streaming semantics**: once any meaningful chunk is emitted, failures cannot be retried/restarted; the client receives an SSE error and partial output is charged. There is no token-level resume or idempotency cache for upstream calls.
4. **Budget/usage edge cases**: settlement is best-effort with retry/dead-letter; if PostgreSQL is unavailable for a prolonged period, Redis budget state remains authoritative until rows can be backfilled from the dead-letter list (no automatic replay worker is included). Reservation rows are audit records; expiration sweeps are periodic and depend on Redis expiry zset correctness.
5. **Redis availability**: rate limiting, budget reservations, circuit breakers and health state depend on Redis; there is no fail-open mode. A Redis outage causes requests to fail rather than bypass limits (intentional for budget safety).
6. **Single-region/shared dependencies**: scripts use hash-tagged keys for Redis Cluster compatibility, but multi-region Redis/PostgreSQL failover, leader election for background loops, and migration concurrency controls for multiple gateway replicas are out of scope.
7. **Admin key rotation**: `ADMIN_API_KEY` is read at process start; rotate via environment/secret manager and restart. Runtime team keys can be rotated live through `/admin/teams/{id}/rotate-key`.
8. **Migrations**: one initial Alembic migration is included and applied automatically by Compose; in multi-replica production deployments run migrations as a separate job.
9. **Tool clients**: CLI `llm-gateway-admin` expects to run with the project environment and database/Redis reachable; `providers` loads the provider registry from PostgreSQL and therefore requires the catalog to be synced or the gateway/CLI `sync-providers` to have run.

---

## License / notes

This is a reference implementation intended for demonstration and production-inspired extension. Review the security, token estimation, provider terms and capacity limits before exposing it to untrusted production traffic.
