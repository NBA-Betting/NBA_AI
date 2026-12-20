# Forecast job foundation

Create one `ForecastJobService(private_root, operations)` in the application process. Call `start()` at application startup and `close()` at shutdown. Register `create_forecast_api(service)` explicitly on the Flask app. Use a dedicated local root outside active models and application data; neither service construction nor a read initializes the store. Start only one worker against that root, including during development reloads. This is not a multi-process queue.

An operation registry maps fixed identifiers to `Operation(validate, run)`. A validator accepts a JSON object, rejects unknown keys, checks every input's type and allowed range or values, and returns typed params or raises `ValueError`. It must be deterministic and side-effect-free: accepted inputs are persisted and validated again before execution. Never accept user-supplied file paths or commands. A handler receives `(JobContext, typed_params)`; write artifacts only to `JobContext.root`, and report progress and public log messages through `progress(percent)` and `log(message)`. Handlers are trusted Python code, not sandboxed. Do not log exception text, private paths, secrets, or raw command output in public job logs.

## HTTP

- `POST /api/forecast/jobs`: `application/json` object with `operation` and `params`; maximum body 16 KiB. Returns `202 {"run_id": "…"}` after durable enqueue, without waiting for the handler.
- `GET /api/forecast/jobs`: returns `{"jobs": […]}` with up to 100 recent jobs, newest first.
- `GET /api/forecast/jobs/<run_id>`: returns one snapshot, or `404 {"error": "not_found"}`.

All routes require a loopback connection and a valid loopback Host (`localhost` or a loopback IP). Writes require an explicit same-origin `Origin` matching the canonical scheme, host and port. Keep the server bound to loopback; do not install middleware that rewrites these WSGI fields from forwarded headers. The API does not use `X-Forwarded-*` or `Forwarded` headers and does not authenticate other local processes.

Errors carry a stable `error` code: `unsafe_request` (403), `invalid_job` (400), `body_too_large` (413), `unsupported_media_type` (415), or `unavailable` (503). Responses are not cacheable. Snapshots expose `run_id`, `operation`, `state`, `progress`, `logs`, and nullable `error`; they do not expose params or filesystem paths. Logs keep the last 50 public lines, each truncated to 256 characters.

States are `queued`, `running`, `succeeded`, `failed` (`operation_failed`), and `interrupted` (`worker_interrupted`). Jobs run serially in submission order. Success sets progress to 100. Graceful close waits for the active handler, leaves queued jobs durable, and stops accepting new jobs. Restart resumes queued jobs but marks any previously running jobs interrupted without retrying them. Partial artifacts are preserved for inspection. No cancellation, retention policy, model activation, or automatic artifact promotion is included.
