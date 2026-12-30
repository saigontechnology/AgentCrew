# Live-only job events (wire version 1)

Both `agentcrew job` and the Docker CLI accept an optional `--events-file PATH`:

```bash
agentcrew job --agent Engineer \
  --events-file /job-artifacts/events.jsonl \
  --token-usage-file /job-artifacts/usage.json \
  --output-schema schema.json "Analyze the project"
```

This file is a **live observation channel**, not run history or a durable audit
log. Stdout remains the final answer, stderr retains its existing error behavior,
and the usage JSON retains its existing format and completion-time behavior.
Events are never appended to agent history, database records, or application
logs. Omitting the option creates no event artifact, performs no event
serialization or writes, and keeps the delegation progress callback unchanged.
There are no provider-specific event changes.

## File ownership and lifecycle

1. The caller creates a unique, trusted, private temporary directory for each
   invocation. Pass a **nonexistent filename**, not an already-created tempfile.
   The CLI does not create parent directories. Do not put artifacts in an
   untrusted or shared writable directory, or reuse paths across launches.
2. The CLI exclusively creates one UTF-8 regular file with mode `0600` (subject
   to the platform's permission semantics and umask). Exclusive creation rejects
   existing files, directories, FIFOs and final-component symlinks; no existing
   file is truncated. Parent directory ownership and lifetime are the caller's
   responsibility; this is not a filesystem sandbox.
3. Each event is a single JSON object followed by `\n`, flushed immediately.
   JSON strings escape embedded newlines. Flush makes data visible to live
   readers; it is **not** an `fsync` or crash-durability guarantee.
4. The consumer opens the file when it appears, incrementally reads bytes from
   its previous offset, buffers partial UTF-8/JSON lines, and publishes only
   complete newline-terminated records. Avoid rereading the entire file on each
   notification. Event sequence is the ordering authority, not wall-clock time.
5. On return, exception, or cooperative cancellation the CLI closes the writer
   but **never unlinks the file**. The consumer waits for confirmed process
   termination, drains the remaining complete lines, then removes the artifact
   directory. Apply the same lifecycle on success, failure and cancellation.

An event destination resolving to the token-usage destination is rejected before
job setup; choose separate paths. Creation, serialization, write, flush and close
failures otherwise disable event output without turning a successful job into a
failure. Diagnostics contain neither paths, payloads nor exception messages and
use the existing suppressed job logger. The reader must tolerate a missing file,
a stream ending early, or an incomplete final line. Do not infer job success
from file EOF: use the process exit status and final output. Forced termination
(e.g. SIGKILL, default SIGTERM), disk exhaustion, or an I/O failure can prevent a
terminal event. There is no polling, asynchronous disk queue, file rotation or
size cap on the CLI side; local disk latency and space are trade-offs.

## Common envelope

Every event has:

| Field | Type | Meaning |
|---|---|---|
| `v` | integer | Wire version, currently `1` |
| `seq` | integer | Starts at 1; strictly increasing within this invocation |
| `timestamp` | string | UTC ISO-8601 wall time, including `+00:00` |
| `type` | string | One of the event types below |
| `attempt` | integer, when applicable | 1-based outer schema/output attempt; 0 if setup failed before inference |
| `round` | integer, when applicable | 1-based model request within an attempt; resets for the next attempt |

No job ID or task prompt is copied into the envelope. Correlate using the unique
artifact directory. Call IDs have the model's original values. Consumers should
ignore unknown fields/types and reject or explicitly handle unknown versions.

## Event-specific fields

| Type | Additional fields | Semantics |
|---|---|---|
| `job.started` | `agent: string` | File is open, before runtime setup; `job` for the lightweight agent |
| `round.started` | `attempt`, `round` | Beginning of a model request, including empty-response recovery requests |
| `assistant.delta` | `attempt`, `round`, `text: string` | Sanitized visible **incremental** text; bounded lookahead can regroup/delay provider chunks; never cumulative response or thinking |
| `assistant.completed` | `attempt`, `round`, `status: string` | Stream ended/closed after safe pending text is flushed; status is `completed`, `error` or `cancelled`; contains no cumulative text |
| `tool.call` | `attempt`, `round`, `call_id: string`, `name: string`, `input: JSON` | Actual dispatch begins, or a validation/guard rejection is recorded |
| `tool.result` | `attempt`, `round`, `call_id: string`, `name: string`, `status: string`, `result: JSON`, `duration_ms: number` | Outcome; duration uses a monotonic clock and is zero for unexecuted validation/guard rejections |
| `round.completed` | `attempt`, `round`, `status: string` | `completed`, `retry`, `error` or `cancelled`; emitted before the next round starts |
| `job.retry` (request) | `attempt`, `round`, `next_round: integer`, `scope: "request"`, `reason: "empty_response"`, `retry: integer` | Internal empty-response retry, not a new schema attempt |
| `job.retry` (schema) | `attempt`, `next_attempt: integer`, `scope: "schema"`, `reason: string` | `schema_validation` or `empty_response`; only emitted when another attempt will run |
| `job.completed` | `attempt`, `schema_valid: boolean or null` | Existing `run_job()` returned; null when validation was skipped (including `{}`), true/false only after an actual validation outcome |
| `job.failed` | `attempt`, `status: "error" or "cancelled"` | Existing job raised; intentionally no raw exception details |

Tool result statuses:

- `success`: tool returned; this is dispatch success, not a claim that returned
  business data is successful. Existing tool-returned error objects are retained.
- `error`: execution raised; result is a fixed safe message, not `str(exception)`.
- `rejected`: hook refused/cancelled the call; fixed safe result.
- `cancelled`: executing asyncio task was cancelled; cancellation still propagates.
- `validation_error`: input validation rejected the call; redacted validation text.
- `guard_rejected`: tool-loop guard discarded the call; fixed safe result.

Every emitted tool call has one result during normal execution or cooperative
cancellation. Calls waiting in a cancelled scheduler queue have not started and
have no events. Sequential barriers, concurrency bounds, validation-once
semantics, and model-history ordering are unchanged. Parallel result events
appear **as each execution finishes**, potentially out of call order and before
the whole batch returns. History remains in model call order. Only the job's
own loop is observed: nested delegate/internal provider loops are not expanded;
the enclosing delegate tool still has call/result events.

A completed assistant stream need not have text deltas (e.g. tool-only or empty
responses). Rounds rejected by the guard may already have streamed visible text;
those events do not imply that the discarded assistant round entered history.
The current schema retry limit and return/exit semantics are unchanged: exhausted
schema validation can still return the last cleaned response, hence
`schema_valid: false` must not be treated as a validated answer. An empty schema
object (`--output-schema '{}'`) still skips validation as before and reports
`schema_valid: null`; supplying a schema alone does not imply validation ran.

## Text and privacy policy

Tool arguments/results retain their textual JSON structure and full text lengths;
there is no summary, character-count truncation or LLM summarization. Textual
JSON strings are sanitized recursively; formatting is retained if unchanged.
Structured text content blocks are included. Omitted content is replaced with
`[OMITTED: non-text or private content]`; credentials use `[REDACTED]`.

- Reuse the existing tool-summary credential redactor for labeled secrets and
  bearer credentials, with additional structured credential-key protection.
  Recognized token-count/usage fields such as `input_tokens`, `max_tokens`,
  `reasoning_tokens`, `total_tokens`, `total_input_tokens`, `billed_input_tokens`,
  `billed_output_tokens`, `billed_cached_tokens` and `billed_cache_creation_tokens`
  are preserved in tool structures and visible text, not treated as credentials.
  Genuine token/credential fields such as `token`, `access_token` and `api_key`
  remain redacted.
- Omit image/audio/file/resource/blob blocks, bytes, opaque objects, cycles,
  explicit binary/base64 fields, data URIs and long base64-like runs (128+
  characters). A long opaque identifier can conservatively be omitted too.
- Omit whole typed private reasoning/thinking blocks (including nested lists
  and textual JSON) without removing neighboring visible text blocks. Also omit
  thinking/signature fields, provider state, internal metadata, and structured
  `history`/`messages` fields. No private reasoning, encrypted continuation state,
  raw histories or provider metadata are sourced from the model stream.
- Browser arguments use the existing safe metadata allowlist. Browser results,
  nested browser calls, browser-keyed fields, and unknown browser-named plugin
  payloads are omitted, including snapshots, page content, user input, cookies
  and private browser payloads.
- Never serialize raw execution exception objects/messages to this channel.

Data-URI matching requires a standalone `data:` marker and its separating comma.
Ordinary text such as `metadata:ready` and `data:ready` (without a URI comma) is
preserved.

### Assistant chunk-boundary handling

A filter is created locally for each model round, including retries. It retains
at most 256 characters of an unfinished word, candidate data-URI/private-block
header, URL authority, or private-block closing-marker lookahead between chunks,
not the full response or private block. Once a labeled credential/Bearer value,
data-URI payload, URL userinfo or PEM-style private-key block is recognized, its
contents are suppressed incrementally, without first writing fragments and later
attempting to retract them. Benign text continues
to stream during the round; the trailing safe token/header is flushed before
`assistant.completed` on success, error or cooperative cancellation. State is
cleared at closure and never shared with the next tool round, empty-response
retry, schema retry, or another job. Stdout, model history and the existing
progress callback still receive the original output/chunks.

Recognized credential labels use `:` or `=`; standalone Bearer values use a
whitespace separator. Quoted values support escaped quotes. Authorization/Cookie
headers conservatively suppress the rest of their line. Data-URI payloads end
at whitespace, quotes or angle brackets. URL authorities are withheld until `@`
identifies userinfo or a path/query/fragment boundary, delimiter or round closure
resolves an ordinary host. Userinfo is replaced with `[REDACTED]@`; normal URLs,
including numeric ports and bracketed IPv6 hosts, are preserved. An unfinished
colon-bearing authority that is not a numeric host/port or bracketed IPv6 form
is omitted on closure rather than released as a possible password.

Standard `-----BEGIN ...PRIVATE KEY-----` blocks are suppressed through their
`-----END ...PRIVATE KEY-----` marker, even across lines and character-sized
chunks. A recognized unquoted credential label such as `private_key: ` or
`PRIVATE_KEY=` before the opening marker does not end suppression at the first
header space; the existing `[REDACTED]` marker is retained for that labeled value.
Missing closing markers never cause buffered private contents to be flushed on
finish, error or cancellation. Tool input/result text uses the same opening and
closing patterns: an unclosed recognized block is omitted through the end of
that string, not through neighboring text blocks or fields. Safe text before a
block and after a closing marker remains visible. Non-private complete markers,
such as public certificate blocks, remain visible. Oversized ambiguous words, authorities
and headers are explicitly omitted rather than buffered without a bound; an
oversized private-block candidate is suppressed through a recognized end marker
or round closure. Delta boundaries need not match the provider's chunk boundaries.

Redaction remains conservative and heuristic, not arbitrary data-loss prevention:
unlabeled or obfuscated secrets, encoded markers, unusual separators and other
unrecognized forms cannot reliably be identified. An unfinished numeric URL
userinfo value without its `@` is indistinguishable from an ordinary numeric
host/port, so malformed/truncated ambiguous forms are not a DLP guarantee.
Ordinary prose resembling a credential can be over-redacted, as can oversized
ambiguous tokens/URI headers or incomplete private-block candidates.
Treat this private temporary file as sensitive, restrict readers, do not publish
it, and delete it after the final drain. Visible assistant text is still the
assistant's public output, not the thinking stream.

## Example

```jsonl
{"v":1,"seq":1,"timestamp":"2026-12-30T10:00:00+00:00","type":"job.started","agent":"Engineer"}
{"v":1,"seq":2,"timestamp":"2026-12-30T10:00:00.010000+00:00","type":"round.started","attempt":1,"round":1}
{"v":1,"seq":3,"timestamp":"2026-12-30T10:00:00.020000+00:00","type":"assistant.delta","attempt":1,"round":1,"text":"Inspecting the file."}
{"v":1,"seq":4,"timestamp":"2026-12-30T10:00:00.030000+00:00","type":"assistant.completed","attempt":1,"round":1,"status":"completed"}
{"v":1,"seq":5,"timestamp":"2026-12-30T10:00:00.040000+00:00","type":"tool.call","attempt":1,"round":1,"call_id":"t1","name":"read_file","input":{"file_path":"README.md"}}
{"v":1,"seq":6,"timestamp":"2026-12-30T10:00:00.045000+00:00","type":"tool.result","attempt":1,"round":1,"call_id":"t1","name":"read_file","status":"success","result":"# Project\nPython application","duration_ms":5.0}
{"v":1,"seq":7,"timestamp":"2026-12-30T10:00:00.046000+00:00","type":"round.completed","attempt":1,"round":1,"status":"completed"}
{"v":1,"seq":8,"timestamp":"2026-12-30T10:00:00.050000+00:00","type":"round.started","attempt":1,"round":2}
{"v":1,"seq":9,"timestamp":"2026-12-30T10:00:00.060000+00:00","type":"assistant.delta","attempt":1,"round":2,"text":"This is a Python application."}
{"v":1,"seq":10,"timestamp":"2026-12-30T10:00:00.061000+00:00","type":"assistant.completed","attempt":1,"round":2,"status":"completed"}
{"v":1,"seq":11,"timestamp":"2026-12-30T10:00:00.062000+00:00","type":"round.completed","attempt":1,"round":2,"status":"completed"}
{"v":1,"seq":12,"timestamp":"2026-12-30T10:00:00.070000+00:00","type":"job.completed","attempt":1,"schema_valid":null}
```

References: Python [`os.open`](https://docs.python.org/3.12/library/os.html#os.open),
[`io.TextIOWrapper`](https://docs.python.org/3.12/library/io.html#io.TextIOWrapper),
and [`asyncio` cancellation](https://docs.python.org/3.12/library/asyncio-task.html#task-cancellation).
Worker/UI integration and persistent execution-detail storage are not part of
this Python phase; the latter is intentionally not proposed.
