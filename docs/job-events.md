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

**This opt-in file contains unredacted visible text.** Tool arguments, tool results,
browser text and assistant output may contain sensitive data. Use a trusted private
per-run directory, restrict readers, never publish or retain the file as a log,
and have the consumer drain and delete it promptly after confirmed termination.
There is no event-redaction toggle. Existing upstream protections are unchanged.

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
| `assistant.delta` | `attempt`, `round`, `text: string` | Each nonempty visible `chunk_text`, unredacted and emitted immediately; never cumulative response or thinking |
| `assistant.completed` | `attempt`, `round`, `status: string` | Stream ended/closed; status is `completed`, `error` or `cancelled`; contains no cumulative text |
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
- `validation_error`: input validation rejected the call; the supplied visible validation text is unchanged.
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

## Unredacted text and structural exclusions

Normal JSON-compatible tool inputs/results retain their string keys, nested
values and full text lengths after JSONL decoding. The event channel performs
**no credential masking, text-pattern matching, truncation, summarization,
browser-name suppression, or parsing/reformatting of JSON-looking strings**. Unicode,
whitespace, quoted JSON, long identifiers and text resembling URLs, keys or data
URIs remain exactly as supplied. Textual resource/content blocks are retained.
A field called `base64`, `binary`, `signature`, `history` or `messages` is not
suppressed merely because of its name. Browser text is included as actually
returned by the tool; this does not grant new browser permissions or undo any
upstream redaction. Already-masked upstream text remains masked.

Every nonempty visible assistant chunk is appended and flushed as its own
`assistant.delta` immediately. There is no word/token carry, content filter,
coalescing, or final buffered-text flush. Concatenating deltas reconstructs the
visible chunk stream, while stdout, model history and delegation progress keep
their original behavior. The thinking stream, signatures and provider continuation
state are not added as event sources. Nested delegate/provider loops remain
outside this job-only observer.

The writer only converts structure for JSON safety and the retained nontext/
internal-data exclusions. Excluded values use the existing marker
`[OMITTED: non-text or private content]`:

- Explicit image/audio/video/blob/base64 attachments, encoded file payloads and
  MIME-tagged binary/media payloads are omitted. Raw bytes, bytearrays and
  memoryviews are omitted. Textual file descriptions and resources are preserved;
  a resource carrying a binary `blob` is not. Strings are opaque text, even if
  they resemble encoded media; the writer does not inspect or decode their
  contents.
- Explicit typed reasoning/thinking blocks are omitted, not neighboring visible
  text blocks. Reserved internal fields `_metadata`, `provider_state`,
  `provider_metadata`, `encrypted_content`, `thinking_content`, `thinking_signature`
  and `reasoning_content` are excluded. Raw protocol history arrays identified
  by standard message `role` plus `content` or `tool_calls` records are excluded.
  An isolated message-shaped tool argument remains ordinary JSON data. Other tool
  text/fields are retained, and strings containing JSON are not parsed
  to look for such records.
- Cyclic references, unsupported objects, non-string-keyed dictionaries and
  non-finite floats are represented by the marker. No arbitrary `repr`, object
  stringification or model dumps are invoked. Tuples become JSON arrays; normal
  string-keyed JSON dictionaries/lists are copied without mutating source data.
- Execution exceptions still produce the existing fixed status messages rather
  than raw exception objects or internals. Ordinary tool-returned error text is
  included as supplied. Event I/O diagnostics remain payload-free.

These structural exclusions are **not a secret scrubber**. The temporary file
must be treated as sensitive, accessible only to trusted readers, and removed
by the consumer after the final drain. No event data is persisted elsewhere and
other channels' privacy, summary, permission and logging behavior is unchanged.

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
