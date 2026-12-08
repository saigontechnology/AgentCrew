# Lifecycle-aware explicit memory selection

Ordinary memory discovery remains active-only and excludes the current session.
The SQLite backend additionally supports selecting a historical source by its
canonical `memory_ids` value. IDs select evidence; they do not grant authorization.

```json
{
  "query": "fictional project decisions",
  "memory_ids": ["source-canonical-id"],
  "detail": "full"
}
```

An eligible superseded source returns its **original stored document, original
Memory ID, and source citation**. It is not silently redirected to a consolidated
record. Summary remains a preview; evidence adds scoped resources and traces;
only full returns the original `Record` for detailed reconstruction.

## Lifecycle metadata

The existing formatted-text response includes a `Selection` JSON object. For a
source superseded by a current-session record, it looks like this:

```json
{
  "availability": "available",
  "lifecycle": "superseded",
  "superseded_by": "replacement-canonical-id",
  "superseded_by_current_session": true,
  "replacement_content_availability": "current_session_excluded",
  "consolidated_memory_id": "replacement-canonical-id",
  "consolidated_memory_current_session": true,
  "consolidated_record_availability": "current_session_excluded"
}
```

The response explicitly warns that this is superseded historical evidence,
that its facts may no longer be current, and that a current-session replacement's
content was not returned. Use the current conversation for that context.

`superseded_by` is the **immediate** replacement's actual canonical ID, never the
text `current session`. `consolidated_memory_id` is the **final active** record.
For multi-hop consolidation their session flags and availability are independent.
No replacement document is automatically hydrated. A noncurrent replacement has
`not_requested` content availability and can be separately selected if eligible.

## Scope and unavailability

Every requested distinct ID receives a result in request order:

| Availability | Meaning |
| --- | --- |
| `available` | Source is eligible for the requested detail mode. |
| `current_session_excluded` | Requested source belongs to the current session; its content is excluded. |
| `source_scope_excluded` | Source fails the request's date or validity restrictions. |
| `unavailable` | Missing, deleted, unauthorized, or unsafe/unresolvable family; these cases are deliberately indistinguishable. |
| `limit_exceeded` | ID falls beyond the request's result limit; retry a smaller selection. |

No unavailable result is evidence that a memory does not exist. Such results
contain no protected successor metadata, record, excerpt, resource, or trace.
Cross-agent, broken, cyclic, conflicting, or deleted families fail closed. A
surviving historical copy cannot be used to revive a forgotten/deleted family.
Current-session source content remains excluded even when its ID is explicit.

SQLite validates the bounded same-agent family and reads selected source content,
resources, and traces within one read-only snapshot. Query expansion, lexical
coverage, document deduplication, and LLM reranking cannot suppress an authorized
explicit selection. This does not weaken ordinary search eligibility or ranking.

Selected trace output is marked `scope: selected_source_only` and contains only
the requested source's own episodes, not its replacement's or other family
members' summaries. This prevents a historical-source request from indirectly
hydrating current-session replacement content. The internal family trace API
retains its existing behavior for its other callers.

## Compatibility and validation

This atomic lifecycle-aware capability is implemented by SQLite. The optional
base-service hook returns no capability for Chroma/legacy services, preserving
their existing retrieval path; it does not claim transactional historical
selection support on those backends. No schema migration, consolidation policy
change, new flag, or production data rewrite is required.

Offline regression coverage lives in
`verification/memory/test_lifecycle_selection.py`. It uses fictional temporary
databases, disables memory workers, and blocks outbound socket/DNS calls. It
covers discovery/consolidation/hydration, multi-hop lifecycle notices, original
identity/content, current-session exclusion, date/validity filters, per-ID
availability, malformed/deleted/forgotten families, trace isolation, concurrent
snapshot consistency, and Chroma active-lookup compatibility.
