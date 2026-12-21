# Copyright 2026 Booz Allen Hamilton Inc.
# SPDX-License-Identifier: Apache-2.0
"""Langfuse SDK seam: port + production wrapper + domain record.

Module-local artifacts the LangFuse adapter (`langfuse.py`) uses to
talk to the langfuse SDK. Split into its own file as a progressive-
disclosure boundary: an engineer onboarding the adapter can read
`langfuse.py` to understand *what the adapter does*, and click into
this file only when they need to understand *what the adapter needs
from the SDK*.

This is an **adapter-internal seam**, not a hexagonal port. Hexagonal
ports (contracts that core depends on) live in `core/ports/`. Each
platform adapter has its own module-local seam — ports are NOT
unified across Langfuse, MLflow, and Braintrust.

What lives here:

- ``LangfuseClientPort`` — Protocol describing the operations the
  adapter needs from the Langfuse SDK.
- ``_RealLangfuseClient`` — concrete implementation of the port that
  delegates to a real ``langfuse.Langfuse`` instance and absorbs the
  SDK's nested attribute access.
- ``DatasetItemRecord`` — flat dataclass mirroring the four SDK
  dataset-item fields the adapter actually reads.
- ``TraceRecord`` — flat dataclass mirroring the SDK trace-listing
  fields the adapter reads, for the trace-selection path.

Which Langfuse servers it reads from. Reads go through the v2 Observations
API (``GET /api/public/v2/observations``), the read API Langfuse Cloud and
self-hosted Langfuse v4 serve; v4 deployments answer the v1 trace API
(``GET /api/public/traces``) with 404. A server that answers the v2 API with 404 is a
self-hosted Langfuse v3, which serves only the v1 API, and the wrapper then
reads through that instead, for the rest of its life.

What does NOT live here:

- The adapter itself (``LangFusePlatform``) — see ``langfuse.py``.
- The test fake (``FakeLangfuseClient``) — see
  ``tests/helpers/fake_langfuse.py``.
- The ``Evaluation`` and ``ExperimentResult`` SDK types — those are
  re-exported from the langfuse package and used as value types
  that pass through the adapter unwrapped.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Protocol, cast

# Import guard for optional dependency. Mirrors the guard at the top
# of langfuse.py so importing this module produces the same actionable
# error message when the langfuse extra isn't installed.
try:
    from langfuse.api import NotFoundError
    from langfuse.experiment import ExperimentResult, LocalExperimentItem
except ImportError as e:
    raise ImportError(
        "LangFuse adapter requires the langfuse package. "
        "Install it with: uv add 'agent-evals[langfuse]' "
        "or: uv add langfuse"
    ) from e


@dataclass
class DatasetItemRecord:
    """Flat record extracted from a Langfuse dataset item.

    The Langfuse SDK's dataset items expose ``source_trace_id``, ``input``,
    ``expected_output``, and ``metadata`` as object attributes. This
    dataclass mirrors those fields as a flat record so the adapter (and
    test fakes) can construct and consume them without knowing about the
    SDK's underlying types.

    Used by ``LangfuseClientPort.get_dataset_items``.
    """

    source_trace_id: str | None
    input: Any
    expected_output: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TraceRecord:
    """Flat record extracted from a Langfuse trace listing.

    Mirrors the fields of the SDK's ``TraceWithDetails`` that the adapter
    reads when building examples from raw execution history. Frozen
    because the listing is a read-only snapshot: nothing downstream of
    ``list_traces`` has a reason to mutate a record in place, and the
    page loop deduplicates by ``id``, which is only sound if the
    identity of a record cannot change after it is collected.

    Deliberately carries no expected-value field. A Langfuse *dataset
    item* has ``expected_output``; a raw *trace* does not, because
    nothing recorded an answer key at execution time. Adding a field
    here that is always ``None`` would invite the empty-substitute
    behaviour the trace-expected-value contract forbids — the absence
    is the information.

    ``input``, ``output``, and ``metadata`` are ``Any``: a trace's
    payload is arbitrary JSON with no agreed shape, unlike a dataset
    item's. Rendering them is the adapter's concern, not the seam's.

    Used by ``LangfuseClientPort.list_traces``.
    """

    id: str
    input: Any
    output: Any
    metadata: dict[str, Any] = field(default_factory=dict)
    session_id: str | None = None
    user_id: str | None = None


# Sort order requested on every trace-listing page.
#
# Not a caller-facing option. Two guarantees rest on it:
#
# 1. ``limit`` means "the most recent N matching records" rather than an
#    arbitrary slice, which is what makes a bounded export useful for
#    the "score how my agent handled recent traffic" case.
# 2. Pages are addressed positionally (``page=1,2,3...``), so an
#    undefined order lets a record fall *between* two pages and never
#    be returned. The SDK declares ``order_by`` as ``Optional[str] =
#    None`` and documents no fallback, so without this there is no
#    ordering guarantee to rest completeness on. Deduplication by
#    ``id`` catches the duplicate half of an unstable sort; nothing
#    catches the omission half.
#
# Accepted limitation: Langfuse's ``order_by`` is single-field, so there
# is no tiebreak. Records sharing a timestamp can reorder between
# requests, so one straddling a page boundary within a tie group can
# still be missed. ``id.asc`` would be fully deterministic but would
# make ``limit`` an arbitrary-though-stable slice, losing the recency
# semantics that are the point.
_TRACE_ORDER_BY = "timestamp.desc"

# Records requested per listing page when the caller sets no budget.
# Matches the SDK's own default page size.
DEFAULT_TRACE_PAGE_SIZE = 50

# The v2 Observations API returns only the field groups a request names
# (`core` and `basic` by default). A trace listing needs the root row's
# session and user (`basic`), its input and output (`io`) and its metadata;
# reading one trace's observations needs only `io`.
_V2_TRACE_FIELDS = "core,basic,io,metadata"
_V2_OBSERVATION_FIELDS = "core,io"
# The API's largest page, for reading every observation of one trace.
_V2_PAGE_LIMIT = 1000


def _is_logical_root(row: Any) -> bool:
    """Whether a v2 observation roots its trace.

    By the server's ``isRootObservation`` mark, or, without one, by having no parent.
    """
    marked = getattr(row, "is_root_observation", None)
    if marked is not None:
        return bool(marked)
    return getattr(row, "parent_observation_id", None) is None


def _parse_v2_io(raw: Any) -> Any:
    """An observation's input or output as the value it was logged as.

    The v1 trace API returns I/O parsed from JSON; the v2 API returns it as
    the stored string. A string that is JSON is parsed back (a logged dict
    or list), and any other string is the logged text itself.
    """
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except ValueError:
        return raw


class LangfuseClientPort(Protocol):
    """Module-local port describing what ``LangFusePlatform`` needs from Langfuse.

    The port speaks the adapter's domain (returns scalars and dataclasses
    where possible). The concrete ``_RealLangfuseClient`` wrapper absorbs
    SDK quirks: nested attribute traversal (the SDK's
    ``client.api.trace.get(id).observations[-1].output`` chain becomes a
    single ``client.get_trace_output(id)`` call), object-vs-dataclass
    shape conversion, and any module-level state coupling the SDK exposes.

    Each platform adapter has its own port; ports are NOT unified across
    Langfuse, MLflow, and Braintrust.
    """

    def auth_check(self) -> bool:
        """Return True if the Langfuse credentials are valid.

        Production: delegates to ``langfuse.Langfuse.auth_check()``.
        """
        ...

    def run_experiment(
        self,
        *,
        name: str,
        description: str,
        data: list[dict[str, Any]],
        task: Callable[..., Any],
        evaluators: list[Callable[..., Any]],
        metadata: dict[str, Any],
    ) -> ExperimentResult:
        """Run an evaluation experiment, returning the real SDK ``ExperimentResult``.

        ``ExperimentResult`` is intentionally *not* wrapped: it is a value
        type that the adapter's ``_build_examples_from_platform_result``
        consumes via defensive ``getattr`` access. SDK shape drift in this
        return type is supposed to surface in the live integration test
        (`tests/integration/test_langfuse_platform_live.py`), not be hidden
        by the wrapper.
        """
        ...

    def get_dataset_items(self, name: str) -> list[DatasetItemRecord]:
        """Return the dataset's items as flat ``DatasetItemRecord`` instances.

        Production: looks up the dataset via ``client.get_dataset(name)``,
        iterates ``.items``, and extracts ``source_trace_id`` / ``input`` /
        ``expected_output`` / ``metadata`` from each.
        """
        ...

    def list_traces(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        limit: int | None = None,
        page_size: int = DEFAULT_TRACE_PAGE_SIZE,
        metadata_keys: Sequence[str] = (),
    ) -> list[TraceRecord]:
        """Return the complete set of traces matching the given selection.

        Pagination is the implementation's concern, not the caller's. The
        returned list is the *whole* matching set, flattened across
        however many pages the platform needed — a caller cannot
        distinguish a project with 40 matching traces from one with
        4,000, so a first-page-only answer would report absence where
        the record exists.

        Args:
            session_id: Restrict to one session. Expressed to the
                platform as a query parameter, not applied afterwards.
            user_id: Restrict to one user. Also platform-side.
            limit: Total record budget across all pages — NOT a page
                size. This is the opposite of the SDK's own ``limit``,
                which is per-page, so the distinction is load-bearing:
                ``limit=10`` returns the 10 most recent matching records
                and issues one request, rather than fetching a full page
                and discarding most of it.
            page_size: Records requested per page. An efficiency knob
                only; it cannot change which records are returned.
            metadata_keys: Metadata keys the caller reads. The v2 API
                truncates metadata values over 200 characters unless the
                request names their keys, so a key the caller compares or
                reads an expected value from must be named here to arrive
                whole.

        Returns:
            Matching traces as flat ``TraceRecord`` instances, most
            recent first, each appearing exactly once. An empty matching
            set returns ``[]`` rather than raising.

        Production: loops ``client.api.observations.get_many(...)`` over
        the root observation of each trace, following the response cursor
        (on a v3 server, ``client.api.trace.list(...)`` over pages, ordering
        every request explicitly; see ``_TRACE_ORDER_BY``).
        """
        ...

    def get_trace_output(self, trace_id: str) -> Any:
        """Return the last-observation output from the named trace.

        Production: reads the trace's observations
        (``client.api.observations.get_many(trace_id=...)``; on a v3 server
        ``client.api.trace.get(trace_id).observations``) and returns the
        output of the one that started last (or ``None`` if it has none).
        Raises if the trace cannot be found (no observations, a v1 404,
        retention expired, a cross-project ID).
        """
        ...

    def get_trace_messages(self, trace_id: str) -> list[dict[str, Any]] | None:
        """Return the OpenAI-format message sequence from the named trace, or None.

        Used by the reverse path (``_convert_traces``) to populate
        ``TaskResult.context["outputs"]`` so re-evaluation finds
        trajectory where forward-path scorers always read it.

        Production: reads the trace's observations, oldest first, as
        ``get_trace_output`` does, and walks those whose
        ``input``/``output`` carry message arrays
        (langfuse logs LLM observations with ``input.messages`` /
        ``output.messages``). Returns None when no messages can be
        recovered.
        """
        ...


class _RealLangfuseClient(LangfuseClientPort):
    """Production wrapper around the real Langfuse SDK client.

    Implements ``LangfuseClientPort`` by delegating to a real
    ``langfuse.Langfuse`` instance and absorbing the SDK's nested attribute
    access. This is the only place in the adapter family that knows the
    SDK's wire format; the rest of ``LangFusePlatform`` speaks the port.

    Explicitly inherits from ``LangfuseClientPort`` so a method-signature
    drift fails type-check at this class instead of at every call site.
    """

    def __init__(self, sdk_client: Any) -> None:
        # Typed as Any so unit tests can pass duck-typed stubs (e.g.,
        # SimpleNamespace) without ceremonial casts. Production callers
        # always pass langfuse.get_client() → Langfuse. The wrapper
        # itself is the only place that touches the SDK's nested shape;
        # static checking inside this class still works because the
        # method bodies use specific attribute access patterns the
        # wrapper either documents or absorbs.
        self._sdk = sdk_client
        # Which read API this server serves, learned from the first read:
        # True = the v2 Observations API (Langfuse Cloud, self-hosted v4),
        # False = only the v1 trace API (self-hosted v3), None = not yet known.
        self._serves_v2_observations: bool | None = None

    def auth_check(self) -> bool:
        return self._sdk.auth_check()

    def run_experiment(
        self,
        *,
        name: str,
        description: str,
        data: list[dict[str, Any]],
        task: Callable[..., Any],
        evaluators: list[Callable[..., Any]],
        metadata: dict[str, Any],
    ) -> ExperimentResult:
        # The SDK's signature wants list[LocalExperimentItem | DatasetItem]
        # (TypedDicts). At runtime the SDK accepts plain dicts; the dict
        # carries the same shape the TypedDict expects, so this is a safe
        # widening for the call.
        return self._sdk.run_experiment(
            name=name,
            description=description,
            data=cast(list[LocalExperimentItem], data),
            task=task,
            evaluators=evaluators,
            metadata=metadata,
        )

    def get_dataset_items(self, name: str) -> list[DatasetItemRecord]:
        dataset = self._sdk.get_dataset(name)
        return [
            DatasetItemRecord(
                source_trace_id=getattr(item, "source_trace_id", None),
                input=getattr(item, "input", None),
                expected_output=getattr(item, "expected_output", None),
                metadata=getattr(item, "metadata", None) or {},
            )
            for item in dataset.items
        ]

    def list_traces(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        limit: int | None = None,
        page_size: int = DEFAULT_TRACE_PAGE_SIZE,
        metadata_keys: Sequence[str] = (),
    ) -> list[TraceRecord]:
        if self._serves_v2_observations is not False:
            try:
                records = self._list_traces_v2(
                    session_id=session_id,
                    user_id=user_id,
                    limit=limit,
                    page_size=page_size,
                    metadata_keys=metadata_keys,
                )
            except NotFoundError:
                if self._serves_v2_observations:
                    raise
                # A server without the v2 Observations API (self-hosted
                # Langfuse v3) answers it with 404; it still serves the v1
                # trace API, which Langfuse v4 no longer does.
                self._serves_v2_observations = False
            else:
                self._serves_v2_observations = True
                return records
        return self._list_traces_v1(
            session_id=session_id,
            user_id=user_id,
            limit=limit,
            page_size=page_size,
        )

    def _list_traces_v2(
        self,
        *,
        session_id: str | None,
        user_id: str | None,
        limit: int | None,
        page_size: int,
        metadata_keys: Sequence[str],
    ) -> list[TraceRecord]:
        """List traces through ``GET /api/public/v2/observations``.

        One root observation per trace.

        Langfuse v4 has no trace objects to list: a trace's input, output,
        metadata, session and user are its root observation's, so the listing
        asks for logical roots only (``isRootObservation``: a row with no
        ``parentObservationId``, or one the SDK marked as an application root,
        which may keep an upstream parent) and maps each one to the trace it
        roots. Rows come most recent first (the API always sorts by
        ``startTime`` descending, the recency ``limit`` relies on), and the
        cursor in ``meta`` addresses the next page, so the request size can
        shrink to the remaining budget without moving the window.

        The session and the logical-root filter go as query parameters, which
        SDK releases before their keywords arrived don't name. Every row is
        checked again, so a server ignoring a parameter cannot widen the
        selection.
        """
        request_size = page_size if limit is None else min(page_size, limit)
        if request_size <= 0:
            return []

        records: list[TraceRecord] = []
        seen: set[str] = set()
        cursor: str | None = None
        query: dict[str, str] = {"isRootObservation": "true"}
        if session_id is not None:
            query["sessionId"] = session_id
        options = {"additional_query_parameters": query}
        while True:
            response = self._sdk.api.observations.get_many(
                fields=_V2_TRACE_FIELDS,
                expand_metadata=",".join(sorted(set(metadata_keys))) or None,
                limit=request_size
                if limit is None
                else min(request_size, limit - len(records)),
                cursor=cursor,
                user_id=user_id,
                request_options=options,
            )
            batch = list(getattr(response, "data", None) or [])
            for row in batch:
                if not _is_logical_root(row):
                    continue
                if (
                    session_id is not None
                    and getattr(row, "session_id", None) != session_id
                ):
                    continue
                if user_id is not None and getattr(row, "user_id", None) != user_id:
                    continue
                trace_id = getattr(row, "trace_id", None) or ""
                if trace_id in seen:
                    continue
                seen.add(trace_id)
                raw_metadata = getattr(row, "metadata", None)
                records.append(
                    TraceRecord(
                        id=trace_id,
                        input=_parse_v2_io(getattr(row, "input", None)),
                        output=_parse_v2_io(getattr(row, "output", None)),
                        metadata=raw_metadata if isinstance(raw_metadata, dict) else {},
                        session_id=getattr(row, "session_id", None),
                        user_id=getattr(row, "user_id", None),
                    )
                )
                if limit is not None and len(records) >= limit:
                    return records
            cursor = getattr(getattr(response, "meta", None), "cursor", None)
            if not batch or not cursor:
                return records

    def _list_traces_v1(
        self,
        *,
        session_id: str | None,
        user_id: str | None,
        limit: int | None,
        page_size: int,
    ) -> list[TraceRecord]:
        """List traces through the v1 trace API (``GET /api/public/traces``).

        Only self-hosted Langfuse v3 serves it.
        """
        # The per-page request size is computed ONCE and held constant for
        # the whole listing. This looks like a missed optimisation on the
        # final page and is not: the SDK addresses pages positionally, so
        # the server derives the offset as (page - 1) * limit. Shrinking
        # `limit` to the remaining budget mid-loop would move the window
        # under the loop — with page_size=50 and limit=60, a second
        # request of limit=10 reads offset 10, re-reading records already
        # collected and never returning records 50-59. Bounding the total
        # is the accumulator's job; the request size is the SDK's cursor
        # arithmetic and must not vary.
        request_size = page_size if limit is None else min(page_size, limit)
        if request_size <= 0:
            return []

        records: list[TraceRecord] = []
        seen: set[str] = set()
        page = 1
        total_pages: int | None = None

        while True:
            response = self._sdk.api.trace.list(
                page=page,
                limit=request_size,
                session_id=session_id,
                user_id=user_id,
                # Explicit on every request, including the first. See
                # _TRACE_ORDER_BY: positional pagination over an
                # undefined order can drop a record silently.
                order_by=_TRACE_ORDER_BY,
                # `fields` is deliberately omitted. Naming field groups
                # would let a caller (or a future edit) request 'core'
                # only, which returns traces whose input/output/metadata
                # are empty — the conversion would then produce examples
                # with no content and no error. Omitting it returns
                # everything.
            )

            batch = list(getattr(response, "data", None) or [])
            budget_spent = False
            for trace in batch:
                trace_id = getattr(trace, "id", None) or ""
                # Deduplicate by id. A write landing in the project
                # mid-listing shifts records between pages and can
                # deliver the same trace twice; unguarded that becomes a
                # duplicated example, which is a scoring error rather
                # than a cosmetic one.
                if trace_id in seen:
                    continue
                seen.add(trace_id)
                raw_metadata = getattr(trace, "metadata", None)
                records.append(
                    TraceRecord(
                        id=trace_id,
                        input=getattr(trace, "input", None),
                        output=getattr(trace, "output", None),
                        metadata=raw_metadata if isinstance(raw_metadata, dict) else {},
                        session_id=getattr(trace, "session_id", None),
                        user_id=getattr(trace, "user_id", None),
                    )
                )
                if limit is not None and len(records) >= limit:
                    budget_spent = True
                    break

            if budget_spent:
                break

            if total_pages is None:
                meta = getattr(response, "meta", None)
                reported = getattr(meta, "total_pages", None)
                total_pages = reported if isinstance(reported, int) else None

            # `total_pages` gives exact termination. The short-page check
            # is a deliberate second condition rather than redundancy: a
            # project mutating during the listing can make the count
            # stale, and an empty or short page is the only signal left.
            if not batch or len(batch) < request_size:
                break
            if total_pages is not None and page >= total_pages:
                break

            page += 1

        return records

    def _trace_observations(self, trace_id: str) -> list[Any]:
        """Every observation of one trace, in start order (oldest first).

        Raises ``LookupError`` when the trace has none, as the v1 trace
        API raises its 404: the v2 API answers an unknown id with an empty
        list, and the adapter skips a dataset item whose trace is missing
        only when the lookup raises.
        """
        if self._serves_v2_observations is not False:
            try:
                rows = self._trace_observations_v2(trace_id)
            except NotFoundError:
                if self._serves_v2_observations:
                    raise
                # As in `list_traces`: no v2 Observations API, so a v3 server.
                self._serves_v2_observations = False
            else:
                self._serves_v2_observations = True
                if not rows:
                    raise LookupError(
                        f"Langfuse has no observations for trace {trace_id}"
                    )
                return rows
        trace = self._sdk.api.trace.get(trace_id)
        return list(getattr(trace, "observations", None) or [])

    def _trace_observations_v2(self, trace_id: str) -> list[Any]:
        rows: list[Any] = []
        cursor: str | None = None
        while True:
            response = self._sdk.api.observations.get_many(
                fields=_V2_OBSERVATION_FIELDS,
                limit=_V2_PAGE_LIMIT,
                cursor=cursor,
                trace_id=trace_id,
            )
            batch = list(getattr(response, "data", None) or [])
            rows.extend(
                SimpleNamespace(
                    input=_parse_v2_io(getattr(row, "input", None)),
                    output=_parse_v2_io(getattr(row, "output", None)),
                )
                for row in batch
            )
            cursor = getattr(getattr(response, "meta", None), "cursor", None)
            if not batch or not cursor:
                break
        # The API sorts by `startTime` descending; the v1 trace API lists a
        # trace's observations oldest first, which is the order the readers
        # below rely on.
        rows.reverse()
        return rows

    def get_trace_output(self, trace_id: str) -> Any:
        observations = self._trace_observations(trace_id)
        if not observations:
            return None
        return observations[-1].output

    def get_trace_messages(self, trace_id: str) -> list[dict[str, Any]] | None:
        """Walk observations and concatenate any ``messages`` arrays they carry.

        Langfuse logs LLM observations with ``input`` and ``output``
        payloads that carry an OpenAI-shaped ``messages`` list (the
        adapter writes ``messages``/``input``/``output`` consistently
        in forward-path traces). The wrapper returns the concatenated
        sequence in observation order; returns None if nothing usable
        was found.
        """
        observations = self._trace_observations(trace_id)
        collected: list[dict[str, Any]] = []
        for obs in observations:
            for side in ("input", "output"):
                payload = getattr(obs, side, None)
                if isinstance(payload, dict):
                    msgs = payload.get("messages")
                    if isinstance(msgs, list):
                        collected.extend(msgs)
        return collected if collected else None
