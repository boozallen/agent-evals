# Copyright 2026 Booz Allen Hamilton Inc.
# SPDX-License-Identifier: Apache-2.0
"""Wrapper-level tests for ``_RealLangfuseClient`` reads through the v2 Observations API.

Langfuse Cloud and self-hosted Langfuse v4 serve trace data only through
``GET /api/public/v2/observations`` (``client.api.observations.get_many``);
v4 answers the v1 trace API (``client.api.trace.list`` / ``.get``) with 404.
A self-hosted Langfuse v3 is the reverse: it has no v2 Observations API and
serves the v1 trace API. These tests drive the production wrapper against a
stub SDK that serves real ``ObservationsV2Response`` / ``ObservationV2``
instances, so SDK shape drift surfaces here, and pin:

- the listing reads one root observation per trace and maps it to a
  ``TraceRecord`` the way the v1 listing did;
- it follows the response cursor, spends the ``limit`` budget across pages,
  and expresses the selection in the request;
- reading one trace's observations follows the cursor and keeps the v1
  order (oldest first), and an unknown trace raises as the v1 404 did;
- a server that answers the v2 API with 404 is read through the v1 API.

The v1 page loop itself is covered in
``tests/unit/test_langfuse_client_pagination.py``.
"""

from __future__ import annotations

import datetime as dt
import json
from types import SimpleNamespace
from typing import Any

import pytest
from langfuse.api import NotFoundError
from langfuse.api.commons.types.observation_v2 import ObservationV2
from langfuse.api.observations.types.observations_v2meta import ObservationsV2Meta
from langfuse.api.observations.types.observations_v2response import (
    ObservationsV2Response,
)

from agent_evals.adapters.platforms.langfuse_client import (
    TraceRecord,
    _RealLangfuseClient,
)

_START = dt.datetime(2026, 1, 1, 12, 0, 0, tzinfo=dt.UTC)


def _row(
    trace_id: str,
    *,
    obs_id: str | None = None,
    parent: str | None = None,
    root: bool | None = None,
    session_id: str | None = "session-a",
    user_id: str | None = "user-a",
    input: Any = None,
    output: Any = None,
    metadata: Any = None,
    seconds: int = 0,
) -> ObservationV2:
    """A real ``ObservationV2`` row, as the v2 API returns it (I/O as stored strings)."""
    return ObservationV2(
        id=obs_id or f"obs-{trace_id}",
        trace_id=trace_id,
        start_time=_START + dt.timedelta(seconds=seconds),
        project_id="project",
        type="SPAN",
        parent_observation_id=parent,
        is_root_observation=root,
        session_id=session_id,
        user_id=user_id,
        input=input,
        output=output,
        metadata=metadata,
    )


class _StubObservationsApi:
    """Stub for ``client.api.observations``: serves pages by cursor, records every call."""

    def __init__(self, pages: list[list[ObservationV2]]):
        self._pages = pages
        self.calls: list[dict[str, Any]] = []

    def get_many(self, **kwargs: Any) -> ObservationsV2Response:
        self.calls.append(kwargs)
        index = int(kwargs["cursor"] or 0)
        data = self._pages[index] if index < len(self._pages) else []
        cursor = str(index + 1) if index + 1 < len(self._pages) else None
        return ObservationsV2Response(data=data, meta=ObservationsV2Meta(cursor=cursor))


class _V1TraceApiNotServed:
    """Langfuse v4's answer to the v1 trace API."""

    def list(self, **_: Any) -> Any:
        raise NotFoundError(body={"message": "not available in Langfuse v4"})

    def get(self, *_: Any, **__: Any) -> Any:
        raise NotFoundError(body={"message": "not available in Langfuse v4"})


def _client(pages: list[list[ObservationV2]]):
    stub = _StubObservationsApi(pages)
    sdk = SimpleNamespace(
        api=SimpleNamespace(observations=stub, trace=_V1TraceApiNotServed())
    )
    return _RealLangfuseClient(sdk), stub


class TestListTracesV2:
    def test_each_root_observation_becomes_its_traces_record(self):
        client, _ = _client(
            [
                [
                    _row(
                        "t1",
                        input="beta",
                        output=json.dumps({"answer": 42}),
                        metadata={"environment": "prod"},
                    )
                ]
            ]
        )

        assert client.list_traces() == [
            TraceRecord(
                id="t1",
                input="beta",
                output={"answer": 42},
                metadata={"environment": "prod"},
                session_id="session-a",
                user_id="user-a",
            )
        ]

    def test_selection_and_root_rows_are_expressed_in_every_request(self):
        client, stub = _client([[_row("t1")], [_row("t2")]])

        client.list_traces(session_id="session-a", user_id="user-a")

        assert len(stub.calls) == 2
        for call in stub.calls:
            assert "parent_observation_id" not in call
            assert call["user_id"] == "user-a"
            assert call["request_options"] == {
                "additional_query_parameters": {
                    "isRootObservation": "true",
                    "sessionId": "session-a",
                }
            }
            assert {"basic", "io", "metadata"} <= set(call["fields"].split(","))
            assert "from_start_time" not in call
            assert "to_start_time" not in call

    def test_records_past_the_first_page_are_returned(self):
        client, stub = _client([[_row("t1"), _row("t2")], [_row("t3")]])

        assert [r.id for r in client.list_traces()] == ["t1", "t2", "t3"]
        assert [c["cursor"] for c in stub.calls] == [None, "1"]

    def test_limit_is_a_total_budget_across_pages(self):
        client, stub = _client([[_row("t1"), _row("t2")], [_row("t3"), _row("t4")]])

        records = client.list_traces(limit=3, page_size=2)

        assert [r.id for r in records] == ["t1", "t2", "t3"]
        assert [c["limit"] for c in stub.calls] == [2, 1]

    def test_zero_limit_requests_nothing(self):
        client, stub = _client([[_row("t1")]])

        assert client.list_traces(limit=0) == []
        assert stub.calls == []

    def test_rows_outside_the_selection_are_dropped(self):
        """A server that ignored a parameter cannot widen the selection."""
        client, _ = _client(
            [
                [
                    _row("t1"),
                    _row("t2", parent="obs-x"),
                    _row("t3", session_id="session-b"),
                    _row("t4", user_id="user-b"),
                ]
            ]
        )

        records = client.list_traces(session_id="session-a", user_id="user-a")

        assert [r.id for r in records] == ["t1"]

    def test_an_application_root_with_an_upstream_parent_is_listed(self):
        client, _ = _client(
            [
                [
                    _row("t1", parent="upstream-span", root=True),
                    _row("t1", obs_id="child", parent="obs-t1", root=False),
                ]
            ]
        )

        assert [r.id for r in client.list_traces()] == ["t1"]

    def test_a_trace_appears_once(self):
        client, _ = _client([[_row("t1"), _row("t2")], [_row("t1")]])

        assert [r.id for r in client.list_traces()] == ["t1", "t2"]

    def test_metadata_keys_are_expanded(self):
        client, stub = _client([[_row("t1")]])

        client.list_traces(metadata_keys=("expected", "environment", "expected"))

        assert stub.calls[0]["expand_metadata"] == "environment,expected"

    def test_no_metadata_keys_expands_nothing(self):
        client, stub = _client([[_row("t1")]])

        client.list_traces()

        assert stub.calls[0]["expand_metadata"] is None

    def test_stored_io_is_parsed_back_only_when_it_is_json(self):
        client, _ = _client(
            [
                [
                    _row("t1", input='{"q": "x"}', output="plain answer"),
                    _row("t2", input="[1, 2]", output=None),
                ]
            ]
        )

        first, second = client.list_traces()

        assert (first.input, first.output) == ({"q": "x"}, "plain answer")
        assert (second.input, second.output) == ([1, 2], None)


class TestTraceObservationsV2:
    def test_output_is_the_last_started_observations(self):
        # The API lists newest first; the v1 trace API lists oldest first.
        client, stub = _client(
            [
                [
                    _row("t1", obs_id="o3", output="last", seconds=3),
                    _row("t1", obs_id="o2", output="middle", seconds=2),
                ],
                [_row("t1", obs_id="o1", output="first", seconds=1)],
            ]
        )

        assert client.get_trace_output("t1") == "last"
        assert all(call["trace_id"] == "t1" for call in stub.calls)
        assert [c["cursor"] for c in stub.calls] == [None, "1"]

    def test_unknown_trace_raises_as_the_v1_404_did(self):
        client, _ = _client([[]])

        with pytest.raises(LookupError, match="no observations"):
            client.get_trace_output("missing")

    def test_messages_are_collected_oldest_first(self):
        client, _ = _client(
            [
                [
                    _row(
                        "t1",
                        obs_id="o2",
                        output=json.dumps({"messages": [{"role": "assistant"}]}),
                        seconds=2,
                    ),
                    _row(
                        "t1",
                        obs_id="o1",
                        input=json.dumps({"messages": [{"role": "user"}]}),
                        seconds=1,
                    ),
                ]
            ]
        )

        assert client.get_trace_messages("t1") == [
            {"role": "user"},
            {"role": "assistant"},
        ]


class _V2NotServed:
    """A self-hosted Langfuse v3's answer to the v2 Observations API."""

    def __init__(self) -> None:
        self.calls = 0

    def get_many(self, **_: Any) -> Any:
        self.calls += 1
        raise NotFoundError(body={"message": "Not Found"})


class TestV3ServerFallsBackToTheV1TraceApi:
    def _v3_client(self, *, trace: Any) -> tuple[_RealLangfuseClient, _V2NotServed]:
        v2 = _V2NotServed()
        sdk = SimpleNamespace(api=SimpleNamespace(observations=v2, trace=trace))
        return _RealLangfuseClient(sdk), v2

    def test_listing_reads_the_v1_trace_api(self):
        listing = SimpleNamespace(
            data=[SimpleNamespace(id="t1", input="q", output="a", metadata={})],
            meta=SimpleNamespace(total_pages=1),
        )
        client, _ = self._v3_client(trace=SimpleNamespace(list=lambda **_: listing))

        assert [r.id for r in client.list_traces()] == ["t1"]

    def test_the_v2_api_is_asked_once_per_client(self):
        trace = SimpleNamespace(
            get=lambda trace_id: SimpleNamespace(
                observations=[SimpleNamespace(output=f"out-{trace_id}")]
            )
        )
        client, v2 = self._v3_client(trace=trace)

        assert client.get_trace_output("t1") == "out-t1"
        assert client.get_trace_output("t2") == "out-t2"
        assert v2.calls == 1

    def test_a_404_after_the_v2_api_answered_is_raised(self):
        """Only the first read decides the server's API; a later 404 is a real error."""
        stub = _StubObservationsApi([[_row("t1")]])
        sdk = SimpleNamespace(
            api=SimpleNamespace(observations=stub, trace=_V1TraceApiNotServed())
        )
        client = _RealLangfuseClient(sdk)
        client.list_traces()

        def not_found(**_: Any) -> Any:
            raise NotFoundError(body={"message": "Not Found"})

        stub.get_many = not_found

        with pytest.raises(NotFoundError):
            client.list_traces()
