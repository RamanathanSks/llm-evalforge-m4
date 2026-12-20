"""OpenTelemetry-aligned TraceSpan capture for multi-step RAG and agent evaluation runs."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from uuid import uuid4

from opentelemetry import trace as otel_trace

from eval05.core.models import SpanKind, TraceSpan


class SpanRecorder:
    """Captures hierarchical OTel-aligned TraceSpan nodes during evaluation execution."""

    def __init__(self, trace_id: str | None = None) -> None:
        self._trace_id = trace_id or uuid4().hex
        self._spans: list[TraceSpan] = []
        self._stack: list[str] = []
        self._t0 = time.perf_counter()
        self._tracer = otel_trace.get_tracer("eval05.runner")

    @property
    def trace_id(self) -> str:
        return self._trace_id

    def spans(self) -> tuple[TraceSpan, ...]:
        """Return immutable tuple of all recorded TraceSpans."""
        return tuple(self._spans)

    def _now_ms(self) -> int:
        return int((time.perf_counter() - self._t0) * 1000.0)

    def record_span(
        self,
        *,
        kind: SpanKind,
        name: str,
        start_ms: int,
        end_ms: int,
        parent_span_id: str | None = None,
        attributes: dict[str, Any] | None = None,
        retrieved_chunks: tuple[str, ...] = (),
        output_text: str = "",
        span_id: str | None = None,
    ) -> TraceSpan:
        """Append a completed TraceSpan explicitly."""
        resolved_parent = parent_span_id or (self._stack[-1] if self._stack else None)
        span = TraceSpan(
            trace_id=self._trace_id,
            span_id=span_id or uuid4().hex[:16],
            parent_span_id=resolved_parent,
            kind=kind,
            name=name,
            start_ms=start_ms,
            end_ms=max(start_ms, end_ms),
            attributes=dict(attributes or {}),
            retrieved_chunks=retrieved_chunks,
            output_text=output_text,
        )
        self._spans.append(span)
        return span

    @contextmanager
    def span(
        self,
        kind: SpanKind,
        name: str,
        *,
        attributes: dict[str, Any] | None = None,
        retrieved_chunks: tuple[str, ...] = (),
    ) -> Iterator[dict[str, Any]]:
        """Context manager emitting an OTel span and recording an immutable TraceSpan."""
        sid = uuid4().hex[:16]
        parent = self._stack[-1] if self._stack else None
        start_ms = self._now_ms()
        mutable_bag: dict[str, Any] = {
            "attributes": dict(attributes or {}),
            "output_text": "",
            "retrieved_chunks": retrieved_chunks,
        }
        self._stack.append(sid)
        try:
            with self._tracer.start_as_current_span(name) as otel_span:
                otel_span.set_attribute("eval05.span_kind", kind.value)
                otel_span.set_attribute("eval05.trace_id", self._trace_id)
                yield mutable_bag
        finally:
            self._stack.pop()
            end_ms = self._now_ms()
            self.record_span(
                span_id=sid,
                parent_span_id=parent,
                kind=kind,
                name=name,
                start_ms=start_ms,
                end_ms=end_ms,
                attributes=mutable_bag["attributes"],
                retrieved_chunks=tuple(mutable_bag["retrieved_chunks"]),
                output_text=str(mutable_bag["output_text"]),
            )
