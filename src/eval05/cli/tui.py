"""Textual TUI human-escalation queue inspector for Stage 3D review (`eval05 tui`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Footer, Header, Static

from eval05.store.duckdb_store import DuckDbRunStore, EscalationQueueItem


class EscalationTuiApp(App[None]):
    """Interactive terminal viewer for reviewing and overriding Stage 3D escalated cases."""

    TITLE = "eval05 — Stage 3D Human Escalation Queue"
    CSS = """
    Screen {
        layout: vertical;
    }
    #main-split {
        height: 1fr;
    }
    #queue-table {
        width: 2fr;
        border: solid green;
    }
    #detail-panel {
        width: 1fr;
        border: solid cyan;
        padding: 1 2;
    }
    #status-bar {
        height: 3;
        padding: 0 2;
        content-align: left middle;
        background: $boost;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("p", "override_pass", "Mark PASS"),
        Binding("f", "override_fail", "Mark FAIL"),
        Binding("r", "refresh_queue", "Refresh"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(
        self,
        store_path: str | Path,
        *,
        run_id: str | None = None,
    ) -> None:
        super().__init__()
        self._store_path = Path(store_path)
        self._run_id = run_id
        self._items: list[EscalationQueueItem] = []

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("Loading escalation queue...", id="status-bar")
        with Horizontal(id="main-split"):
            yield DataTable[Any](id="queue-table", cursor_type="row")
            with Vertical(id="detail-panel"):
                yield Static("Select a row to inspect escalation details.", id="detail-text")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#queue-table", DataTable)
        table.add_columns(
            "Case ID",
            "Run ID",
            "p_hat",
            "Flips",
            "Pred",
            "Override",
            "Reasons",
        )
        self._load_items()

    def _load_items(self) -> None:
        with DuckDbRunStore(self._store_path) as store:
            self._items = store.get_escalation_queue(run_id=self._run_id)

        table = self.query_one("#queue-table", DataTable)
        table.clear()
        for item in self._items:
            override_str = (
                "PASS"
                if item.human_override is True
                else ("FAIL" if item.human_override is False else "PENDING")
            )
            table.add_row(
                item.case_id,
                item.run_id,
                f"{item.calibrated_probability:.3f}",
                str(item.position_flip_count),
                "PASS" if item.predicted_pass else "FAIL",
                override_str,
                ", ".join(item.reasons),
                key=f"{item.run_id}::{item.case_id}",
            )

        unresolved = sum(1 for x in self._items if x.human_override is None)
        status = self.query_one("#status-bar", Static)
        status.update(
            f"Escalation Queue: {len(self._items)} flagged | {unresolved} pending review "
            "| Keys: [p]=PASS [f]=FAIL [r]=Refresh [q]=Quit",
        )
        if self._items:
            self._update_detail(0)
        else:
            self.query_one("#detail-text", Static).update(
                "No cases currently flagged for human review.",
            )

    def _selected_item(self) -> tuple[int, EscalationQueueItem] | None:
        if not self._items:
            return None
        table = self.query_one("#queue-table", DataTable)
        row_idx = table.cursor_row
        if 0 <= row_idx < len(self._items):
            return row_idx, self._items[row_idx]
        return None

    def _update_detail(self, row_idx: int) -> None:
        if not (0 <= row_idx < len(self._items)):
            return
        item = self._items[row_idx]
        override_str = (
            "PASS"
            if item.human_override is True
            else ("FAIL" if item.human_override is False else "PENDING")
        )
        gold_str = (
            "N/A"
            if item.human_label is None
            else ("PASS" if item.human_label else "FAIL")
        )
        lines = [
            f"Case ID:      {item.case_id}",
            f"Run ID:       {item.run_id}",
            f"Stage:        {item.stage_reached}",
            f"Calibrated p: {item.calibrated_probability:.4f}",
            f"Jury Rate:    {item.raw_jury_pass_rate:.4f}",
            f"Swap Flips:   {item.position_flip_count}",
            f"Model Pred:   {'PASS' if item.predicted_pass else 'FAIL'}",
            f"Gold Label:   {gold_str}",
            f"Override:     {override_str}",
            f"Reasons:      {', '.join(item.reasons) or 'none'}",
            f"Notes:        {item.reviewer_notes or '(none)'}",
        ]
        self.query_one("#detail-text", Static).update("\n".join(lines))

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._update_detail(event.cursor_row)

    def _apply_override(self, decision: bool) -> None:
        sel = self._selected_item()
        if sel is None:
            return
        row_idx, item = sel
        with DuckDbRunStore(self._store_path) as store:
            store.record_human_override(
                item.run_id,
                item.case_id,
                human_override=decision,
                reviewer_notes="Reviewed in eval05 tui",
            )
        self._load_items()
        table = self.query_one("#queue-table", DataTable)
        if row_idx < len(self._items):
            table.move_cursor(row=row_idx)
            self._update_detail(row_idx)

    def action_override_pass(self) -> None:
        """Mark the currently highlighted escalated case as human PASS."""
        self._apply_override(True)

    def action_override_fail(self) -> None:
        """Mark the currently highlighted escalated case as human FAIL."""
        self._apply_override(False)

    def action_refresh_queue(self) -> None:
        """Reload escalation queue from DuckDB."""
        self._load_items()
