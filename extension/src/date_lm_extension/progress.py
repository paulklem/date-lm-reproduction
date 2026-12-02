"""Accurate, lightweight progress state for chunked DATE-LM attribution."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from html import escape
from typing import Any

METHOD_ORDER = ("Grad_Dot", "Grad_Sim", "LESS")
METHOD_LABELS = {
    "Grad_Dot": "Grad-Dot",
    "Grad_Sim": "Grad-Sim",
    "LESS": "LESS",
}


@dataclass(frozen=True)
class AttributionProgressSnapshot:
    overall_percent: float
    completed_pairs: int
    total_pairs: int
    current_method: str | None
    method_completed_candidates: int
    candidate_count: int
    reference_count: int
    result_verified_methods: tuple[str, ...]
    backup_verified_methods: tuple[str, ...]
    selected_methods: tuple[str, ...]
    last_checkpoint: str
    failure: str | None


class AttributionProgress:
    """Track completed candidate-reference pairs for the requested methods.

    A method is initialized as completed only when the caller has already run
    its normal artifact/result verifier. A verified result contributes its
    scoring work immediately, while the overall display remains below 100%
    until the corresponding result is included in a verified attribution ZIP.
    """

    def __init__(
        self,
        *,
        dataset: str,
        seed: int,
        unsafe_percent: int,
        selected_methods: Sequence[str],
        candidate_count: int,
        reference_count: int,
        verified_methods: Iterable[str] = (),
    ) -> None:
        methods = tuple(selected_methods)
        if not methods or len(set(methods)) != len(methods):
            raise ValueError(
                "Progress requires a nonempty, unique selected method list"
            )
        if set(methods) - set(METHOD_ORDER):
            raise ValueError(
                f"Unsupported progress methods: {sorted(set(methods) - set(METHOD_ORDER))}"
            )
        if candidate_count < 1 or reference_count < 1:
            raise ValueError("Candidate and reference counts must be positive")
        verified = set(verified_methods)
        if verified - set(methods):
            raise ValueError("Only selected methods can be initialized as verified")
        self.dataset = str(dataset)
        self.seed = int(seed)
        self.unsafe_percent = int(unsafe_percent)
        self.selected_methods = methods
        self.candidate_count = int(candidate_count)
        self.reference_count = int(reference_count)
        self.completed_candidates = {
            method: self.candidate_count if method in verified else 0
            for method in methods
        }
        self.result_verified = set(verified)
        self.backup_verified: set[str] = set()
        self.current_method: str | None = None
        self.last_checkpoint = "No scoring chunk persisted yet"
        self.failure: str | None = None

    @property
    def total_pairs(self) -> int:
        return len(self.selected_methods) * self.candidate_count * self.reference_count

    def begin_method(self, method: str) -> None:
        self._require_selected(method)
        self.current_method = method

    def record_chunk(self, method: str, event: Mapping[str, Any]) -> None:
        """Record a chunk callback after it was written or validated as reused."""
        self._require_selected(method)
        if int(event.get("total_candidates", -1)) != self.candidate_count:
            raise ValueError(
                "Chunk callback candidate total differs from the selected scoring list"
            )
        completed = int(event.get("completed_candidates", -1))
        if not 0 <= completed <= self.candidate_count:
            raise ValueError("Chunk callback has an invalid completed-candidate count")
        if completed < self.completed_candidates[method]:
            raise ValueError("Chunk progress cannot move backwards")
        if event.get("status") not in {"complete", "computed", "reused"}:
            raise ValueError(
                "Only persisted or integrity-verified reused chunks count as progress"
            )
        self.current_method = method
        self.completed_candidates[method] = completed
        chunk_index = int(event.get("chunk_index", -1))
        self.last_checkpoint = (
            f"{METHOD_LABELS[method]} chunk {chunk_index + 1} "
            f"{event['status']} and verified ({completed}/{self.candidate_count} candidates)"
        )

    def mark_result_verified(self, method: str) -> None:
        self._require_selected(method)
        if self.completed_candidates[method] != self.candidate_count:
            raise RuntimeError(
                "Cannot verify a method result before all candidate chunks complete"
            )
        self.result_verified.add(method)
        self.last_checkpoint = f"{METHOD_LABELS[method]} final scores verified"

    def mark_backup_verified(self, methods: Iterable[str]) -> None:
        verified = set(methods)
        if verified - self.result_verified:
            raise RuntimeError(
                "A backup cannot verify methods whose score results are not verified"
            )
        if verified - set(self.selected_methods):
            raise ValueError("Backup contains an unrequested method")
        self.backup_verified.update(verified)
        if verified:
            labels = ", ".join(
                METHOD_LABELS[method]
                for method in self.selected_methods
                if method in verified
            )
            self.last_checkpoint = f"Attribution ZIP verified for {labels}"

    def mark_failure(self, message: str) -> None:
        self.failure = str(message)
        self.last_checkpoint = "Run stopped; see displayed error and diagnostic log"

    def snapshot(self) -> AttributionProgressSnapshot:
        completed_pairs = sum(self.completed_candidates.values()) * self.reference_count
        raw_percent = 100.0 * completed_pairs / self.total_pairs
        all_finalized = self.result_verified == set(
            self.selected_methods
        ) and self.backup_verified == set(self.selected_methods)
        overall = min(100.0, raw_percent) if all_finalized else min(99.9, raw_percent)
        current_count = (
            self.completed_candidates.get(self.current_method, 0)
            if self.current_method is not None
            else 0
        )
        return AttributionProgressSnapshot(
            overall_percent=overall,
            completed_pairs=completed_pairs,
            total_pairs=self.total_pairs,
            current_method=self.current_method,
            method_completed_candidates=current_count,
            candidate_count=self.candidate_count,
            reference_count=self.reference_count,
            result_verified_methods=tuple(
                m for m in self.selected_methods if m in self.result_verified
            ),
            backup_verified_methods=tuple(
                m for m in self.selected_methods if m in self.backup_verified
            ),
            selected_methods=self.selected_methods,
            last_checkpoint=self.last_checkpoint,
            failure=self.failure,
        )

    def _require_selected(self, method: str) -> None:
        if method not in self.selected_methods:
            raise ValueError(f"Method {method!r} is not selected for this run")


def render_progress_text(
    progress: AttributionProgress, *, finalized: bool = False
) -> str:
    snapshot = progress.snapshot()
    bar_width = 20
    filled = int(snapshot.overall_percent * bar_width / 100)
    bar = "█" * filled + "░" * (bar_width - filled)
    current = snapshot.current_method
    current_text = (
        f"{progress.dataset} | Seed {progress.seed} | {progress.unsafe_percent}% Unsafe"
    )
    if current is None:
        current_text += " | Method pending"
        method_progress = "No method active"
    else:
        current_text += f" | Method: {METHOD_LABELS[current]}"
        method_percent = (
            100.0 * snapshot.method_completed_candidates / snapshot.candidate_count
        )
        method_progress = (
            f"{method_percent:.1f}% — {METHOD_LABELS[current]}: "
            f"{snapshot.method_completed_candidates}/{snapshot.candidate_count} candidates "
            f"× {snapshot.reference_count} references"
        )
    statuses = []
    for method in METHOD_ORDER:
        label = METHOD_LABELS[method]
        if method not in progress.selected_methods:
            status = "not selected"
        elif method in progress.backup_verified:
            status = "✓ backup verified"
        elif method in progress.result_verified:
            status = "✓ scores verified; backup pending"
        elif method == current:
            status = "in progress"
        else:
            status = "pending"
        statuses.append(f"{label}: {status}")
    overall = 100.0 if finalized else snapshot.overall_percent
    if finalized and snapshot.overall_percent != 100.0:
        raise RuntimeError(
            "Cannot display finalized progress until requested outputs and backups verify"
        )
    summary = [
        "DATE-LM Attribution Progress",
        "",
        f"Overall: {overall:5.1f}%  {bar}",
        f"Completed scoring work: {snapshot.completed_pairs:,} / {snapshot.total_pairs:,} candidate-reference pairs",
        f"Methods finalized: {len(snapshot.backup_verified_methods)} / {len(snapshot.selected_methods)} selected",
        "",
        f"Current: {current_text}",
        f"Method progress: {method_progress}",
        "Methods: " + " | ".join(statuses),
        f"Last checkpoint: {snapshot.last_checkpoint}",
    ]
    if snapshot.failure:
        summary.extend(("", f"ERROR: {snapshot.failure}"))
    return "\n".join(summary)


class JupyterProgressDisplay:
    """Update one display handle; never clear the cell's logs or exceptions."""

    def __init__(self) -> None:
        from IPython.display import HTML, display

        self._HTML = HTML
        self._handle = display(HTML(""), display_id=True)

    def update(self, progress: AttributionProgress, *, finalized: bool = False) -> None:
        text = render_progress_text(progress, finalized=finalized)
        html = (
            "<pre style='white-space:pre-wrap;font:13px/1.45 monospace;margin:0'>"
            + escape(text)
            + "</pre>"
        )
        self._handle.update(self._HTML(html))
