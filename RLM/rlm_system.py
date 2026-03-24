"""
rlm/core/rlm_system.py
======================
The top-level RLMSystem class.

This is the entry point for running RLM on any document.
It wires together:
  - The Document (external storage)
  - The BaseLanguageModel (the oracle M)
  - The REPLNamespace (functions available to generated code)
  - The REPLExecutor (the loop engine)
  - Recursive sub_call handling (the recursion itself)

Call structure for a document too big to fit in K:

    RLMSystem.run(doc, q)
      └── REPLExecutor.run()
            └── [LLM generates: sub_call(chunk1, q), sub_call(chunk2, q)]
                  ├── RLMSystem._sub_call(chunk1, q)   ← recursive
                  │     └── REPLExecutor.run()
                  │           └── [LLM: final("answer for chunk1")]
                  │
                  └── RLMSystem._sub_call(chunk2, q)   ← recursive
                        └── REPLExecutor.run()
                              └── [LLM: final("answer for chunk2")]
"""

import time
from dataclasses import dataclass, field
from typing import Optional

from .types import Document, REPLState, CallResult, ExecutionEvent, EventType
from .base_model import BaseLanguageModel
from .repl import REPLExecutor, REPLNamespace


@dataclass
class RLMResult:
    """The final output of a complete RLM run."""
    answer: str
    total_llm_calls: int
    total_time_seconds: float
    max_depth_reached: int
    events: list[ExecutionEvent] = field(default_factory=list)
    success: bool = True
    error: Optional[str] = None

    def summary(self) -> str:
        return (
            f"Answer: {self.answer}\n"
            f"LLM calls: {self.total_llm_calls}\n"
            f"Time: {self.total_time_seconds:.2f}s\n"
            f"Max recursion depth: {self.max_depth_reached}\n"
            f"Success: {self.success}"
        )


class RLMSystem:
    """
    The complete Recursive Language Model system.

    Core idea (from Zhang et al. 2026):
      The prompt P is treated as an external environment variable.
      The LLM writes code to inspect and decompose P,
      then recursively calls itself on smaller pieces.

    Usage:
        model = MockRLMModel(context_window=500)
        rlm = RLMSystem(model)
        result = rlm.run(document, "Find all penalty clauses")
        print(result.summary())
    """

    def __init__(
        self,
        model: BaseLanguageModel,
        max_depth: int = 5,      # Recursion depth limit (safety net)
        max_turns: int = 8,      # Max REPL turns per call
        verbose: bool = True,
    ):
        self.model     = model
        self.max_depth = max_depth
        self.max_turns = max_turns
        self.verbose   = verbose

        # Counters shared across the entire recursive call tree
        self._total_llm_calls = 0
        self._max_depth_seen  = 0
        self._all_events: list[ExecutionEvent] = []

    def run(self, document: Document, question: str) -> RLMResult:
        """
        Entry point. Runs RLM on a document to answer a question.

        This resets all counters and kicks off the recursive call tree.
        """
        print(f"\n{'#'*60}")
        print(f"# RLM System Starting")
        print(f"# Document: '{document.name}' ({len(document)} words)")
        print(f"# Question: '{question}'")
        print(f"# Context window: {self.model.config.context_window} words")
        print(f"{'#'*60}")

        # Reset shared counters
        self._total_llm_calls = 0
        self._max_depth_seen  = 0
        self._all_events      = []

        start_time = time.time()

        try:
            result = self._recursive_call(document, question, depth=0)
        except Exception as e:
            return RLMResult(
                answer=f"Fatal error: {e}",
                total_llm_calls=self._total_llm_calls,
                total_time_seconds=time.time() - start_time,
                max_depth_reached=self._max_depth_seen,
                events=self._all_events,
                success=False,
                error=str(e)
            )

        elapsed = time.time() - start_time

        print(f"\n{'#'*60}")
        print(f"# RLM Complete")
        print(f"# Total LLM calls: {self._total_llm_calls}")
        print(f"# Total time: {elapsed:.2f}s")
        print(f"# Max depth: {self._max_depth_seen}")
        print(f"{'#'*60}")

        return RLMResult(
            answer=result.answer,
            total_llm_calls=self._total_llm_calls,
            total_time_seconds=elapsed,
            max_depth_reached=self._max_depth_seen,
            events=self._all_events,
            success=result.success,
            error=result.error
        )

    def _recursive_call(
        self,
        document: Document,
        question: str,
        depth: int
    ) -> CallResult:
        """
        One recursive invocation of RLM.

        This is called:
        - Once at depth=0 (the root call from run())
        - Recursively at depth=1,2,... when the LLM calls sub_call()

        Each call:
        1. Creates a fresh REPLState for this document
        2. Creates a REPLNamespace that injects sub_call back into THIS method
        3. Runs the REPL executor loop
        4. Returns the result up the call tree

        The recursion terminates when:
        - The document fits in the context window (LLM answers directly)
        - max_depth is exceeded (safety net)
        """

        # ── Safety: depth limit ──
        # This is a safeguard NOT present in the original RLM.
        # Without it, a misbehaving LLM can cause infinite recursion.
        if depth > self.max_depth:
            print(f"[DEPTH LIMIT] Reached max depth {self.max_depth}, returning empty")
            return CallResult(
                answer="(depth limit reached)",
                depth=depth,
                doc_name=document.name,
                llm_calls=0,
                success=False,
                error=f"Max depth {self.max_depth} exceeded"
            )

        # Track max depth for the summary
        self._max_depth_seen = max(self._max_depth_seen, depth)

        # ── Create fresh state for this invocation ──
        state = REPLState(document=document, question=question)

        # ── Count LLM calls for sub_calls too ──
        calls_before = self.model.total_calls

        # ── Create the namespace (injecting ourselves as the sub_call handler) ──
        # This is the key recursive wiring:
        # When the LLM calls sub_call(chunk, q) in generated code,
        # it ultimately calls self._recursive_call(chunk, q, depth+1)
        namespace = REPLNamespace(
            document=document,
            question=question,
            sub_call_fn=lambda doc, q: self._recursive_call(doc, q, depth + 1),
        )

        # ── Create and run the REPL executor ──
        executor = REPLExecutor(
            model=self.model,
            max_turns=self.max_turns,
            verbose=self.verbose
        )

        answer, events = executor.run(state, namespace, depth=depth)

        # Record all events from this call
        self._all_events.extend(events)

        # Count total LLM calls
        calls_this_invocation = self.model.total_calls - calls_before
        self._total_llm_calls += calls_this_invocation

        return CallResult(
            answer=answer,
            depth=depth,
            doc_name=document.name,
            llm_calls=calls_this_invocation,
            success=True
        )
