"""
rlm/core/repl.py
================
The REPL (Read-Eval-Print Loop) executor.

This is the ENGINE of RLM. It is responsible for:
  1. Maintaining the external environment (document, state)
  2. Running LLM-generated code in a controlled sandbox
  3. Providing the helper functions the LLM can call (split, peek, sub_call, etc.)
  4. Detecting completion (when the LLM calls final())
  5. Catching errors in generated code and handling them

The key concept: we use Python's exec() to run LLM-generated code.
The `namespace` dict is what the LLM can read and write — its "global scope."
"""

import traceback
from typing import Any, Optional, Callable
from dataclasses import dataclass, field

from .types import Document, REPLState, CallResult, ExecutionEvent, EventType
from .base_model import BaseLanguageModel


# ──────────────────────────────────────────────────────────
# The safe execution namespace
# ──────────────────────────────────────────────────────────

class REPLNamespace:
    """
    The controlled environment the LLM-generated code executes in.

    Why not just use globals()? Safety and observability:
    - We control exactly which functions the LLM can call
    - We track every call for debugging
    - We catch and handle errors cleanly

    Think of this as the "stdlib" the LLM has access to.
    """

    def __init__(
        self,
        document: Document,
        question: str,
        sub_call_fn: Callable,      # The recursive invoker (injected from RLMSystem)
        max_chunks: int = 10,       # Safety: prevent splitting into too many pieces
    ):
        self.P = document           # The external document — accessible as 'P' in code
        self.question = question
        self._sub_call_fn = sub_call_fn
        self._max_chunks = max_chunks

        # These track what the LLM does during execution
        self._sub_calls_made: list[CallResult] = []
        self._final_answer: Optional[str] = None
        self._is_complete: bool = False

    # ── Functions the LLM-generated code can call ──

    def split(self, doc: Document, k: int) -> list[Document]:
        """
        Split a document into k roughly equal chunks.

        This is a DETERMINISTIC operation — same input always produces
        same output. The LLM requests a split, but can't influence HOW
        the split happens (no semantic chunking here).

        Safety: cap k to prevent the LLM from splitting into 1000 pieces.
        """
        if k < 1:
            raise ValueError(f"split(P, k): k must be ≥ 1, got {k}")
        k = min(k, self._max_chunks)  # Safety cap

        words = doc.content.split()
        total = len(words)
        chunk_size = max(1, total // k)

        chunks = []
        for i in range(k):
            start = i * chunk_size
            end = start + chunk_size if i < k - 1 else total
            chunk_words = words[start:end]
            chunk = Document(
                content=" ".join(chunk_words),
                name=f"{doc.name}[chunk_{i+1}_of_{k}]"
            )
            chunks.append(chunk)

        print(f"  [SPLIT] {doc.name} → {k} chunks of ~{chunk_size} words each")
        return chunks

    def peek(self, doc: Document, start: int, end: int) -> str:
        """
        Read a slice of the document without consuming the full context window.

        This is the key efficiency primitive: you can inspect 500 words
        to decide if a chunk is relevant, without reading all 30,000 words.
        Cost: near zero (just string slicing).
        """
        result = doc.peek(start, end)
        print(f"  [PEEK] {doc.name}[{start}:{end}] → '{result[:50]}...'")
        return result

    def sub_call(self, doc: Document, question: str) -> str:
        """
        Recursively invoke RLM on a smaller document.

        THIS IS THE RECURSIVE STEP. When the LLM calls sub_call():
        1. A new RLMSystem instance is created for `doc`
        2. It runs its own complete REPL loop
        3. The final answer bubbles back up

        The LLM has no idea it's calling itself recursively.
        It just sees: "give me the answer for this chunk."

        ⚠️  FAILURE MODE: If `doc` is the same size as the parent doc,
        we recurse forever. Standard RLM has no protection against this.
        """
        print(f"  [SUB_CALL] Recursing into: {doc.name} ({len(doc)} words)")
        result = self._sub_call_fn(doc, question)
        self._sub_calls_made.append(result)
        return result.answer

    def merge_answers(self, answers: list[str]) -> str:
        """
        Combine a list of partial answers into one.

        In real RLM, the LLM itself might do this merge (another LLM call).
        Here we do simple concatenation for clarity.
        A smarter version would call the LLM with all answers + question.
        """
        # Filter out empty / "nothing found" answers
        meaningful = [a for a in answers if a and "no " not in a.lower()[:20]]
        if meaningful:
            return "\n".join(f"• {a}" for a in meaningful)
        return "No relevant information found."

    def final(self, answer: str):
        """
        Signal that the RLM has finished and `answer` is the result.

        The REPL loop checks _is_complete each iteration.
        When this is True, the loop exits.

        ⚠️  FAILURE MODE: If the LLM never calls final(), the loop
        runs forever. Standard RLM has no protection against this.
        """
        self._final_answer = str(answer)
        self._is_complete = True
        print(f"  [FINAL] Answer: {answer[:100]}...")

    def build_exec_namespace(self) -> dict:
        """
        Build the dict that exec() will use as the global namespace.

        This is what 'P', 'split', 'sub_call', etc. map to when
        the LLM-generated code runs.
        """
        return {
            # The document
            "P": self.P,
            "question": self.question,

            # Available functions
            "split": self.split,
            "peek": self.peek,
            "sub_call": self.sub_call,
            "merge_answers": self.merge_answers,
            "final": self.final,

            # Python builtins the LLM might use
            "__builtins__": {
                "len": len,
                "range": range,
                "list": list,
                "str": str,
                "int": int,
                "print": print,
                "enumerate": enumerate,
                "zip": zip,
                "max": max,
                "min": min,
            }
        }


# ──────────────────────────────────────────────────────────
# The REPL executor
# ──────────────────────────────────────────────────────────

@dataclass
class REPLExecutor:
    """
    Runs the open-ended LLM-driven REPL loop.

    This is the exact loop from the RLM paper (equation 3):

        while True:
            code  ← M(hist)          # LLM generates code
            (state, out) ← E(state, code)  # REPL executes it
            if state[Final]: break   # Done when LLM says so

    The loop has NO termination guarantee from the system side.
    It relies entirely on the LLM calling final() at some point.
    """
    model: BaseLanguageModel
    max_turns: int = 10          # Safety limit (not in original RLM)
    verbose: bool = True

    def run(
        self,
        state: REPLState,
        namespace: REPLNamespace,
        depth: int = 0
    ) -> tuple[str, list[ExecutionEvent]]:
        """
        Execute the REPL loop for one RLM call.

        Returns: (final_answer, execution_log)
        """
        events: list[ExecutionEvent] = []
        indent = "  " * depth

        print(f"\n{indent}{'='*50}")
        print(f"{indent}RLM REPL starting (depth={depth})")
        print(f"{indent}Document: '{state.document.name}' ({len(state.document)} words)")
        print(f"{indent}Question: '{state.question}'")
        print(f"{indent}{'='*50}")

        exec_namespace = namespace.build_exec_namespace()

        for turn in range(self.max_turns):

            # ── Step 1: Build the context prompt ──
            # This is what enters the LLM's context window.
            # NOTE: the full document is NOT here — only the preview.
            context_prompt = state.context_for_llm(preview_words=80)

            if self.verbose and turn == 0:
                print(f"\n{indent}[Prompt to LLM (first turn, truncated)]")
                print(f"{indent}{context_prompt[:300]}...")

            # ── Step 2: LLM generates code ──
            # This is where the "coding tax" is paid.
            # The LLM must write syntactically correct Python.
            print(f"\n{indent}[Turn {turn+1}] Calling LLM...")
            generated_code = self.model.generate(context_prompt)

            events.append(ExecutionEvent(
                type=EventType.LLM_CALL,
                depth=depth,
                data={"turn": turn, "code": generated_code},
                doc_fragment=state.document.name
            ))

            # ── Step 3: Execute the generated code ──
            print(f"{indent}[Turn {turn+1}] Executing generated code...")
            output, error = self._safe_exec(generated_code, exec_namespace)

            events.append(ExecutionEvent(
                type=EventType.CODE_EXEC if not error else EventType.ERROR,
                depth=depth,
                data={"code": generated_code, "output": output, "error": error},
            ))

            # ── Step 4: Record this turn in history ──
            result_str = output if not error else f"ERROR: {error}"
            state.add_history(generated_code, result_str)

            if error:
                print(f"{indent}[Turn {turn+1}] CODE ERROR: {error}")
                # In real RLM, the error is fed back to the LLM in the next turn
                # so it can try to fix the code. We just continue here.
                continue

            # ── Step 5: Check if LLM called final() ──
            if namespace._is_complete:
                answer = namespace._final_answer
                print(f"\n{indent}[COMPLETE] Answer obtained in {turn+1} turns")
                events.append(ExecutionEvent(
                    type=EventType.COMPLETION,
                    depth=depth,
                    data={"answer": answer, "turns": turn + 1}
                ))
                return answer, events

        # ── Timeout: LLM never called final() ──
        # This is FAILURE MODE #1: non-termination.
        # We hit max_turns as a safety net (not in original RLM).
        print(f"{indent}[TIMEOUT] LLM never called final() in {self.max_turns} turns")
        fallback = namespace._final_answer or "RLM failed: no final answer produced."
        return fallback, events

    def _safe_exec(self, code: str, namespace: dict) -> tuple[str, Optional[str]]:
        """
        Execute generated code, catching all errors.

        Uses Python's exec() — which runs arbitrary code in the given namespace.
        This is powerful but dangerous in production (use a sandbox in real systems).

        Returns: (output_string, error_string_or_None)
        """
        # Strip markdown code blocks if the LLM wrapped its response
        code = code.strip()
        if code.startswith("```python"):
            code = code[9:]
        if code.startswith("```"):
            code = code[3:]
        if code.endswith("```"):
            code = code[:-3]
        code = code.strip()

        try:
            # THIS is where LLM-generated code runs.
            # The namespace contains: P, split, peek, sub_call, merge_answers, final
            exec(code, namespace)
            return "OK", None
        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}"
            return "", error_msg
