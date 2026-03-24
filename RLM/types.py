"""
rlm/core/types.py
=================
Defines the fundamental data types that flow through the entire RLM system.

Why have explicit types?
  - Makes the system self-documenting
  - Forces you to think about what data crosses each boundary
  - Easier to debug: you can inspect any REPLState at any point
"""

from dataclasses import dataclass, field
from typing import Any, Optional
from enum import Enum


# ─────────────────────────────────────────────
# The document: what RLM is designed to handle
# ─────────────────────────────────────────────

@dataclass
class Document:
    """
    Represents the external prompt — stored OUTSIDE the LLM's context window.

    This is the core RLM insight: instead of passing the whole document
    into the LLM, we keep it here and let the LLM "peek" at slices.

    Think of it as the filing cabinet next to the analyst's desk.
    The analyst (LLM) can open any drawer but can only read a few pages at a time.
    """
    content: str          # The full text (could be 100K+ tokens)
    name: str = "doc"     # Human-readable identifier for logging

    def __len__(self) -> int:
        # We approximate tokens as words for simplicity.
        # In production: use tiktoken.encode(self.content)
        return len(self.content.split())

    def peek(self, start: int, end: int) -> str:
        """
        Extract a substring by word index (simulating token slicing).
        This is the key primitive: zero-cost inspection without full reads.
        """
        words = self.content.split()
        return " ".join(words[start:end])

    def slice(self, start: int, end: int) -> "Document":
        """Return a new Document from a word-index range."""
        words = self.content.split()
        sliced = " ".join(words[start:end])
        return Document(content=sliced, name=f"{self.name}[{start}:{end}]")


# ─────────────────────────────────────────────
# The REPL state: persists across the loop
# ─────────────────────────────────────────────

@dataclass
class REPLState:
    """
    Everything the REPL environment tracks across turns.

    In standard RLM, the LLM repeatedly reads and writes to this state.
    It's analogous to a Python interpreter's global namespace — variables
    persist between exec() calls.

    Key insight: `document` lives here, NOT in the LLM's context window.
    The LLM only ever sees a reference ("the document P") plus small slices.
    """
    document: Document                      # The full prompt, stored externally
    question: str                           # What we're trying to answer
    history: list[str] = field(default_factory=list)   # Code + outputs so far
    intermediate: dict[str, Any] = field(default_factory=dict)  # Named results
    final_answer: Optional[str] = None      # Set when the LLM signals completion
    is_complete: bool = False               # Loop termination flag
    turn: int = 0                           # How many REPL iterations we've done

    def add_history(self, code: str, output: str):
        """Record one turn: what code ran and what it produced."""
        self.history.append(f"[Turn {self.turn}]\n>>> {code}\n{output}")
        self.turn += 1

    def context_for_llm(self, preview_words: int = 100) -> str:
        """
        Build the prompt the LLM actually receives each turn.

        CRITICAL: This never includes the full document.
        The LLM sees:
          - A short preview of the document (to understand its structure)
          - The document's total length (so it can plan splitting)
          - The question
          - All previous code + outputs (conversation history)

        Total tokens in context: ~500-2000, regardless of document size.
        """
        preview = self.document.peek(0, preview_words)
        history_str = "\n\n".join(self.history[-5:])  # last 5 turns only

        return f"""You are solving a task over a long document stored as variable P.

DOCUMENT PREVIEW (first {preview_words} words):
{preview}
...

DOCUMENT TOTAL LENGTH: {len(self.document)} words
YOUR CONTEXT WINDOW: Can process ~500 words at a time reliably

QUESTION: {self.question}

PREVIOUS STEPS:
{history_str if history_str else "(none yet)"}

AVAILABLE FUNCTIONS:
- split(P, k)              → list of k Document chunks
- peek(P, start, end)      → extract words[start:end] as string
- sub_call(chunk, question) → recursively call RLM on a smaller chunk
- merge_answers(answers)   → combine list of strings into one answer
- final(answer)            → signal completion with this answer

Write Python code for the next step. Be concise."""


# ─────────────────────────────────────────────
# Results flowing up the call tree
# ─────────────────────────────────────────────

@dataclass
class CallResult:
    """
    What a sub_call() returns up the recursion tree.
    Every recursive invocation produces one of these.
    """
    answer: str
    depth: int          # How deep in the recursion tree this came from
    doc_name: str       # Which document slice was processed
    llm_calls: int      # How many LLM calls this subtree made (for cost tracking)
    success: bool = True
    error: Optional[str] = None


# ─────────────────────────────────────────────
# Execution log: full audit trail
# ─────────────────────────────────────────────

class EventType(Enum):
    LLM_CALL       = "llm_call"        # Neural inference happened
    CODE_EXEC      = "code_exec"       # Generated code was executed
    SUB_CALL       = "sub_call"        # Recursive invocation started
    SUB_RESULT     = "sub_result"      # Recursive invocation returned
    COMPLETION     = "completion"      # final() was called
    ERROR          = "error"           # Something went wrong

@dataclass
class ExecutionEvent:
    """One event in the execution log."""
    type: EventType
    depth: int
    data: dict[str, Any]
    doc_fragment: str = ""   # Which part of the document this involved
