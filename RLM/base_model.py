"""
rlm/core/base_model.py
======================
The LLM abstraction layer.

Why abstract this?
  - Lets us swap real APIs (OpenAI, Anthropic, local) with a mock for testing
  - Separates "what the model does" from "how RLM uses it"
  - Makes cost tracking and logging centralized

In RLM terms, this is the oracle M: Σ* → Σ*
(a function from strings to strings with a context window K)
"""

import os
import re
import json
import time
from abc import ABC, abstractmethod
from typing import Optional
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """
    Parameters that define a language model's capabilities.
    These drive planning decisions in both RLM and λ-RLM.
    """
    name: str
    context_window: int     # K: max tokens/words the model can attend to
    cost_per_input: float   # $ per 1K input tokens
    cost_per_output: float  # $ per 1K output tokens


class BaseLanguageModel(ABC):
    """
    Abstract base for any LLM used in RLM.

    The interface is deliberately minimal:
    - generate(prompt) → string response
    - count_tokens(text) → int
    - fits_in_window(text) → bool

    RLM only needs these three operations.
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        self.total_calls = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 500) -> str:
        """Generate a response. The core oracle call."""
        pass

    def count_tokens(self, text: str) -> int:
        """
        Approximate token count.
        Real production code: use tiktoken or the API's tokenizer.
        Approximation: 1 token ≈ 0.75 words ≈ 4 characters
        """
        return max(1, len(text.split()) * 4 // 3)

    def fits_in_window(self, text: str) -> bool:
        """Does this text fit in the context window?"""
        return self.count_tokens(text) <= self.config.context_window

    def estimated_cost(self) -> float:
        """Total cost so far in USD."""
        input_cost  = (self.total_input_tokens  / 1000) * self.config.cost_per_input
        output_cost = (self.total_output_tokens / 1000) * self.config.cost_per_output
        return input_cost + output_cost

    def _record_call(self, prompt: str, response: str):
        """Track usage for cost estimation."""
        self.total_calls += 1
        self.total_input_tokens  += self.count_tokens(prompt)
        self.total_output_tokens += self.count_tokens(response)

# Mock LLM — simulates realistic RLM behavior for testing

class MockRLMModel(BaseLanguageModel):
    """
    A deterministic mock that simulates what a real LLM would do in RLM.

    This is essential for:
    1. Testing RLM logic without API costs
    2. Understanding exactly what prompts are sent to the model
    3. Simulating failure modes (set simulate_errors=True)

    The mock produces realistic-looking code based on simple heuristics.
    It also simulates the "coding tax" problem: it sometimes writes broken code.
    """

    def __init__(
        self,
        context_window: int = 500,
        simulate_errors: bool = False,
        error_rate: float = 0.0,
        verbose: bool = True
    ):
        config = ModelConfig(
            name="mock-rlm",
            context_window=context_window,
            cost_per_input=0.001,
            cost_per_output=0.002,
        )
        super().__init__(config)
        self.simulate_errors = simulate_errors
        self.error_rate      = error_rate
        self.verbose         = verbose
        self._call_count     = 0

    def generate(self, prompt: str, max_tokens: int = 500) -> str:
        self._call_count += 1
        self._record_call(prompt, "")

        if self.verbose:
            print(f"\n{'─'*60}")
            print(f"[LLM Call #{self._call_count}]")
            print(f"Prompt length: {self.count_tokens(prompt)} tokens")
            print(f"{'─'*60}")

        # Simulate an error (to demonstrate failure modes)
        import random
        if self.simulate_errors and random.random() < self.error_rate:
            bad_code = self._generate_buggy_code(prompt)
            if self.verbose:
                print(f"[SIMULATED ERROR]\n{bad_code}")
            return bad_code

        response = self._generate_good_code(prompt)
        if self.verbose:
            print(f"Generated code:\n{response}")

        return response

    def _generate_good_code(self, prompt: str) -> str:
        """
        Simulate what a smart LLM would write.

        The logic:
        - If this looks like an initial decomposition prompt → write split + sub_call
        - If this looks like a leaf (small doc) → write a direct answer
        - If this looks like a merge prompt → write merge logic
        """
        prompt_lower = prompt.lower()

        # Detect document length from prompt
        doc_len = self._extract_doc_length(prompt)
        window  = self.config.context_window

        # LEAF CASE: document fits in window → answer directly
        if doc_len and doc_len <= window:
            question = self._extract_question(prompt)
            return self._simulate_direct_answer(prompt, question)

        # DECOMPOSITION CASE: too big → split and recurse
        if doc_len and doc_len > window:
            k = max(2, min(4, doc_len // window + 1))
            return f"""chunks = split(P, {k})
results = []
for chunk in chunks:
    result = sub_call(chunk, question)
    results.append(result)
answer = merge_answers(results)
final(answer)"""

        # FALLBACK: simple split strategy
        return """chunks = split(P, 2)
results = [sub_call(c, question) for c in chunks]
final(merge_answers(results))"""

    def _generate_buggy_code(self, prompt: str) -> str:
        """
        Simulate the kinds of errors a real LLM makes.
        These are REAL error patterns observed in production RLM systems.
        """
        import random
        bugs = [
            # Typo in variable name
            """chuncks = split(P, 2)
results = [sub_call(c, question) for c in chuncks]
final(merge_answers(results))""",

            # Infinite recursion — calling sub_call on the full doc
            """result = sub_call(P, question)
final(result)""",

            # Missing final() — loop never terminates
            """chunks = split(P, 2)
results = [sub_call(c, question) for c in chunks]
answer = merge_answers(results)
# forgot to call final()""",

            # Wrong split argument
            """chunks = split(P, 0)  # zero chunks — crashes
results = [sub_call(c, question) for c in chunks]
final(merge_answers(results))""",
        ]
        return random.choice(bugs)

    def _extract_doc_length(self, prompt: str) -> Optional[int]:
        """Parse 'DOCUMENT TOTAL LENGTH: N words' from the prompt."""
        match = re.search(r"DOCUMENT TOTAL LENGTH:\s*(\d+)", prompt)
        return int(match.group(1)) if match else None

    def _extract_question(self, prompt: str) -> str:
        """Parse 'QUESTION: ...' from the prompt."""
        match = re.search(r"QUESTION:\s*(.+?)(?:\n|$)", prompt)
        return match.group(1).strip() if match else "the question"

    def _simulate_direct_answer(self, prompt: str, question: str) -> str:
        """
        For leaf nodes: simulate the LLM reading the text and answering.
        In real usage, this is where actual reasoning happens.
        """
        # Look for keyword hints in the prompt text
        prompt_lower = prompt.lower()

        if "penalty" in prompt_lower or "clause" in prompt_lower:
            if "section 14" in prompt_lower or "late" in prompt_lower:
                return 'final("FOUND: Section 14.3 - Late delivery penalty: 2% per week, capped at 20%.")'
            elif "section 22" in prompt_lower or "ip" in prompt_lower or "breach" in prompt_lower:
                return 'final("FOUND: Section 22.1 - IP breach penalty: full contract value plus legal fees.")'
            else:
                return 'final("No penalty clauses found in this section.")'

        if "summarize" in prompt_lower or "summary" in prompt_lower:
            return 'final("This section covers standard contractual terms and conditions.")'

        return f'final("Processed section: no specific findings for: {question}")'


# ──────────────────────────────────────────────────────────
# Real Anthropic API model (used when you have an API key)
# ──────────────────────────────────────────────────────────

class AnthropicRLMModel(BaseLanguageModel):
    """
    Real model using Anthropic's API.

    Usage:
        model = AnthropicRLMModel(api_key="sk-ant-...", context_window=200000)
        rlm = RLMSystem(model)
        result = rlm.run(document, "Find all penalty clauses")
    """

    def __init__(self, api_key: str, model_name: str = "claude-haiku-4-5-20251001",
                 context_window: int = 200000):
        config = ModelConfig(
            name=model_name,
            context_window=context_window,
            cost_per_input=0.001,
            cost_per_output=0.005,
        )
        super().__init__(config)
        self.api_key = api_key
        self.model_name = model_name

    def generate(self, prompt: str, max_tokens: int = 1000) -> str:
        """
        Call Anthropic API. Requires: pip install anthropic
        """
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=self.api_key)
            message = client.messages.create(
                model=self.model_name,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}]
            )
            response = message.content[0].text
            self._record_call(prompt, response)
            return response
        except ImportError:
            raise ImportError("pip install anthropic")
        except Exception as e:
            return f'final("API error: {str(e)}")'
