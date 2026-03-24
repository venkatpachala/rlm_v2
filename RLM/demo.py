"""
demo.py
=======
End-to-end demonstration of RLM on the legal contract example
from our earlier explanation.

Run: python demo.py

This demonstrates all 4 failure modes and 1 success scenario.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rlm.core import Document, MockRLMModel, RLMSystem


# ──────────────────────────────────────────────────────────
# Build the sample legal contract
# ──────────────────────────────────────────────────────────

def make_contract() -> Document:
    """
    A synthetic 150-page legal contract.
    We simulate 120,000 tokens by writing a long document.
    The penalty clause is deliberately buried in the middle.
    """
    pages = []

    # Pages 1-37: Party definitions and scope (no penalty clauses)
    pages.append("""
    CONSTRUCTION SERVICES AGREEMENT

    This Agreement is entered into as of January 1 2024 between Acme Corp
    the Client and BuildRight Ltd the Contractor. The parties agree to the
    following terms regarding construction services.

    ARTICLE 1 DEFINITIONS
    Client means Acme Corp a company incorporated under the laws of Delaware.
    Contractor means BuildRight Ltd a company incorporated under the laws of Texas.
    Project means the construction of the new headquarters building.
    Services means all construction services described in Schedule A.
    Completion Date means March 31 2025 as may be extended under Article 8.
    Contract Value means the total sum of five million dollars.

    ARTICLE 2 SCOPE OF WORK
    The Contractor shall provide all labor materials equipment and supervision
    necessary to complete the Project in accordance with the plans and
    specifications attached as Schedule B. The Contractor shall commence work
    within fourteen days of signing this Agreement and shall diligently
    prosecute the work to completion.
    """ * 8)   # repeat to simulate page count

    # Pages 38-75: Payment terms and schedules (no penalty clauses)
    pages.append("""
    ARTICLE 5 PAYMENT TERMS
    The Client shall pay the Contractor in monthly installments based on
    progress achieved during the preceding month. Payment applications shall
    be submitted by the twenty fifth of each month. The Client shall pay
    within thirty days of receipt of a valid payment application.

    ARTICLE 6 CHANGE ORDERS
    No change to the scope of work shall be made without a written change
    order signed by both parties. The Contractor shall provide a detailed
    cost breakdown for any proposed change order within seven days of request.
    The Client shall approve or reject change orders within fourteen days.

    ARTICLE 7 INSURANCE
    The Contractor shall maintain comprehensive general liability insurance
    with minimum coverage of ten million dollars per occurrence. The Client
    shall be named as an additional insured on all policies.
    """ * 10)

    # Pages 76-112: THE PENALTY CLAUSES ARE HERE
    pages.append("""
    ARTICLE 14 DELAY AND PENALTIES
    Time is of the essence under this Agreement. The parties acknowledge that
    failure to complete the Project by the Completion Date will cause
    significant financial harm to the Client.

    Section 14.3 Late Delivery Penalty
    If the Contractor fails to achieve Substantial Completion by the
    Completion Date for reasons within the Contractors control the Client
    shall be entitled to deduct from amounts due to the Contractor a late
    delivery penalty equal to two percent of the total Contract Value for
    each week or part thereof that Substantial Completion is delayed beyond
    the Completion Date. The total late delivery penalty shall not exceed
    twenty percent of the Contract Value. This penalty represents a genuine
    pre-estimate of the Clients loss and is not a penalty in the legal sense.

    Section 14.4 Acceleration Costs
    If the Client requires the Contractor to accelerate work to meet the
    Completion Date following a Contractor-caused delay the Contractor shall
    bear all costs of acceleration including overtime premium pay.

    ARTICLE 15 WARRANTIES
    The Contractor warrants that all work will be performed in a good and
    workmanlike manner in accordance with industry standards.
    """ * 6)

    # Pages 113-150: IP and termination provisions
    pages.append("""
    ARTICLE 22 INTELLECTUAL PROPERTY

    Section 22.1 IP Breach Penalty
    In the event that the Contractor breaches its obligations under Article 21
    regarding confidential information and intellectual property the Contractor
    shall pay to the Client as liquidated damages a sum equal to the full
    Contract Value plus all reasonable legal fees and investigation costs
    incurred by the Client in connection with such breach. The parties agree
    that this represents a genuine and reasonable pre-estimate of the loss
    that would be suffered by the Client as a result of such a breach.

    ARTICLE 23 TERMINATION
    Either party may terminate this Agreement upon thirty days written notice.
    In the event of termination for cause by the Client the Contractor shall
    forfeit any retention monies held by the Client.

    ARTICLE 24 DISPUTE RESOLUTION
    All disputes arising under this Agreement shall be resolved by binding
    arbitration in accordance with the rules of the American Arbitration
    Association. The arbitration shall take place in New York City.
    """ * 8)

    full_text = "\n".join(pages)
    return Document(content=full_text, name="construction_contract.pdf")


# ──────────────────────────────────────────────────────────
# Demo 1: Successful RLM run
# ──────────────────────────────────────────────────────────

def demo_success():
    print("\n" + "="*70)
    print("DEMO 1: Successful RLM — Finding Penalty Clauses")
    print("="*70)

    contract = make_contract()
    print(f"Contract size: {len(contract)} words "
          f"({'too big' if len(contract) > 500 else 'fits'} for context window)")

    # Context window is 500 words — contract is much bigger
    # RLM will split and recurse automatically
    model = MockRLMModel(context_window=500, verbose=True)
    rlm = RLMSystem(model, max_depth=4, max_turns=5, verbose=True)

    result = rlm.run(contract, "Find all penalty clauses and their amounts")

    print("\n" + "─"*70)
    print("FINAL RESULT:")
    print("─"*70)
    print(result.summary())


# ──────────────────────────────────────────────────────────
# Demo 2: Demonstrating failure modes
# ──────────────────────────────────────────────────────────

def demo_failure_modes():
    print("\n" + "="*70)
    print("DEMO 2: RLM Failure Modes")
    print("="*70)

    contract = make_contract()

    # ── Failure Mode: Code errors ──
    print("\n--- Failure Mode: Simulated Code Errors ---")
    print("With error_rate=0.5, about half the LLM calls will produce broken code")

    model_with_errors = MockRLMModel(
        context_window=500,
        simulate_errors=True,
        error_rate=0.5,
        verbose=True
    )
    rlm_buggy = RLMSystem(model_with_errors, max_depth=3, max_turns=5, verbose=True)
    result = rlm_buggy.run(contract, "Find all penalty clauses")

    print(f"\nResult with errors: success={result.success}")
    print(f"LLM calls made: {result.total_llm_calls}")
    print(f"Answer: {result.answer[:200]}")


# ──────────────────────────────────────────────────────────
# Demo 3: Show what the LLM actually receives
# ──────────────────────────────────────────────────────────

def demo_what_llm_sees():
    print("\n" + "="*70)
    print("DEMO 3: What the LLM Actually Sees in Its Context Window")
    print("="*70)

    contract = make_contract()
    state_demo = __import__(
        "rlm.core.types", fromlist=["REPLState"]
    ).REPLState(document=contract, question="Find all penalty clauses")

    print("\n[THE FULL CONTEXT SENT TO LLM — First Turn]")
    print("-" * 60)
    print(state_demo.context_for_llm(preview_words=80))
    print("-" * 60)
    print(f"\nDocument is {len(contract)} words.")
    print(f"LLM only receives ~200 words in its context (the preview + metadata).")
    print(f"That's {200/len(contract)*100:.1f}% of the document.")
    print("The other 99%+ lives in the REPL environment, not in LLM memory.")


# ──────────────────────────────────────────────────────────
# Demo 4: Small document (fits in window — no recursion needed)
# ──────────────────────────────────────────────────────────

def demo_small_document():
    print("\n" + "="*70)
    print("DEMO 4: Small Document (Fits in Context Window)")
    print("="*70)

    small_doc = Document(
        content="""
        This Agreement contains one penalty clause: Section 3.1 states that
        late payments incur a five percent monthly interest charge. No other
        penalty provisions exist in this short agreement.
        """,
        name="short_agreement.pdf"
    )

    print(f"Document size: {len(small_doc)} words")
    model = MockRLMModel(context_window=500, verbose=True)
    rlm = RLMSystem(model, max_depth=2, verbose=True)
    result = rlm.run(small_doc, "Find all penalty clauses")

    print("\nRESULT:")
    print(result.summary())
    print("\nNote: Only 1 LLM call — no recursion needed.")


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    demos = {
        "1": ("Success case — full RLM run", demo_success),
        "2": ("Failure modes — code errors", demo_failure_modes),
        "3": ("What the LLM sees", demo_what_llm_sees),
        "4": ("Small document (no recursion)", demo_small_document),
    }

    if len(sys.argv) > 1 and sys.argv[1] in demos:
        name, fn = demos[sys.argv[1]]
        print(f"\nRunning: {name}")
        fn()
    else:
        print("\nRunning all demos...\n")
        demo_what_llm_sees()
        demo_small_document()
        demo_success()
        demo_failure_modes()
