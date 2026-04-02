import json
from agents.controller import run_query


def main():
    """Run the system against all 3 sample queries."""

    queries = [
        "Compare tactic performance for Cardiology vs Oncology in 2025Q2 and recommend where to shift 20% of Cardiology spend.",
        "For Endocrinology in 2025Q1-Q2, which two tactics have the highest ROI stability? Suggest next best action.",
        "If we need quick wins next quarter, should we emphasize Webinars or Email for Oncology? Provide rationale using retrieved KB."
    ]

    for i, query in enumerate(queries, 1):
        print(f"\n{'='*80}")
        print(f"QUERY {i}: {query}")
        print(f"{'='*80}")

        try:
            result = run_query(query)

            # Try to pretty-print if it's JSON
            try:
                parsed = json.loads(result)
                print(f"\nSummary: {parsed.get('summary', 'N/A')}")
                print(f"\nNext Best Action: {parsed.get('next_best_action', 'N/A')}")
                print(f"\nConfidence: {parsed.get('confidence', 'N/A')}")
            except json.JSONDecodeError:
                print(f"\nResponse: {result}")

        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()