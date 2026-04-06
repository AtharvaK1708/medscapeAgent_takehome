import json
from pathlib import Path
from agents.controller import run_query

# reads text file sample_input and puts in an array to work on
def load_queries(filepath: str) -> list[str]:
    queries = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                # Remove the numbering
                if line[0].isdigit() and ")" in line:
                    line = line.split(")", 1)[1].strip()
                queries.append(line)
    return queries


def main():
   

    query_path = Path(__file__).parent / "data" / "sample_queries.txt"
    queries = load_queries(query_path)

    for i, query in enumerate(queries, 1):
        print(f"\n{'='*80}")
        print(f"QUERY {i}: {query}")
        print(f"{'='*80}")

        try:
            # call in controller.py
            result = run_query(query)

            try:
                parsed = json.loads(result)

                if "is_valid" in parsed:
                    print(f"\nReflection Valid: {parsed.get('is_valid', 'N/A')}")
                    if parsed.get("issues"):
                        print(f"Issues Found: {parsed['issues']}")

                print(f"\nSummary: {parsed.get('summary', 'N/A')}")
                print(f"\nNext Best Action: {parsed.get('next_best_action', 'N/A')}")
                print(f"\nConfidence: {parsed.get('confidence', 'N/A')}")

            except json.JSONDecodeError:
                print(f"\nResponse: {result}")

        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()