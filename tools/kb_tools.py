import json
from pathlib import Path


# Path to the KB documents
KB_PATH = Path(__file__).parent.parent / "data" / "kb_documents.jsonl"


def load_kb() -> list[dict]:
    """Load all knowledge base documents from the JSONL file."""
    documents = []
    with open(KB_PATH, "r") as f:
        for line in f:
            documents.append(json.loads(line.strip()))
    return documents

def retrieve_kb(query: str, top_k: int = 2) -> list[dict]:
    """
    Search the KB for documents relevant to the query.
    
    Uses simple keyword matching — counts how many words from the query
    appear in each document's title + text. Returns the top_k most relevant.
    
    In production, you'd replace this with embeddings + vector search.
    """
    documents = load_kb()
    query_words = set(query.lower().split())

    scored_docs = []
    for doc in documents:
        # Combine title and text, lowercase, split into words
        doc_words = set((doc["title"] + " " + doc["text"]).lower().split())

        # Count overlapping words
        overlap = len(query_words & doc_words)

        # Calculate relevance as percentage of query words found
        relevance = overlap / len(query_words) if query_words else 0

        scored_docs.append({
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "text": doc["text"],
            "relevance_score": round(relevance, 3)
        })

    # Sort by relevance, return top_k
    scored_docs.sort(key=lambda x: x["relevance_score"], reverse=True)
    return scored_docs[:top_k]