import json
from pathlib import Path
from models.schemas import KBDocument



# Path to the KB documents
KB_PATH = Path(__file__).parent.parent / "data" / "kb_documents.jsonl"

# Load all knowledge base documents from the JSONL file
def load_kb() -> list[dict]:
   
    documents = []
    with open(KB_PATH, "r") as f:
        for line in f:
            documents.append(json.loads(line.strip()))
    return documents

# Search the KB for documents relevant to the query.
# Uses keyword matching with synonym expansion for better recall.
# In production, this would be replaced with embeddings + vector search.
def retrieve_kb(query: str, top_k: int = 2) -> list[dict]:
    
    documents = load_kb()

    # Synonym map for common term variations
    SYNONYM_MAP = {
        "seasonality": ["season", "conference", "seasonal"],
        "webinars": ["webinar"],
        "webinar": ["webinars"],
        "effects": ["impact", "influence"],
        "guidance": ["guide", "heuristics", "notes"],
        "tactics": ["tactic"],
        "tactic": ["tactics"],
    }

    # # Split query into words and expand with synonyms
    query_words = set(query.lower().split())
    expanded = set(query_words)
    for word in query_words:
        if word in SYNONYM_MAP:
            expanded.update(SYNONYM_MAP[word])

    # Score each document by counting word overlap with expanded query
    scored_docs = []
    for doc in documents:
        doc_words = set((doc["title"] + " " + doc["text"]).lower().split())

        overlap = len(expanded & doc_words)
        # Relevance = percentage of query words found in document
        relevance = overlap / len(expanded) if expanded else 0

        scored_docs.append(KBDocument(
            doc_id=doc["doc_id"],
            title=doc["title"],
            text=doc["text"],
            relevance_score=round(relevance, 3)
        ))

    scored_docs.sort(key=lambda x: x.relevance_score, reverse=True)
    return scored_docs[:top_k]