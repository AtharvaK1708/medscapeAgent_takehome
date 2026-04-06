from tools.kb_tools import retrieve_kb
from models.schemas import RetrieverResult

# calls retrieve_kb in kb_tools.py
def run_retriever(query: str, specialties: list[str] = None) -> dict:
    enriched_query = query
    if specialties:
        enriched_query += " " + " ".join(specialties)

    documents = retrieve_kb(enriched_query, top_k=2)

    result = RetrieverResult(
        query_used=enriched_query,
        documents=documents
    )
    return result.model_dump()