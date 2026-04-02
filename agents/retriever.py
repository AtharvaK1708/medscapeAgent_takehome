from tools.kb_tools import retrieve_kb


def run_retriever(query: str, specialties: list[str] = None) -> dict:
    """
    The Retriever Agent's main function.
    
    Searches the knowledge base for relevant guidance documents.
    Enhances the query with specialty names if provided, since
    the KB docs are organized by specialty.
    """
    # Build an enriched query by adding specialty names
    # This helps match docs like "Tactic Guidance for Cardiology"
    enriched_query = query
    if specialties:
        enriched_query += " " + " ".join(specialties)

    # Retrieve top 2 most relevant documents
    documents = retrieve_kb(enriched_query, top_k=2)

    return {
        "query_used": enriched_query,
        "documents": documents
    }