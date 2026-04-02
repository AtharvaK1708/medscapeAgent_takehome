import json
from typing import TypedDict, Annotated
from openai import OpenAI
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
load_dotenv()

from agents.analytics import run_analytics
from agents.retriever import run_retriever

class AgentState(TypedDict):
    """
    This is the 'clipboard' that gets passed between every node in the graph.
    Each node can read from it and write to it.
    """
    query: str                      # The user's original question
    routing: dict                   # Controller's decision on what to do
    analytics_result: dict          # What the analytics agent found
    retriever_result: dict          # What the retriever agent found
    recommendation: str             # The final synthesized answer

client = OpenAI()  # Uses OPENAI_API_KEY from environment


def route_query(state: AgentState) -> AgentState:
    """
    Node 1: The Controller reads the query and decides which agents to call.
    Uses OpenAI to understand the intent.
    """
    query = state["query"]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """You are a routing agent for a pharma campaign analytics system.
Given a user query, decide which agents to call:
- "analytics_only": Query only needs data/number crunching
- "retriever_only": Query only needs knowledge base guidance
- "both": Query needs both data analysis AND KB guidance

Also extract:
- specialties: therapeutic areas mentioned (Cardiology, Oncology, Endocrinology)
- quarters: time periods mentioned (2025Q1, 2025Q2, 2025Q3)
- tactics: specific tactics mentioned (Email, Display, Webinar, HCP_Newsletter, Social)

Respond in JSON only, no markdown:
{"action": "both", "specialties": ["Cardiology"], "quarters": ["2025Q2"], "tactics": [], "reasoning": "why"}"""
            },
            {
                "role": "user",
                "content": query
            }
        ],
        temperature=0
    )

    routing = json.loads(response.choices[0].message.content)
    state["routing"] = routing
    return state

def analytics_node(state: AgentState) -> AgentState:
    """
    Node 2: Runs the Analytics Agent if the routing says so.
    """
    routing = state["routing"]

    if routing["action"] in ["analytics_only", "both"]:
        result = run_analytics(
            specialties=routing.get("specialties", []),
            quarters=routing.get("quarters", []),
            tactics=routing.get("tactics", [])
        )
        state["analytics_result"] = result
    else:
        state["analytics_result"] = {}

    return state

def retriever_node(state: AgentState) -> AgentState:
    """
    Node 3: Runs the Retriever Agent if the routing says so.
    """
    routing = state["routing"]

    if routing["action"] in ["retriever_only", "both"]:
        result = run_retriever(
            query=state["query"],
            specialties=routing.get("specialties", [])
        )
        state["retriever_result"] = result
    else:
        state["retriever_result"] = {}

    return state

def synthesize(state: AgentState) -> AgentState:
    """
    Node 4: Takes all results and produces the final recommendation.
    Uses OpenAI to write a human-friendly summary + next best action.
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """You are a pharma campaign strategist. Given analytics data and/or KB guidance,
produce a structured recommendation.

Respond in JSON only, no markdown:
{
    "summary": "2-3 sentence summary of findings",
    "next_best_action": "specific actionable recommendation",
    "confidence": "high/medium/low"
}"""
            },
            {
                "role": "user",
                "content": f"""Original query: {state['query']}

Analytics results: {json.dumps(state.get('analytics_result', {}), indent=2)}

KB guidance: {json.dumps(state.get('retriever_result', {}), indent=2)}

Based on the above data and guidance, provide your recommendation."""
            }
        ],
        temperature=0
    )

    state["recommendation"] = response.choices[0].message.content
    return state

def build_graph():
    """
    Build the LangGraph workflow.
    
    The flow is:
    route_query → analytics_node → retriever_node → synthesize → END
    """
    workflow = StateGraph(AgentState)

    # Add nodes (each function becomes a step in the flow)
    workflow.add_node("router", route_query)
    workflow.add_node("analytics", analytics_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("synthesizer", synthesize)

    # Define the edges (the arrows between steps)
    workflow.set_entry_point("router")
    workflow.add_edge("router", "analytics")
    workflow.add_edge("analytics", "retriever")
    workflow.add_edge("retriever", "synthesizer")
    workflow.add_edge("synthesizer", END)

    # Compile into a runnable graph
    return workflow.compile()


def run_query(query: str) -> str:
    """
    Main entry point. Takes a natural language query, runs the full pipeline.
    """
    graph = build_graph()

    initial_state = {
        "query": query,
        "routing": {},
        "analytics_result": {},
        "retriever_result": {},
        "recommendation": ""
    }

    final_state = graph.invoke(initial_state)
    return final_state["recommendation"]