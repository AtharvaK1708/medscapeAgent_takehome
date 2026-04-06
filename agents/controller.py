import json
from typing import TypedDict, Annotated
from models.schemas import RoutingDecision, Recommendation, ReflectionResult
from openai import OpenAI
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv


from agents.analytics import run_analytics
from agents.retriever import run_retriever

load_dotenv()

# SHARED STATE 
class AgentState(TypedDict):
    query: str                      
    routing: dict                   
    analytics_result: dict         
    retriever_result: dict          
    recommendation: str             

client = OpenAI()  # Uses OPENAI_API_KEY from .env

# Node 1: The Controller reads the query and decides which agents to call.
# 1st gpt CALL
def route_query(state: AgentState) -> AgentState:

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
- spend_shift_pct: if the user mentions shifting a percentage of spend, extract the number (e.g. 20 for "shift 20%"). null if not mentioned.

Respond in JSON only, no markdown:
{"action": "both", "specialties": ["Cardiology"], "quarters": ["2025Q2"], "tactics": [], "spend_shift_pct": 20, "reasoning": "why"}"""
            },
            {
                "role": "user",
                "content": query
            }
        ],
        temperature=0
    )

    routing_raw = json.loads(response.choices[0].message.content)
    routing = RoutingDecision(**routing_raw)
    state["routing"] = routing.model_dump()
    return state


# Node 2: Runs the Analytics Agent if the routing says so.
def analytics_node(state: AgentState) -> AgentState:

    routing = state["routing"]
    print(f"\n  Routing Decision: {routing['action']}")
    print(f"  Specialties: {routing.get('specialties', [])}")
    print(f"  Quarters: {routing.get('quarters', [])}")

    if routing["action"] in ["analytics_only", "both"]:
        result = run_analytics(
            specialties=routing.get("specialties", []),
            quarters=routing.get("quarters", []),
            tactics=routing.get("tactics", []),
            spend_shift_pct=routing.get("spend_shift_pct")
        )
        state["analytics_result"] = result
    else:
        state["analytics_result"] = []

    return state

# Node 3: Runs the Retriever Agent if the routing says so.
def retriever_node(state: AgentState) -> AgentState:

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

#  Node 4: Takes all results and produces the final recommendation.
# 2nd GPT call
def synthesize(state: AgentState) -> AgentState:

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """You are a pharma campaign strategist. Given analytics data and/or KB guidance,
produce a structured recommendation.

IMPORTANT RULES:
- Match your recommendation type to the question. If the user asks which tactic to emphasize, recommend that tactic. 
  Only recommend spend shifts if the user specifically asks about shifting or reallocating budget.
- MAIN - FOLLOW THIS ALWAYS When asked to "shift spend" for a specialty, shift WITHIN that specialty (from worst to best performing tactic), 
  not across specialties. Calculate percentages based on TOTAL spend for that specialty, not individual tactic spend.
- Answer the user's question directly. If they ask to choose between options, pick one clearly.
- Do not drift into recommending tactics not asked about.
- If stability_analysis data is provided, it is pre-sorted by variance ascending (lowest = most stable).
  The first two entries ARE the answer. Do not reorder or override them.
- If the user asks about a specific tactic, focus your answer on that tactic only.
- Ground every claim in the provided data. Do not invent numbers.
- If a stability_answer field is provided in the analytics results, use it AS-IS for your summary. 
  Do not substitute different tactics based on average ROI. Stability means lowest variance, not highest ROI.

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

    rec_raw = json.loads(response.choices[0].message.content)
    rec = Recommendation(**rec_raw)
    state["recommendation"] = rec.model_dump_json()

    return state

# Node 5: reflection on the recommendation for correctness.
# 3rd gpt CALL
def reflect(state: AgentState) -> AgentState:
   
    analytics_for_reflection = state.get('analytics_result', [])
    if isinstance(analytics_for_reflection, list):
        has_stability = any('stability_analysis' in item for item in analytics_for_reflection if isinstance(item, dict))
        if has_stability:
            analytics_for_reflection = [item for item in analytics_for_reflection if isinstance(item, dict) and 'stability_analysis' in item]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """You are a quality checker for pharma campaign recommendations.
Review the recommendation against the raw data. Check:
1. Are the numbers cited actually correct?
2. Does the recommendation logically follow from the data?
3. Is there any contradiction with the KB guidance?

IMPORTANT: If stability_analysis or stability_answer data exists in the analytics results,
stability is determined by VARIANCE (lowest = most stable), NOT by average ROI or total revenue.
Do not override stability rankings based on ROI performance.

If a spend_shift_analysis exists, use those pre-computed numbers as the source of truth.

If everything looks good, return the recommendation as-is.
If there are issues, fix them.

Respond in JSON only, no markdown:
{
    "is_valid": true/false,
    "issues": ["list of issues found, empty if none"],
    "summary": "corrected or original summary",
    "next_best_action": "corrected or original action",
    "confidence": "high/medium/low"
}"""
            },
            {
                "role": "user",
                "content": f"""Original query: {state['query']}

Analytics data: {json.dumps(analytics_for_reflection, indent=2)}

KB guidance: {json.dumps(state.get('retriever_result', {}), indent=2)}

Recommendation to review: {state['recommendation']}"""
            }
        ],
        temperature=0
    )

    ref_raw = json.loads(response.choices[0].message.content)
    ref = ReflectionResult(**ref_raw)
    state["recommendation"] = ref.model_dump_json()

    return state

# Build the LangGraph workflow
# route_query → analytics_node → retriever_node → synthesize → reflect → END

def build_graph():
  
    workflow = StateGraph(AgentState)

    workflow.add_node("router", route_query)
    workflow.add_node("analytics", analytics_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("synthesizer", synthesize)
    workflow.add_node("reflect", reflect)

    workflow.set_entry_point("router")
    workflow.add_edge("router", "analytics")
    workflow.add_edge("analytics", "retriever")
    workflow.add_edge("retriever", "synthesizer")
    workflow.add_edge("synthesizer", "reflect")
    workflow.add_edge("reflect", END)

    return workflow.compile()

# ENTRY POINT STARTS HERE
def run_query(query: str) -> str:
    
    graph = build_graph()

    initial_state = {
        "query": query,
        "routing": {},
        "analytics_result": [],
        "retriever_result": {},
        "recommendation": ""
    }

    final_state = graph.invoke(initial_state)
    return final_state["recommendation"]