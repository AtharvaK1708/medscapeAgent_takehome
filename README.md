# Medscape Multi-Agent AI Workflow Challenge

A lightweight multi-agent AI system that helps Medscape's strategy team answer campaign performance questions using natural language. The system orchestrates between specialized agents to retrieve knowledge base guidance, calculate campaign data, and produce actionable recommendations.

## Architecture
![Architecture Diagram](arch.png)



## How It Works

Taking Query 1 as an example: *"Compare tactic performance for Cardiology vs Oncology in 2025Q2 and recommend where to shift 20% of Cardiology spend."*

1. **Router** sends the query to OpenAI, which extracts: `specialties: [Cardiology, Oncology]`, `quarters: [2025Q2]`, `action: both`
2. **Analytics Agent** sees two specialties → runs a comparison. Filters the CSV for each specialty in Q2, computes ROI/CTR/conversion rate per tactic, and pre-computes (LLM sometimes produced incorrect calculations which led to wrong recommendations) the spend shift (20% of $63,703 = $12,740, from Social at ROI 0.73 to HCP_Newsletter at ROI 3.56)
3. **Retriever Agent** searches the KB with keyword search and synonym expansion, finds relevant guidance docs for both specialties
4. **Synthesizer** receives all data + KB docs, produces a structured recommendation grounded in the numbers
5. **Reflection** cross-checks the recommendation against raw data, verifies the math, and corrects any errors

Total 3 OpenAI API calls per query. All data processing happens locally in Python.

## Design Choices

### Why LangGraph?

LangGraph provides a graph-based orchestration framework where each agent is a node and the flow between them is defined by edges. For this the graph is linear (router → analytics → retriever → synthesizer → reflection), but the architecture is designed for extensibility. Adding a new agent  means adding one node and one edge and no need for any restructuring.

In future, LangGraph also provides state persistence, checkpointing and native support for conditional routing and parallel execution.

**Alternatives:**
- **Custom Python orchestration** — simpler for this scale, but loses the graph abstraction and production features
- **LangChain agents** — more suited for single-agent tool-use patterns than multi-agent orchestration

### Why OpenAI gpt-4o-mini?

The system makes 3 LLM calls per query (routing, synthesis, reflection). gpt-4o-mini offers the best cost-to-performance ratio for these tasks — each call costs roughly $0.001 and responds in 1-2 seconds. The tasks in this don't require the reasoning depth of larger models.

**Alternatives:**
- **gpt-4o** — more capable but 10x the cost, unnecessary for structured extraction
- **Claude (Anthropic)** — strong precision characteristics valuable in healthcare contexts; would be worth evaluating for production where recommendation accuracy is critical

### Why Pydantic?

Pydantic validates data at every boundary in the system. There are 8 validation points:

| Schema | Where | What it validates |
|--------|-------|-------------------|
| AgentAction | controller.py | Routing is one of 3 valid options |
| RoutingDecision | controller.py | LLM returned valid routing with all fields |
| TacticMetrics | data_tools.py | Every computed metric has correct types |
| AnalyticsResult | analytics.py | Analytics output has specialty + metrics |
| KBDocument | kb_tools.py | Every KB doc has id, title, text, score |
| RetrieverResult | retriever.py | Retriever output has query + documents |
| Recommendation | controller.py | Synthesis has summary + next action |
| ReflectionResult | controller.py | Reflection has validity + corrected answer |

LLM outputs are unpredictable so Pydantic catches malformed responses immediately rather than letting bad data flow through. 

### Why keyword search with synonym expansion?

The knowledge base has 4 documents. A vector database (Pinecone, FAISS) with embedding-based search would be overengineered at this small scale but required for more production scale. Simple keyword overlap with a synonym map (to solve a case where overlap was getting missed) handles the core matching needs:
```python
SYNONYM_MAP = {
    "seasonality": ["season", "conference", "seasonal"],
    "webinars": ["webinar"],
    ...
}
```

This expands query terms before scoring, so "seasonality effects on webinars" matches a document containing "conference season" and "webinar engagement."

**In production:** Replace with OpenAI embeddings + vector search for semantic matching (e.g., "marketing channels" matching "tactics" even without shared keywords).

### Why pre-computed analytics?

**Intentional since the LLM was failing at certain math operations so decided the code should do math.**

Early testing showed that the LLM would sometimes miscompute spend percentages or misidentify the most stable tactic when given raw numbers. The fix was to compute critical answers in Python and pass them as pre-formatted results:

- **Spend shift**: Python calculates 20% of total spend, identifies worst/best ROI tactics, builds the recommendation string
- **ROI stability**: Python computes variance per tactic across quarters, sorts by variance, labels the ranking

The LLM then focuses on writing a natural language summary around these pre-computed facts.

## Reflection Mechanism

The reflection node acts as quality control. After the synthesizer produces a recommendation, reflection receives:
- The original query
- All raw analytics data
- All KB guidance
- The proposed recommendation

It checks: Are the cited numbers correct? Does the recommendation logically follow? Is there any contradiction with KB guidance? If issues are found, it produces a corrected recommendation.

In testing, reflection caught errors like incorrect spend percentage calculations and misidentified tactic rankings — demonstrating its value as a self-correction layer.

## Known Limitations and Tradeoffs

- **Keyword retrieval**: The synonym map is manually maintained. Queries with unusual phrasing may not match relevant KB docs. Embedding-based search would solve this.
- **LLM interpretation**: Despite pre-computed analytics, the LLM occasionally reinterprets stability rankings based on average ROI rather than variance. The prompt instructs it not to, but this isn't 100% reliable.
- **Linear execution**: Analytics and retriever run sequentially. For latency-sensitive production use, they could run in parallel since they're independent.
- **No conversation memory**: Each query is independent. A production system could maintain session context for follow-up questions.
## Implementation Notes

### Pre-computed Analytics
During testing, I observed that the LLM would frequently miscalculate derived values — for example, computing 20% of a single tactic's spend instead of 20% of total specialty spend. This is a common LLM limitation: language models process tokens sequentially and struggle with multi-step arithmetic .

To address this, the analytics agent pre-computes critical values in Python (spend shift amounts, stability variance rankings) and passes them as formatted results to the synthesizer. The LLM then focuses on writing natural language around verified numbers rather than performing calculations itself.

The spend shift currently assumes 20% based on the sample query. In production, the router would extract the percentage dynamically from the user's query.

### Stability Ranking and Reflection
For stability queries, the analytics agent computes variance for each tactic and sorts them (lowest variance = most stable). The synthesizer correctly reads this pre-sorted data. However, the reflection node occasionally overrides the correct ranking — it sees a tactic with high average ROI and substitutes it for a tactic with low variance, confusing "high performance" with "stability."

This is addressed by filtering raw per-quarter metrics before sending data to reflection for stability queries, so it only sees the pre-computed variance ranking. Despite this, the LLM's trained bias toward recommending higher-ROI tactics can still surface. In production, this would be solved by having the analytics agent return a fully formatted answer string for quantitative questions, limiting the LLM's role to polishing language rather than interpreting numbers.

## Scaling to Production

- **Retrieval**: Replace keyword matching with OpenAI embeddings + Pinecone/FAISS for semantic search over large knowledge bases
- **Data layer**: Swap CSV loading for a database (PostgreSQL/BigQuery) with query caching
- **Parallel execution**: Run analytics and retriever nodes concurrently using LangGraph's parallel branching
- **More agents**: Add forecasting, budget optimization, or anomaly detection agents as new graph nodes
- **State persistence**: Use LangGraph checkpointing to resume long-running workflows
- **Human-in-the-loop**: Add approval nodes before executing spend shift recommendations
- **Monitoring**: Integrate LangSmith for tracing agent decisions, routing accuracy, and LLM output quality
- **Evaluation**: Build automated test suites that verify analytics output against known-correct answers
- **Auth and deployment**: Wrap in a FastAPI service with authentication, deploy behind an API gateway

## Setup
```bash
git clone https://github.com/YOUR_USERNAME/medscape-agent.git
cd medscape-agent
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:
OPENAI_API_KEY=your-key-here

Run:
```bash
python main.py
```

## Project Structure
```
medscape_agent/
├── agents/
│   ├── controller.py        # LangGraph orchestration, routing/synthesis/reflection
│   ├── analytics.py         # Data analysis agent
│   └── retriever.py         # KB search agent
├── tools/
│   ├── data_tools.py        # CSV filtering, ROI, stability, trends
│   └── kb_tools.py          # KB search with synonym expansion
├── models/
│   └── schemas.py           # Pydantic validation (8 models)
├── data/
│   ├── campaign_performance.csv
│   ├── kb_documents.jsonl
│   └── sample_queries.txt
├── main.py                  # Entry point
├── requirements.txt
├── .env.example
└── README.md
```