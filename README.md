# Medscape Multi-Agent Campaign Analytics System

A lightweight multi-agent AI system that helps Medscape's strategy team answer campaign performance questions using natural language. The system orchestrates between specialized agents to retrieve knowledge base guidance, crunch campaign data, and produce actionable recommendations.

## Architecture
User Query (natural language)
│
▼
┌─────────────┐
│   Router     │  ← LLM extracts intent, specialties, quarters, tactics
│  (OpenAI)    │     Decides: analytics_only / retriever_only / both
└─────────────┘
│
▼
┌─────────────┐     ┌──────────────┐
│  Analytics   │     │  Retriever   │
│  Agent       │     │  Agent       │
│              │     │              │
│ - ROI calc   │     │ - KB search  │
│ - Stability  │     │ - Synonym    │
│ - Spend shift│     │   expansion  │
│ - Trends     │     │              │
│  (Python)    │     │  (Python)    │
└─────────────┘     └──────────────┘
│                    │
└────────┬───────────┘
▼
┌──────────────┐
│  Synthesizer  │  ← LLM combines data + KB into recommendation
│   (OpenAI)    │
└──────────────┘
│
▼
┌──────────────┐
│  Reflection   │  ← LLM verifies numbers and logic
│   (OpenAI)    │
└──────────────┘
│
▼
Final Recommendation
(summary + next best action + confidence)

Each box is a **LangGraph node**. Arrows are **edges** defining the execution flow. The shared **AgentState** (a TypedDict) acts as a clipboard passed between nodes — each node reads from it and writes its results to it.

## How It Works

Taking Query 1 as an example: *"Compare tactic performance for Cardiology vs Oncology in 2025Q2 and recommend where to shift 20% of Cardiology spend."*

1. **Router** sends the query to OpenAI, which extracts: `specialties: [Cardiology, Oncology]`, `quarters: [2025Q2]`, `action: both`
2. **Analytics Agent** sees two specialties → runs a comparison. Filters the CSV for each specialty in Q2, computes ROI/CTR/conversion rate per tactic, and pre-computes the spend shift (20% of $63,703 = $12,740, from Social at ROI 0.73 to HCP_Newsletter at ROI 3.56)
3. **Retriever Agent** searches the KB with synonym expansion, finds relevant guidance docs for both specialties
4. **Synthesizer** receives all data + KB docs, produces a structured recommendation grounded in the numbers
5. **Reflection** cross-checks the recommendation against raw data, verifies the math, and corrects any errors

3 OpenAI API calls per query. All data processing happens locally in Python.

## Design Choices and Rationale

### Why LangGraph?

LangGraph provides a graph-based orchestration framework where each agent is a node and the flow between them is defined by edges. For this project, the graph is linear (router → analytics → retriever → synthesizer → reflection), but the architecture is designed for extensibility. Adding a new agent (e.g., a forecasting agent) means adding one node and one edge — no restructuring.

In production, LangGraph also provides state persistence (resume interrupted workflows), checkpointing (save progress), and native support for conditional routing and parallel execution.

**Alternatives considered:**
- **Custom Python orchestration** — simpler for this scale, but loses the graph abstraction and production features
- **CrewAI** — higher-level agent framework, but less control over the state flow
- **LangChain agents** — more suited for single-agent tool-use patterns than multi-agent orchestration

### Why OpenAI gpt-4o-mini?

The system makes 3 LLM calls per query (routing, synthesis, reflection). gpt-4o-mini offers the best cost-to-performance ratio for these tasks — each call costs roughly $0.001 and responds in 1-2 seconds. The tasks (parameter extraction, summarization, verification) don't require the reasoning depth of larger models.

**Alternatives considered:**
- **gpt-4o** — more capable but 10x the cost, unnecessary for structured extraction
- **Claude (Anthropic)** — strong precision characteristics valuable in healthcare contexts; would be worth evaluating for production where recommendation accuracy is critical
- **Open-source models** — lower cost but require self-hosting infrastructure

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

LLM outputs are unpredictable. Pydantic catches malformed responses immediately rather than letting bad data flow through silently. It also makes the codebase self-documenting — reading the schemas tells you exactly what each component expects and returns.

### Why keyword search with synonym expansion?

The knowledge base has 4 documents. A vector database (Pinecone, FAISS) with embedding-based search would be overengineered at this scale. Simple keyword overlap with a synonym map handles the core matching needs:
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

A core design principle: **LLMs should do language, code should do math.**

Early testing revealed that the LLM would sometimes miscompute spend percentages or misidentify the most stable tactic when given raw numbers. The fix was to compute critical answers in Python and pass them as pre-formatted results:

- **Spend shift**: Python calculates 20% of total spend, identifies worst/best ROI tactics, builds the recommendation string
- **ROI stability**: Python computes variance per tactic across quarters, sorts by variance, labels the ranking

The LLM then focuses on what it's good at — writing a natural language summary around these pre-computed facts.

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
- **Hardcoded spend percentage**: The spend shift analysis assumes 20%. A production system would extract the percentage from the query dynamically.
- **No conversation memory**: Each query is independent. A production system could maintain session context for follow-up questions.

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
medscape_agent/
├── agents/
│   ├── controller.py       # LangGraph orchestration, OpenAI routing/synthesis/reflection
│   ├── analytics.py        # Data analysis agent (comparison, stability, trends)
│   └── retriever.py        # KB search agent
├── tools/
│   ├── data_tools.py       # CSV filtering, ROI calculation, stability, trends
│   └── kb_tools.py         # Knowledge base search with synonym expansion
├── models/
│   └── schemas.py          # Pydantic validation schemas (8 models)
├── data/
│   ├── campaign_performance.csv
│   ├── kb_documents.jsonl
│   └── sample_queries.txt
├── main.py                 # Entry point — loads queries and runs pipeline
├── requirements.txt
├── .env.example
└── README.md