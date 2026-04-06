from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


class AgentAction(str, Enum):
    ANALYTICS_ONLY = "analytics_only"
    RETRIEVER_ONLY = "retriever_only"
    BOTH = "both"


class RoutingDecision(BaseModel):
    action: AgentAction = Field(description="Which agent to call")
    specialties: list[str] = Field(description="specialities areas mentioned in the query")
    quarters: list[str] = Field(default=[], description="Quarters mentioned")
    tactics: list[str] = Field(default=[], description="Specific tactics mentioned")
    spend_shift_pct: Optional[float] = Field(default=None, description="Percentage to shift if mentioned, e.g. 20 for 20%")
    reasoning: str = Field(description="Why this routing was chosen")


class TacticMetrics(BaseModel):
    tactic: str
    spend: float
    revenue: float
    impressions: int
    clicks: int
    conversions: int
    roi: float = Field(description="revenue / spend")
    ctr: float = Field(description="clicks / impressions")
    conversion_rate: float = Field(description="conversions / clicks")
    cost_per_conversion: float = Field(description="spend / conversions")


class AnalyticsResult(BaseModel):
    specialty: str
    quarter: Optional[str] = None
    metrics: list[TacticMetrics]

class KBDocument(BaseModel):
    doc_id: str
    title: str
    text: str
    relevance_score: float = Field(description="How relevant this doc is to the query (0 to 1)")


class RetrieverResult(BaseModel):
    query_used: str
    documents: list[KBDocument]

# final o/p
class Recommendation(BaseModel):
    summary: str = Field(description="2-3 sentence summary combining data and KB insights")
    next_best_action: str = Field(description="Specific actionable recommendation")
    supporting_metrics: Optional[list[dict]] = Field(
        default=None,
        description="Key metrics that support the recommendation"
    )
    kb_references: Optional[list[str]] = Field(
        default=None,
        description="KB document titles that informed the recommendation"
    )
    confidence: Optional[str] = Field(
        default=None,
        description="How confident the system is in this recommendation"
    )

class ReflectionResult(BaseModel):
    is_valid: bool = Field(description="Whether the recommendation is consistent with data")
    issues: list[str] = Field(default=[], description="Any issues found")
    summary: str = Field(description="Corrected or original summary")
    next_best_action: str = Field(description="Corrected or original action")
    confidence: str = Field(description="high/medium/low")