from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum

class BrandArea(str, Enum):
    """The three therapeutic specialties in our dataset."""
    CARDIOLOGY = "Cardiology"
    ONCOLOGY = "Oncology"
    ENDOCRINOLOGY = "Endocrinology"


class Tactic(str, Enum):
    """The five marketing tactics available."""
    EMAIL = "Email"
    DISPLAY = "Display"
    WEBINAR = "Webinar"
    HCP_NEWSLETTER = "HCP_Newsletter"
    SOCIAL = "Social"


class Quarter(str, Enum):
    """Available quarters in the dataset."""
    Q1_2025 = "2025Q1"
    Q2_2025 = "2025Q2"
    Q3_2025 = "2025Q3"

class AgentAction(str, Enum):
    """Which agent(s) the controller decides to invoke."""
    ANALYTICS_ONLY = "analytics_only"
    RETRIEVER_ONLY = "retriever_only"
    BOTH = "both"


class RoutingDecision(BaseModel):
    """The controller's plan after reading the user query."""
    action: AgentAction = Field(description="Which agent(s) to call")
    specialties: list[str] = Field(description="Therapeutic areas mentioned in the query")
    quarters: list[str] = Field(default=[], description="Quarters mentioned, if any")
    tactics: list[str] = Field(default=[], description="Specific tactics mentioned, if any")
    reasoning: str = Field(description="Why this routing was chosen")


class TacticMetrics(BaseModel):
    """Computed metrics for a single tactic within a specialty/quarter."""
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
    """What the Analytics Agent returns to the controller."""
    specialty: str
    quarter: Optional[str] = None
    metrics: list[TacticMetrics]
    summary: str = Field(description="2-3 sentence summary of what the data shows")

class KBDocument(BaseModel):
    """A single knowledge base document with its relevance score."""
    doc_id: str
    title: str
    text: str
    relevance_score: float = Field(description="How relevant this doc is to the query (0-1)")


class RetrieverResult(BaseModel):
    """What the Retriever Agent returns - relevant KB documents."""
    documents: list[KBDocument]
    summary: str = Field(description="Brief summary of what the KB guidance says")


class Recommendation(BaseModel):
    """The final structured output — this is what the assignment asks for."""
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
    """The reflection agent's self-check on the recommendation."""
    is_valid: bool = Field(description="Whether the recommendation is consistent with data")
    issues: list[str] = Field(default=[], description="Any issues found")
    revised_recommendation: Optional[Recommendation] = Field(
        default=None,
        description="Corrected recommendation if issues were found"
    )