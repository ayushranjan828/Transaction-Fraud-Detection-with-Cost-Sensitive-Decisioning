"""Pydantic request/response models."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

V_FEATURES = [f"V{i}" for i in range(1, 29)]

_BaseTransaction = create_model(
    "_BaseTransaction",
    __config__=ConfigDict(extra="forbid", allow_inf_nan=False),   # NaN/inf break scoring and JSONB storage
    transaction_id=(Optional[str], Field(None, max_length=64, description="Optional; generated if omitted")),
    Time=(float, Field(..., ge=0, description="Seconds since the first transaction in the stream")),
    Amount=(float, Field(..., ge=0, description="Transaction amount")),
    **{v: (Optional[float], Field(None, description="Anonymised PCA feature; 0 if omitted")) for v in V_FEATURES},
    actual_class=(Optional[int], Field(None, ge=0, le=1,
                                       description="Known outcome (0 genuine, 1 fraud). Not used for scoring; "
                                                   "only to measure decisions against ground truth.")),
)


class Transaction(_BaseTransaction):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={"example": {"Time": 10000, "Amount": 2500, "V1": -1.2, "V2": 0.8}},
    )


Decision = Literal["APPROVE", "REVIEW", "BLOCK"]
RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]
Verdict = Literal["GENUINE", "SUSPICIOUS", "FRAUD"]


class Factor(BaseModel):
    feature: str
    description: str
    value: float
    contribution: float = Field(..., description="SHAP value in log-odds; > 0 raises fraud risk")
    effect: Literal["raises fraud risk", "lowers fraud risk"]


class Zone(BaseModel):
    action: Decision
    p_from: float
    p_to: float


class DecisionBasis(BaseModel):
    zones: list[Zone] = Field(..., description="Probability ranges where each action is cheapest for this amount")
    reasons: list[str]
    margin: float = Field(..., description="Expected cost of the runner-up action minus the chosen one")
    runner_up: Optional[Decision]


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    verdict: Verdict
    decision: Decision
    risk_level: RiskLevel
    expected_costs: dict[str, float]
    expected_cost: float
    decision_basis: DecisionBasis
    top_factors: list[Factor]
    defaulted_features: list[str]
    latency_ms: float
    model_version: str


class Explanation(BaseModel):
    transaction_id: str
    fraud_probability: float
    verdict: Verdict
    decision: Decision
    risk_level: RiskLevel
    amount: float
    time: float
    actual_class: Optional[int]
    outcome: Optional[str]
    expected_costs: dict[str, float]
    decision_basis: DecisionBasis
    context: dict[str, float] = Field(..., description="Engineered behavioural features the model saw")
    base_value: float = Field(..., description="Model's average output (log-odds)")
    units: str = "log-odds"
    factors: list[Factor]
    defaulted_features: list[str]
    summary: str
    note: str = "SHAP explains model behaviour, not the actual cause of fraud."


class TransactionRecord(BaseModel):
    transaction_id: str
    time: float
    amount: float
    fraud_probability: float
    verdict: Verdict
    decision: Decision
    risk_level: RiskLevel
    expected_cost: float
    expected_costs: dict[str, float]
    actual_class: Optional[int]
    outcome: Optional[str]
    latency_ms: float
    scored_at: str
    source: str


class SimulateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int = Field(200, ge=1, le=5000, description="How many test-period transactions to replay")
    fraud_share: float = Field(0.1, ge=0, le=1, description="Share of known frauds in the sample "
                                                             "(real test-set rate is ~0.13%)")
    seed: Optional[int] = None


class InsightRequest(BaseModel):
    """Which dashboard page to summarise, with the same settings the page is showing."""
    model_config = ConfigDict(extra="forbid")
    page: Literal["overview", "analytics", "performance", "costs", "explainability", "monitoring"]
    threshold: float = Field(0.5, ge=0, le=1)
    fp_cost: Optional[float] = Field(None, ge=0)
    review_cost: Optional[float] = Field(None, ge=0)
    min_fn_cost: Optional[float] = Field(None, ge=0)
    use_review: Optional[bool] = None
    windows: int = Field(4, ge=2, le=12)
    simulate_shift: bool = False
