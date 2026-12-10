"""Pydantic schemas: input, sanitized payload, agent output and the JSONL trace record."""
from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ResolutionCode(str, Enum):
    AUTO_POST_BANK_FEE = "AUTO_POST_BANK_FEE"
    ACH_RETURN_REVERSAL = "ACH_RETURN_REVERSAL"
    TIMING_CUTOFF_WAIT = "TIMING_CUTOFF_WAIT"
    FX_SPREAD_ADJUSTMENT = "FX_SPREAD_ADJUSTMENT"
    MANUAL_TRANSPOSITION_FIX = "MANUAL_TRANSPOSITION_FIX"
    DUPLICATE_VOID = "DUPLICATE_VOID"
    # Escape hatch so the agent is never forced to guess when evidence is genuinely thin.
    UNRESOLVED_MANUAL_REVIEW = "UNRESOLVED_MANUAL_REVIEW"


class RawMismatch(BaseModel):
    """An unreconciled bank-to-ledger mismatch as received (may contain PII). Local only."""

    model_config = ConfigDict(extra="ignore")

    mismatch_id: str
    rail: str
    return_code: Optional[str] = None
    bank_amount: float
    ledger_amount: float
    bank_post_date: date
    ledger_entry_date: date
    bank_memo: Optional[str] = None
    ledger_memo: Optional[str] = None
    counterparty: Optional[str] = None
    analyst_note: Optional[str] = None
    # Hidden answer key (evaluation only). Stripped by the sanitizer.
    expected_resolution_code: Optional[str] = None
    scenario_tag: Optional[str] = None


class ForensicFlags(BaseModel):
    signed_delta: float
    abs_delta: float
    pct_variance: Optional[float] = None
    day_offset: int
    is_weekend_bridge: bool
    is_divisible_by_9: bool
    is_sign_inverted: bool


class SanitizedPayload(BaseModel):
    """Exactly what is allowed to reach the LLM."""

    mismatch_id: str
    rail: str
    return_code: Optional[str] = None
    bank_amount: float
    ledger_amount: float
    bank_post_date: str
    ledger_entry_date: str
    bank_memo: Optional[str] = None
    ledger_memo: Optional[str] = None
    counterparty: Optional[str] = None
    analyst_note: Optional[str] = None
    forensics: ForensicFlags


class AgentOutput(BaseModel):
    """The validated final answer. Also used as Gemini's response_schema."""

    mismatch_id: str = Field(description="Echo the mismatch_id from the input.")
    matched_case_ids: list[str] = Field(
        description="1-3 historical case_ids (e.g. HIST-012) that best support the resolution."
    )
    resolution_code: ResolutionCode = Field(description="The single best resolution code.")
    gl_adjustment_action: str = Field(
        description="Concrete general-ledger action to take, including the amount where relevant."
    )
    confidence_score: float = Field(description="Confidence between 0.0 and 1.0.")
    justification: str = Field(
        description="2-4 sentences citing the forensic flags and retrieved evidence. If an analyst note "
        "was overruled by hard evidence, say so explicitly."
    )

    @field_validator("confidence_score")
    @classmethod
    def _clamp(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))

    @field_validator("matched_case_ids")
    @classmethod
    def _top3(cls, v: list[str]) -> list[str]:
        return list(v)[:3]


class AgentOutputV2(AgentOutput):
    """Used as response_schema when `citation_check` is on. Identical to AgentOutput except that the
    schema text no longer asks for 1-3 citations unconditionally, which in V1 invited invented IDs."""

    matched_case_ids: list[str] = Field(
        description="Up to 3 historical case_ids (e.g. HIST-012) that appeared in tool results and support "
        "the resolution. Use an empty list if no tool result contained a supporting case. Never invent IDs."
    )


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    candidates_tokens: int = 0
    total_tokens: int = 0
    thoughts_tokens: int = 0


class ToolCallRecord(BaseModel):
    turn: int | str   # 1..4, or "final_synthesis"
    tool_name: str
    tool_input: dict[str, Any]
    tool_output: Any
    latency_ms: float
    call_id: Optional[str] = None
    tool_output_chars: Optional[int] = None   # size of the payload the LLM saw
    compacted: bool = False


class StepRecord(BaseModel):
    """One LLM call. `turn` is 1..4 for tool-calling turns, or 'final_synthesis'."""

    turn: int | str
    kind: str
    model_text: str = ""
    requested_tools: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class TraceLog(BaseModel):
    """One self-contained line of logs/runs_<version>.jsonl."""

    model_config = ConfigDict(extra="allow")

    run_id: str
    timestamp_utc: str
    version: str
    model: str
    raw_input: dict[str, Any]
    sanitized_input_sent_to_llm: Optional[dict[str, Any]] = None
    redactions_applied: list[str] = Field(default_factory=list)
    agent_plan: str = ""
    steps: list[StepRecord] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    final_output: Optional[dict[str, Any]] = None
    expected_resolution_code: Optional[str] = None
    matched_expected: Optional[bool] = None
    features: list[str] = Field(default_factory=list)   # V2 feature flags active for this run
    citation_check: Optional[dict[str, Any]] = None      # present when `citation_check` is on
    agent_plan_note: Optional[str] = None
    total_duration_sec: float = 0.0
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    error: Optional[dict[str, str]] = None
