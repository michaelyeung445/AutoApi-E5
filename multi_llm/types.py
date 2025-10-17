"""Shared dataclasses for the multi-LLM framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class SearchResult:
    """Represents a synthesized search snippet used during refinement."""

    topic: str
    summary: str
    weight: float = 1.0


@dataclass
class StageResult:
    """Structured response captured at a given stage of the pipeline."""

    model: str
    stage: str
    content: str
    reasoning: str
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)
    confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RoutingDecision:
    """Decision emitted by the router after comparing model outputs."""

    ranking: List[str]
    scores: Dict[str, float]
    rationale: str
    selected: List[str]


@dataclass
class FrameworkOutput:
    """Final payload returned by the deep research framework."""

    response: str
    decision: RoutingDecision
    initial_results: Dict[str, StageResult]
    refined_results: Dict[str, StageResult]
    search_results: List[SearchResult]
