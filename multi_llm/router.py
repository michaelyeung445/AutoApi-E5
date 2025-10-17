"""Routing logic that compares model outputs and synthesises the final message."""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence

from .types import RoutingDecision, StageResult
from .utils import extract_keywords, join_with_and, normalize_whitespace


class ResponseRouter:
    """Scores model outputs and orchestrates the final synthesis."""

    def __init__(self, *, top_k: int = 3) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        self.top_k = top_k

    def route(self, stage_results: Sequence[StageResult]) -> RoutingDecision:
        if not stage_results:
            raise ValueError("stage_results cannot be empty")
        scores = {result.model: self._score_result(result) for result in stage_results}
        ranking = sorted(scores, key=scores.get, reverse=True)
        selected = ranking[: self.top_k]
        rationale = self._compose_rationale(selected, scores, {res.model: res for res in stage_results})
        return RoutingDecision(ranking=ranking, scores=scores, rationale=rationale, selected=selected)

    def build_combined_response(
        self,
        decision: RoutingDecision,
        refined_results: Mapping[str, StageResult],
    ) -> str:
        if not decision.selected:
            raise ValueError("decision must select at least one model")
        sections: List[str] = []
        for index, model in enumerate(decision.selected):
            result = refined_results[model]
            heading = "Primary synthesis" if index == 0 else "Supporting insight"
            sections.append(f"{heading} [{model}]: {result.content}")
            sections.append(f"Reasoning path [{model}]: {result.reasoning}")
        remaining = [model for model in refined_results.keys() if model not in decision.selected]
        if remaining:
            fragments = []
            for model in remaining:
                result = refined_results[model]
                keywords = result.metadata.get("keywords", []) if result.metadata else []
                fragments.append(
                    f"{model} surfaces {join_with_and(keyword.title() for keyword in keywords[:2]) or 'complementary nuances'}"
                )
            sections.append("Additional perspectives: " + "; ".join(fragments))
        composite_keywords = self._aggregate_keywords(refined_results.values(), limit=4)
        if composite_keywords:
            sections.append(
                "Consensus focal points: " + join_with_and(keyword.title() for keyword in composite_keywords)
            )
        conclusion = (
            "Unified directive: blend the lead model's structured synthesis with the supporting insights to "
            "produce an actionable, evidence-aware response."
        )
        sections.append(conclusion)
        return "\n\n".join(normalize_whitespace(section) for section in sections if section)

    def _score_result(self, result: StageResult) -> float:
        keyword_bonus = 0.05 * len(result.metadata.get("keywords", [])) if result.metadata else 0.0
        strength_bonus = 0.1 * len(result.strengths)
        coverage = len(result.content.split())
        coverage_bonus = min(0.3, coverage * 0.01)
        return round(result.confidence * 0.5 + keyword_bonus + strength_bonus + coverage_bonus, 4)

    def _compose_rationale(
        self,
        selected: Sequence[str],
        scores: Mapping[str, float],
        lookup: Mapping[str, StageResult],
    ) -> str:
        fragments: List[str] = []
        for model in selected:
            result = lookup[model]
            keywords = result.metadata.get("keywords", []) if result.metadata else []
            keyword_text = join_with_and(keyword.title() for keyword in keywords[:2]) or "diverse angles"
            fragments.append(
                f"{model} ranked high ({scores[model]:.2f}) for depth on {keyword_text}"
            )
        return normalize_whitespace("; ".join(fragments))

    def _aggregate_keywords(self, results: Iterable[StageResult], *, limit: int) -> List[str]:
        aggregate: List[str] = []
        for result in results:
            aggregate.extend(result.metadata.get("keywords", []) if result.metadata else [])
            aggregate.extend(extract_keywords(result.content, limit=limit))
        # Deduplicate while preserving order
        seen = set()
        ordered: List[str] = []
        for keyword in aggregate:
            if keyword in seen:
                continue
            seen.add(keyword)
            ordered.append(keyword)
            if len(ordered) >= limit:
                break
        return ordered
