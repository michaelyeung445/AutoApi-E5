"""Search abstraction used during the refinement stage."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping, Sequence

from .types import SearchResult, StageResult
from .utils import extract_keywords, join_with_and, unique_preserve_order


class SearchTool(ABC):
    """Abstract search provider."""

    @abstractmethod
    def search(self, query: str, stage_results: Sequence[StageResult]) -> Sequence[SearchResult]:
        """Return search snippets for the provided query."""


class KeywordSearchTool(SearchTool):
    """Simple keyword-driven search synthesiser."""

    def __init__(
        self,
        knowledge_base: Mapping[str, str] | None = None,
        *,
        max_items: int = 7,
    ) -> None:
        self.knowledge_base = {key.lower(): value for key, value in (knowledge_base or {}).items()}
        self.max_items = max_items

    def search(self, query: str, stage_results: Sequence[StageResult]) -> Sequence[SearchResult]:
        query_keywords = extract_keywords(query, limit=self.max_items)
        stage_keywords = []
        for result in stage_results:
            stage_keywords.extend(extract_keywords(result.content, limit=3))
        keywords = unique_preserve_order([key.lower() for key in query_keywords + stage_keywords])
        snippets: list[SearchResult] = []
        for index, keyword in enumerate(keywords[: self.max_items]):
            summary = self.knowledge_base.get(keyword)
            if summary is None:
                summary = (
                    f"Investigate {keyword} with emphasis on benchmark data, comparable case studies, "
                    f"and contrarian perspectives."
                )
            weight = max(0.3, 1.0 - index * 0.1)
            snippets.append(SearchResult(topic=keyword, summary=summary, weight=weight))
        if not snippets:
            snippets.append(
                SearchResult(
                    topic="primary-research",
                    summary=(
                        "Initiate baseline research to gather quantitative metrics, "
                        "expert testimony, and implementation precedents."
                    ),
                    weight=0.6,
                )
            )
        return snippets


DEFAULT_KNOWLEDGE_BASE: Mapping[str, str] = {
    "alignment": "Alignment: catalogue stakeholders, surface conflicting incentives, and design shared success metrics.",
    "scalability": "Scalability: review architectural bottlenecks, funding runway, and phased deployment playbooks.",
    "benchmark": "Benchmark: compare against industry leaders, emerging challengers, and historical inflection points.",
    "risk": "Risk: map regulatory exposure, operational fragility, and contingency triggers.",
    "governance": "Governance: define decision rights, transparency cadences, and escalation paths.",
    "experimentation": "Experimentation: outline testable hypotheses, instrumentation plans, and learning loops.",
}


def build_default_search_tool() -> SearchTool:
    """Factory that returns the default keyword-driven search tool."""

    return KeywordSearchTool(knowledge_base=DEFAULT_KNOWLEDGE_BASE)
