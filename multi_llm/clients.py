"""Client definitions for GPT-5, Gemini 2.5 Pro, and Sonnet 4.5."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, List, Sequence

from .types import SearchResult, StageResult
from .utils import extract_keywords, join_with_and, normalize_whitespace, unique_preserve_order


class BaseLLMClient(ABC):
    """Common scaffold for multi-stage LLM interactions."""

    def __init__(self, name: str, persona: str, focus_areas: Sequence[str]) -> None:
        if not name:
            raise ValueError("Client name must be provided")
        self.name = name
        self.persona = persona
        self.focus_areas = list(focus_areas)

    def analyze(self, query: str) -> StageResult:
        keywords = extract_keywords(query, limit=6)
        content = normalize_whitespace(self._analysis_body(query, keywords))
        reasoning = normalize_whitespace(
            self._reasoning_trace(
                query=query,
                keywords=keywords,
                stage="analysis",
                search_results=(),
            )
        )
        return StageResult(
            model=self.name,
            stage="analysis",
            content=content,
            reasoning=reasoning,
            strengths=self._strengths(keywords),
            weaknesses=self._weaknesses(stage="analysis"),
            confidence=self._confidence(stage="analysis", keywords=keywords, search_results=()),
            metadata={
                "keywords": keywords,
                "persona": self.persona,
                "analysis_frame": self.persona,
            },
        )

    def refine(
        self,
        query: str,
        previous: StageResult,
        search_results: Iterable[SearchResult],
    ) -> StageResult:
        search_results = list(search_results)
        previous_keywords = previous.metadata.get("keywords", []) if previous.metadata else []
        search_keywords = extract_keywords(" ".join(sr.summary for sr in search_results), limit=6)
        combined_keywords = unique_preserve_order(list(previous_keywords) + search_keywords)
        if not combined_keywords:
            combined_keywords = extract_keywords(query, limit=6)
        content = normalize_whitespace(
            self._refinement_body(
                query=query,
                keywords=combined_keywords,
                previous=previous,
                search_results=search_results,
            )
        )
        reasoning = normalize_whitespace(
            self._reasoning_trace(
                query=query,
                keywords=combined_keywords,
                stage="refinement",
                search_results=search_results,
            )
        )
        metadata = {
            "keywords": combined_keywords,
            "persona": self.persona,
            "search_topics": [sr.topic for sr in search_results],
            "analysis_frame": previous.metadata.get("analysis_frame") if previous.metadata else self.persona,
            "previous_stage_content": previous.content,
        }
        return StageResult(
            model=self.name,
            stage="refinement",
            content=content,
            reasoning=reasoning,
            strengths=self._strengths(combined_keywords),
            weaknesses=self._weaknesses(stage="refinement"),
            confidence=self._confidence(
                stage="refinement",
                keywords=combined_keywords,
                search_results=search_results,
            ),
            metadata=metadata,
        )

    @abstractmethod
    def _analysis_body(self, query: str, keywords: Sequence[str]) -> str:
        """Return the primary analysis text."""

    @abstractmethod
    def _refinement_body(
        self,
        query: str,
        keywords: Sequence[str],
        previous: StageResult,
        search_results: Sequence[SearchResult],
    ) -> str:
        """Return the refinement-stage text."""

    def _reasoning_trace(
        self,
        *,
        query: str,
        keywords: Sequence[str],
        stage: str,
        search_results: Sequence[SearchResult],
    ) -> str:
        focuses = [self._focus_area(i) for i in range(3)]
        steps = [
            f"Decode intent via {focuses[0]}",
            f"Model opportunity space with {focuses[1]}",
            f"Forecast downstream effects by applying {focuses[2]}",
        ]
        if search_results:
            topics = join_with_and(sr.topic for sr in search_results[:3])
            if topics:
                steps.append(f"Fuse external evidence from {topics}")
        if keywords:
            steps.append(
                "Prioritise actionable levers around "
                f"{join_with_and(keyword.title() for keyword in keywords[:3])}"
            )
        steps.append("Formulate response emphasising clarity and next steps")
        return " -> ".join(filter(None, steps))

    def _confidence(
        self,
        *,
        stage: str,
        keywords: Sequence[str],
        search_results: Sequence[SearchResult],
    ) -> float:
        base = 0.58 + 0.04 * min(len(keywords), 5)
        if stage == "refinement":
            base += 0.08
            base += 0.03 * min(len(search_results), 4)
        return round(min(base, 0.98), 3)

    def _weaknesses(self, *, stage: str) -> List[str]:
        items = ["Requires validation with authoritative domain sources"]
        if stage == "analysis":
            items.append("Preliminary pass pending evidence-backed refinement")
        else:
            items.append("Synthesis benefits from expert review before execution")
        return items

    def _strengths(self, keywords: Sequence[str]) -> List[str]:
        extras = [f"Structured coverage of {keyword}" for keyword in keywords[:2]]
        return unique_preserve_order(list(self.focus_areas) + extras)

    def _focus_area(self, index: int) -> str:
        if index < len(self.focus_areas):
            return self.focus_areas[index]
        return "adaptive reasoning"


class PseudoLLMClient(BaseLLMClient):
    """Deterministic client that simulates model personas."""

    def __init__(
        self,
        *,
        name: str,
        persona: str,
        focus_areas: Sequence[str],
        analysis_frame: str,
        refine_focus: str,
        voice: str,
    ) -> None:
        super().__init__(name=name, persona=persona, focus_areas=focus_areas)
        self.analysis_frame = analysis_frame
        self.refine_focus = refine_focus
        self.voice = voice

    def _analysis_body(self, query: str, keywords: Sequence[str]) -> str:
        checkpoints = self._checkpoints(keywords)
        pillars = join_with_and(keyword.title() for keyword in keywords[:3]) or "core intent"
        focus = join_with_and(self.focus_areas[:2]) or "broad insight synthesis"
        return (
            f"{self.voice} lens: {self.analysis_frame}. "
            f"For '{query}', the model identifies {pillars} as pivotal themes while "
            f"anchoring on {focus}. Exploration checkpoints: {checkpoints}."
        )

    def _refinement_body(
        self,
        query: str,
        keywords: Sequence[str],
        previous: StageResult,
        search_results: Sequence[SearchResult],
    ) -> str:
        checkpoints = self._checkpoints(keywords)
        evidence = join_with_and(sr.topic.title() for sr in search_results[:3]) or "the original hypothesis space"
        recommendations = self._recommendations(keywords, search_results)
        return (
            f"{self.voice} refinement emphasises {self.refine_focus}. "
            f"Integrates evidence on {evidence} to stress-test the initial framing of '{query}'. "
            f"Updated checkpoints: {checkpoints}. Recommended actions: {recommendations}."
        )

    def _checkpoints(self, keywords: Sequence[str]) -> str:
        items = [f"{idx + 1}. {keyword.title()} impact" for idx, keyword in enumerate(keywords[:3])]
        if not items:
            items = ["1. Clarify scope", "2. Collect domain signals", "3. Evaluate stakeholder impact"]
        return "; ".join(items)

    def _recommendations(
        self,
        keywords: Sequence[str],
        search_results: Sequence[SearchResult],
    ) -> str:
        if not keywords:
            return "Sequence experiments and capture new evidence"
        recs: List[str] = []
        for idx, keyword in enumerate(keywords[:3]):
            if search_results:
                reference = search_results[idx % len(search_results)]
                recs.append(
                    f"Validate {keyword.title()} against {reference.topic} findings"
                )
            else:
                recs.append(f"Prototype around {keyword.title()} and measure outcomes")
        return "; ".join(recs)


class GPT5Client(PseudoLLMClient):
    """Systems-level strategist persona for GPT-5."""

    def __init__(self) -> None:
        super().__init__(
            name="gpt-5",
            persona="systems-level strategist",
            focus_areas=[
                "systems thinking",
                "causal inference layering",
                "counterfactual stress-testing",
            ],
            analysis_frame="creates a hypothesis map linking incentives, constraints, and emergent behaviour",
            refine_focus="iterative causal modelling with scenario simulation",
            voice="Analytical",
        )


class Gemini25ProClient(PseudoLLMClient):
    """Multimodal synthesis persona for Gemini 2.5 Pro."""

    def __init__(self) -> None:
        super().__init__(
            name="gemini-2.5-pro",
            persona="multimodal signal synthesiser",
            focus_areas=[
                "knowledge graph alignment",
                "signal detection across modalities",
                "context-aware benchmarking",
            ],
            analysis_frame="expands a high-dimensional knowledge graph to cross-validate weak and strong signals",
            refine_focus="evidence-weighted blending of qualitative and quantitative insights",
            voice="Multimodal",
        )


class Sonnet45Client(PseudoLLMClient):
    """Deliberative communicator persona for Sonnet 4.5."""

    def __init__(self) -> None:
        super().__init__(
            name="sonnet-4.5",
            persona="deliberative narrative architect",
            focus_areas=[
                "stakeholder alignment",
                "narrative framing",
                "risk-informed planning",
            ],
            analysis_frame="constructs coherent narratives that balance ambition with operational constraints",
            refine_focus="audience-tailored synthesis with explicit risk and opportunity balance",
            voice="Deliberative",
        )
