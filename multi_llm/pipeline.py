"""Pipeline orchestration for the multi-LLM deep research workflow."""

from __future__ import annotations

from typing import List, MutableMapping, Sequence

from .clients import BaseLLMClient, Gemini25ProClient, GPT5Client, Sonnet45Client
from .router import ResponseRouter
from .search import SearchTool, build_default_search_tool
from .types import FrameworkOutput, StageResult


class DeepResearchFramework:
    """Coordinates multiple LLM clients, search, and routing."""

    def __init__(
        self,
        *,
        clients: Sequence[BaseLLMClient],
        search_tool: SearchTool | None = None,
        router: ResponseRouter | None = None,
    ) -> None:
        if not clients:
            raise ValueError("At least one LLM client is required")
        self.clients: List[BaseLLMClient] = list(clients)
        self.search_tool = search_tool or build_default_search_tool()
        self.router = router or ResponseRouter()

    def run(self, query: str) -> FrameworkOutput:
        """Execute the deep research loop for the provided query."""

        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string")
        initial_results: MutableMapping[str, StageResult] = {}
        for client in self.clients:
            initial_results[client.name] = client.analyze(query)
        search_results = list(self.search_tool.search(query, tuple(initial_results.values())))
        refined_results: MutableMapping[str, StageResult] = {}
        for client in self.clients:
            refined_results[client.name] = client.refine(query, initial_results[client.name], search_results)
        decision = self.router.route(list(refined_results.values()))
        response = self.router.build_combined_response(decision, refined_results)
        return FrameworkOutput(
            response=response,
            decision=decision,
            initial_results=dict(initial_results),
            refined_results=dict(refined_results),
            search_results=search_results,
        )


def build_default_framework(
    *,
    search_tool: SearchTool | None = None,
    router: ResponseRouter | None = None,
) -> DeepResearchFramework:
    """Construct the default deep research framework with all three clients."""

    clients: Sequence[BaseLLMClient] = (
        GPT5Client(),
        Gemini25ProClient(),
        Sonnet45Client(),
    )
    return DeepResearchFramework(
        clients=clients,
        search_tool=search_tool or build_default_search_tool(),
        router=router or ResponseRouter(),
    )
