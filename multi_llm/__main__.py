"""Command-line entry point for demonstration purposes."""

from __future__ import annotations

from . import build_default_framework


def main() -> None:
    framework = build_default_framework()
    sample_query = "Design a responsible AI adoption plan for a mid-sized healthcare provider."
    result = framework.run(sample_query)
    print("=== Combined Response ===")
    print(result.response)
    print("\n=== Routing Notes ===")
    print(result.decision.rationale)


if __name__ == "__main__":
    main()
