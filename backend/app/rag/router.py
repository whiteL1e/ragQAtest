"""Query-type routing weights."""

from __future__ import annotations

from dataclasses import dataclass, field

QUERY_TYPES = ("factoid", "comparison", "exact", "chitchat")

_ROUTES: dict[str, dict[str, float]] = {
    "factoid": {"dense": 1.0, "sparse": 1.0, "exact": 0.8},
    "comparison": {"dense": 1.0, "sparse": 1.0, "exact": 0.6},
    "exact": {"dense": 0.6, "sparse": 1.0, "exact": 1.5},
}


@dataclass
class RoutePlan:
    query_type: str
    channel_weights: dict[str, float] = field(default_factory=dict)
    use_sub_queries: bool = False
    retrieve: bool = True


class QueryRouter:
    def route(self, query_type: str | None) -> RoutePlan:
        normalized = (query_type or "factoid").lower()
        if normalized not in QUERY_TYPES:
            normalized = "factoid"
        if normalized == "chitchat":
            return RoutePlan(query_type="chitchat", channel_weights={}, retrieve=False)
        return RoutePlan(
            query_type=normalized,
            channel_weights=dict(_ROUTES[normalized]),
            use_sub_queries=normalized == "comparison",
            retrieve=True,
        )
