from app.rag.router import QueryRouter


def test_factoid_weights():
    plan = QueryRouter().route("factoid")
    assert plan.retrieve is True
    assert plan.channel_weights == {"dense": 1.0, "sparse": 1.0, "exact": 0.8}
    assert plan.use_sub_queries is False


def test_exact_weights():
    plan = QueryRouter().route("exact")
    assert plan.channel_weights["exact"] == 1.5
    assert plan.channel_weights["dense"] == 0.6


def test_comparison_uses_sub_queries():
    plan = QueryRouter().route("comparison")
    assert plan.use_sub_queries is True


def test_chitchat_skips_retrieval():
    plan = QueryRouter().route("chitchat")
    assert plan.retrieve is False
    assert plan.channel_weights == {}


def test_unknown_type_falls_back_to_factoid():
    plan = QueryRouter().route("weird")
    assert plan.query_type == "factoid"
    assert plan.channel_weights["dense"] == 1.0
