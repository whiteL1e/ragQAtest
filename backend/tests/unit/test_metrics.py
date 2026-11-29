import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from eval.metrics import (  # noqa: E402
    answer_citation_accuracy,
    citation_precision,
    mrr,
    recall_at_k,
    refusal_accuracy,
)


def test_recall_at_k():
    assert recall_at_k(["x", "a", "b"], ["a"], k=5) == 1.0
    assert recall_at_k(["a"], ["a"], k=0) == 0.0
    assert recall_at_k(["x", "y"], ["a"]) == 0.0
    assert recall_at_k(["a"], []) == 0.0


def test_mrr():
    assert mrr(["x", "a"], ["a"]) == 0.5
    assert mrr(["a"], ["a"]) == 1.0
    assert mrr(["x"], ["a"]) == 0.0


def test_citation_precision():
    assert citation_precision([True, False, True]) == 2 / 3
    assert citation_precision([{"supported": True}, {"supported": False}]) == 0.5
    assert citation_precision([]) == 0.0


def test_answer_citation_accuracy():
    assert answer_citation_accuracy([[True, True], [True, False], [True]]) == 2 / 3
    assert answer_citation_accuracy([]) == 0.0


def test_refusal_accuracy():
    assert refusal_accuracy([(True, True), (True, False)]) == 0.5
    assert refusal_accuracy([]) == 0.0
