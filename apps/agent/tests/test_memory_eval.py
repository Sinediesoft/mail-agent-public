import math

import pytest

from agent.core.memory_eval import Mail, Question, Score, example_scores, parse_set, pick, score


def sc(t, hit, leaks):
    return Score(t, hit, leaks, (), (), 0)


def test_pick_takes_middle_of_longest_passing_run():
    scores = [sc(0.50, 0.95, 2), sc(0.55, 0.90, 0), sc(0.60, 0.90, 0), sc(0.65, 0.86, 0), sc(0.70, 0.80, 0),
              sc(0.75, 0.90, 0)]
    assert pick(scores) == 0.60
    assert pick([sc(0.5, 0.9, 1), sc(0.6, 0.8, 0)]) is None


def test_score_counts_misses_leaks_and_extras():
    questions = [Question("a", frozenset({"x", "y"})), Question("b", frozenset({"z"})), Question("c", frozenset())]
    got = {"a": {"x"}, "b": {"z", "w"}, "c": {"x"}}
    s = score(0.5, questions, got)
    assert (s.hit, s.leaks, s.missed, s.leaked, s.extra) == (0.5, 1, ("a",), ("c",), 1)


def test_parse_set_rejects_unknown_and_duplicate_keys():
    m = {"key": "k", "subject": "s", "content": "c"}
    assert parse_set({"memories": [m], "questions": [{"q": "?", "expect": ["k"]}]}).questions[0].expect == {"k"}
    with pytest.raises(ValueError):
        parse_set({"memories": [m], "questions": [{"q": "?", "expect": ["nope"]}]})
    with pytest.raises(ValueError):
        parse_set({"memories": [m, m], "questions": []})


def vec(angle):
    return (math.cos(angle), math.sin(angle))


def test_example_scores_same_sender_ignores_threshold_and_wrong_neighbours_leak():
    mails = [
        Mail("q", "new@a.example", "帳單", vec(0.0)),
        Mail("bill", "x@b.example", "帳單", vec(0.5)),  # cos ≈ 0.88
        Mail("news", "y@c.example", "電子報", vec(1.0)),  # cos ≈ 0.54
        Mail("q2", "same@d.example", "求職", vec(2.0)),
        Mail("q2-old", "same@d.example", "求職", vec(3.0)),  # 同寄件人：相似度低也會帶
    ]
    low, high = example_scores(mails, [0.5, 0.9])
    assert low.hit == 1.0 and "q" in low.leaked  # 0.5 時帶進電子報
    assert high.missed == ("q", "bill") and high.leaks == 0
    assert "q2" not in high.missed  # q2 有同寄件人範例，不算門檻管的
