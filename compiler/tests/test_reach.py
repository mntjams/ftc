"""Call order and early exit in searches through **Routines**."""

from compiler.source_analysis.reach import compute_closure, walk_closure


def test_last_seed_and_last_callee_come_first_even_in_cycle():
    calls = {
        "outer": ["step", "leaf"],
        "step": ["outer", "leaf"],
        "leaf": [],
        "other": ["step"],
    }
    assert compute_closure(["other", "outer"], calls.__getitem__) == [
        "outer",
        "leaf",
        "step",
        "other",
    ]


def test_search_can_stop_before_following_first_match():
    # The first match's callees and the earlier seed are unknown.
    calls = {"outer": ["unavailable", "match"]}
    assert "match" in walk_closure(["earlier", "outer"], calls.__getitem__)
