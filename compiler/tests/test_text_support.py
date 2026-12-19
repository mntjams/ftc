"""
Changes to the texts of tests fail where they would change nothing, or more
than they say.
"""

import pytest

from compiler.tests.text_support import replace_all, replace_once

LOOP = "do i = 1, n\n  a(i) = b(i)\nend do\n"


def test_replace_once_applies_changes_in_order():
    assert replace_once(
        LOOP, ("do i", "do concurrent (i"), ("1, n", "1:n)")
    ) == ("do concurrent (i = 1:n)\n  a(i) = b(i)\nend do\n")


@pytest.mark.parametrize(
    ("old", "times"), [("!$omp parallel do\n", 0), ("(i)", 2)]
)
def test_replace_once_refuses_text_not_there_exactly_once(old, times):
    with pytest.raises(ValueError, match=f"occurs {times} times, not 1"):
        replace_once(LOOP, ("end do", "end do\n"), (old, ""))


def test_replace_all_replaces_as_many_as_it_says():
    assert replace_all(LOOP, "(i)", "(j)", count=2) == (
        "do i = 1, n\n  a(j) = b(j)\nend do\n"
    )
    with pytest.raises(ValueError, match="occurs 2 times, not 3"):
        replace_all(LOOP, "(i)", "(j)", count=3)
