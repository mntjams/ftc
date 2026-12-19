"""
Change the sources that tests keep in constants, failing where a change
matches nothing (see "Changes to test sources fail where they match nothing" in
CODING_STANDARDS.md).
"""


def replace_once(
    text: str, change: tuple[str, str], *changes: tuple[str, str]
) -> str:
    """
    Apply changes of an old text to a new one, in order.

    Each old text occurs exactly once in the text as the changes before it
    leave it; a change is a pair as ``str.replace`` takes it:

        replace_once(
            "do i = 1, n", ("do i", "do concurrent (i"), ("1, n", "1, n)")
        ) == "do concurrent (i = 1, n)"

    Raises ``ValueError`` for an old text that occurs no times or several.
    """
    for old, new in (change, *changes):
        text = replace_all(text, old, new, count=1)
    return text


def replace_all(text: str, old: str, new: str, *, count: int) -> str:
    """
    Replace ``old`` with ``new`` in ``text``, where ``old`` occurs exactly
    ``count`` times.

    Raises ``ValueError`` where it occurs another number of times.
    """
    found = text.count(old)
    if found != count:
        raise ValueError(f"{old!r} occurs {found} times, not {count}")
    return text.replace(old, new)
