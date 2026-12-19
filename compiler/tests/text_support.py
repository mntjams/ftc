"""
Change the texts of tests, failing where a change would change nothing.

``str.replace`` returns its text unchanged where the old text does not occur,
so a test of a changed source would test the source as it was.
"""


def replace_once(text: str, *changes: tuple[str, str]) -> str:
    """
    Apply ``changes``, pairs of an old and a new text, in order; each old text
    occurs exactly once in the text as the changes before it leave it.

        replace_once(WALLS, ("do i", "do concurrent (i"), ("1, n", "1:n)"))

    Raises ``ValueError`` for an old text that occurs no times or several.
    """
    for old, new in changes:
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
