"""
Changes to a routine's parse tree that last only while nests are exported with
them.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from fparser.two.utils import Base

from compiler.source_analysis.source_effects import Binding, Routine


class _Change(NamedTuple):
    """
    A node, the attribute of it that changed (``items`` or ``content``) and what
    it held before.
    """

    node: Base
    attribute: str
    before: Any


def replace_part(held: Any, old: Base, new: Base) -> Any:
    """
    Replace ``old`` by ``new`` in what a node holds.

    Returns a copy of ``held`` with the replacement, or the same object where
    it does not hold ``old``.

    A node holds its parts in a tuple, and some of them in tuples and lists
    inside it: a DO statement's control holds its bounds in a list.
    """
    if held is old:
        return new
    if isinstance(held, (tuple, list)):
        parts = [replace_part(part, old, new) for part in held]
        if any(
            part is not before for part, before in zip(parts, held, strict=True)
        ):
            return type(held)(parts)
    return held


class TreeEdits:
    """
    The changes made to the tree of a routine and the names added to its scope,
    and how to take them back.

    The names are the routine's for as long as they stand in the tree: an entry
    exported meanwhile takes what they name as its own inputs.
    """

    def __init__(self, routine: Routine) -> None:
        self._routine = routine
        self._changes: list[_Change] = []
        self._names: list[str] = []

    @property
    def pending(self) -> bool:
        """
        Tell whether the tree or the scope holds a change that is not taken
        back.
        """
        return bool(self._changes or self._names)

    def set_items(self, node: Base, items: tuple[Any, ...]) -> None:
        """Give ``node`` other parts, and remember those it had."""
        self._routine.edited = True
        self._changes.append(_Change(node, "items", node.items))
        node.items = items

    def set_content(self, node: Base, content: list[Base]) -> None:
        """Give ``node`` other statements, and remember those it had."""
        self._routine.edited = True
        self._changes.append(_Change(node, "content", list(node.content)))
        node.content[:] = content

    def put(self, parent: Base, old: Base, new: Base) -> None:
        """
        Put ``new`` in place of ``old`` among the parts of ``parent``, or among
        its statements.
        """
        items = getattr(parent, "items", None)
        if isinstance(items, tuple):
            replaced = replace_part(items, old, new)
            if replaced is not items:
                self.set_items(parent, replaced)
                return

        self.set_content(
            parent, [new if item is old else item for item in parent.content]
        )

    def bind(self, binding: Binding) -> None:
        """Give the routine's scope a name of the edits' own."""
        self._routine.edited = True
        self._routine.scope.bindings[binding.name] = binding
        self._names.append(binding.name)

    def undo(self) -> None:
        """Take back every change, the latest first, and the names with them."""
        for change in reversed(self._changes):
            if change.attribute == "items":
                change.node.items = change.before
            else:
                change.node.content[:] = change.before

        for name in self._names:
            self._routine.scope.bindings.pop(name, None)

        self._changes.clear()
        self._names.clear()
        self._routine.edited = False
