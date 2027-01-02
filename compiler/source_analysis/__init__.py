"""
What the application's Fortran sources say, for every pass that asks.

The modules here tell what a name means, which **Routines** a call may run and
what each may change. They read declarations, directives and lines, and hold
the edits of lines that passes share. ``compiler.scopes`` and
``compiler.resident`` build on them, so nothing here imports from either.
"""
