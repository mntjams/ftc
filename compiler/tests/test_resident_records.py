"""
The records that the export of resident entries, their compilation and the
splice hand to each other.
"""

from compiler.scopes.resident_records import HostCode, Rejection, make_rejection

HOST_CODE: HostCode = {
    "arrays": [],
    "calls": ["flux"],
    "kind": "statements",
    "unseen": True,
}


def test_rejection_marks_loops_and_adds_described_host_code():
    rejection = make_rejection(
        {"routine": "m::s", "reason": "no entry"}, [(12, 40)], HOST_CODE
    )
    assert list(rejection.items()) == [
        ("routine", "m::s"),
        ("reason", "no entry"),
        ("alternative_of", [[12, 40]]),
        ("arrays", []),
        ("calls", ["flux"]),
        ("kind", "statements"),
        ("unseen", True),
    ]


def test_rejection_leaves_out_unknown_host_code_and_no_loops():
    fields: Rejection = {"routine": "m::s", "reason": "no entry"}
    assert make_rejection(fields, (), {}) == fields
