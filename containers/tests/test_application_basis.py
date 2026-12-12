"""Check clean source preparation with real, small Git repositories."""

import hashlib
import importlib.util
import json
import os
import subprocess
import tomllib
from pathlib import Path

import pytest

CONTAINERS = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("container_application_basis", CONTAINERS / "application_basis.py")
basis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(basis)


@pytest.fixture
def sources(tmp_path):
    environment = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_AUTHOR_NAME": "basis test",
        "GIT_COMMITTER_NAME": "basis test",
        "GIT_AUTHOR_EMAIL": "basis@example.invalid",
        "GIT_COMMITTER_EMAIL": "basis@example.invalid",
    }

    def git(root, *args):
        return subprocess.check_output(
            ["git", "-c", "commit.gpgsign=false", "-C", str(root), *args],
            env=environment,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    upstream = tmp_path / "upstream"
    for name in ("elmm", "PoisFFT"):
        root = upstream / name
        (root / "src").mkdir(parents=True)
        (root / "src/SConstruct").write_text("# unchanged build\n")
        (root / "README").write_text("tracked provenance input\n")
        if name == "elmm":
            (root / "src/pressure.f90").write_text("pinned pressure sum\n")
        git(root, "init", "-q")
        git(root, "add", ".")
        git(root, "commit", "-qm", "pinned upstream")
    elmm = upstream / "elmm"
    described = git(elmm, "rev-parse", "HEAD")
    # The upstream checkout has moved on from the revision the description names.
    (elmm / "src/pressure.f90").write_text("later pressure sum\n")
    git(elmm, "commit", "-qam", "later upstream")
    description = tmp_path / "elmm.toml"
    description.write_text(
        f'[inputs.elmm]\nurl = "example.invalid/elmm"\nrevision = "{described}"\n'
        f'[inputs.PoisFFT]\nurl = "example.invalid/PoisFFT"\nrevision = "{git(upstream / "PoisFFT", "rev-parse", "HEAD")}"\n'
    )
    return upstream, tmp_path / "prepared", description, git


def test_takes_a_checkout_based_on_the_described_revision_as_it_is_and_reuses_a_clean_basis(sources):
    upstream, output, description, git = sources
    assert basis.prepare_application_basis(upstream, output, description=description) == output
    assert git(output / "elmm", "rev-parse", "HEAD") == git(upstream / "elmm", "rev-parse", "HEAD")
    assert (output / "elmm/src/pressure.f90").read_text() == "later pressure sum\n"
    assert git(upstream / "elmm", "status", "--porcelain") == ""
    receipt = basis.preparation_receipt(output)
    before = receipt.read_bytes()
    recorded = json.loads(before)
    assert recorded["status"] == "prepared_clean_common_basis"
    # What was built from is recorded, not prescribed: the commit, whether it is the described one, every file.
    elmm, poisfft = (recorded["repositories"]["repositories"][name] for name in ("elmm", "PoisFFT"))
    assert elmm["head"] == git(upstream / "elmm", "rev-parse", "HEAD") != elmm["revision"]
    assert (elmm["at_revision"], poisfft["at_revision"]) == (False, True)
    assert elmm["tracked_sha256"]["src/pressure.f90"] == hashlib.sha256(b"later pressure sum\n").hexdigest()
    assert basis.prepare_application_basis(upstream, output, description=description) == output
    assert receipt.read_bytes() == before


def test_a_checkout_that_is_not_based_on_the_described_revision_is_refused(sources):
    upstream, output, description, git = sources
    elmm = upstream / "elmm"
    git(elmm, "checkout", "-q", "--orphan", "elsewhere")
    git(elmm, "commit", "-qm", "another history")
    with pytest.raises(ValueError, match="is not based on"):
        basis.prepare_application_basis(upstream, output, description=description)
    assert json.loads(basis.preparation_receipt(output).read_text())["status"] == "failed"


def test_changes_that_are_not_committed_are_refused_because_a_clone_would_leave_them_out(sources):
    upstream, output, description, _git = sources
    (upstream / "elmm/src/pressure.f90").write_text("an edit in progress\n")
    with pytest.raises(ValueError, match="changes that are not committed: elmm"):
        basis.prepare_application_basis(upstream, output, description=description)


@pytest.mark.parametrize("relative", ["src/pressure.f90", "README", "untracked-input.f90"])
def test_existing_source_drift_is_rejected_without_repair(sources, relative):
    upstream, output, description, _git = sources
    basis.prepare_application_basis(upstream, output, description=description)
    receipt = basis.preparation_receipt(output).read_bytes()
    changed = output / "elmm" / relative
    changed.write_text("unexpected source change\n")
    with pytest.raises(ValueError, match="changed tracked inputs|untracked input"):
        basis.prepare_application_basis(upstream, output, description=description)
    assert changed.read_text() == "unexpected source change\n"
    assert basis.preparation_receipt(output).read_bytes() == receipt


def test_existing_unrelated_directory_is_not_reset_or_overwritten(sources):
    upstream, output, description, _git = sources
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("original")
    with pytest.raises(ValueError, match="app_root must contain"):
        basis.prepare_application_basis(upstream, output, description=description)
    assert sentinel.read_text() == "original"
    assert not basis.preparation_receipt(output).exists()


def test_the_revisions_are_those_of_a_description_of_elmm_and_of_its_master_unless_another_is_named():
    for name, described in (
        ("master", basis.revisions()),
        ("dev", basis.revisions(CONTAINERS.parent / "benchmarks/elmm/dev.toml")),
    ):
        inputs = tomllib.loads((CONTAINERS.parent / "benchmarks/elmm" / (name + ".toml")).read_text())["inputs"]
        assert described == {
            name: {"url": inputs[name]["url"], "revision": inputs[name]["revision"]} for name in ("elmm", "PoisFFT")
        }
    assert basis.revisions()["elmm"] != basis.revisions(CONTAINERS.parent / "benchmarks/elmm/dev.toml")["elmm"]


def test_a_source_name_cannot_escape_its_checkout(tmp_path):
    with pytest.raises(ValueError, match="invalid application source name"):
        basis.tracked_path({"elmm": tmp_path}, "elmm/../outside.f90")


def test_whole_checkout_rejects_another_history_dirty_or_untracked_inputs(tmp_path):
    (tmp_path / "src").mkdir()
    source = tmp_path / "src/native_only.f90"
    source.write_text("outside the reviewed source closure\n")
    described = {"elmm": {"url": "example.invalid/elmm", "revision": "described"}}
    status_key = ("status", "--porcelain=v1", "--untracked-files=no", "--ignore-submodules=none")
    answers = {
        ("rev-parse", "--show-toplevel"): str(tmp_path),
        ("rev-parse", "--verify", "HEAD"): "later",
        ("merge-base", "described", "HEAD"): "described",
        status_key: "",
        ("ls-files", "--others", "-z"): "scratch.o\0",
        ("ls-files", "-z"): "src/native_only.f90\0",
    }

    def command(argv, **_kwargs):
        return answers[tuple(argv[3:])], 0.0

    provenance = basis.repository_provenance({"elmm": tmp_path}, described, command)
    recorded = provenance["repositories"]["elmm"]
    assert recorded["tracked_sha256"] == {"src/native_only.f90": basis.digest(source)}
    assert (recorded["head"], recorded["revision"], recorded["at_revision"]) == ("later", "described", False)
    answers[("merge-base", "described", "HEAD")] = "an older commit"
    with pytest.raises(ValueError, match="is not based on described"):
        basis.repository_provenance({"elmm": tmp_path}, described, command)
    answers[("merge-base", "described", "HEAD")] = "described"
    answers[status_key] = " M src/native_only.f90"
    with pytest.raises(ValueError, match="changed tracked"):
        basis.repository_provenance({"elmm": tmp_path}, described, command)
