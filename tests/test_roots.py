"""Folders granted to threads: validation, the roots file, tool-path checks, the mount override."""

from __future__ import annotations

import json

import pytest

from parley import roots


@pytest.fixture
def home(tmp_path):
    h = tmp_path / "home"
    (h / "src" / "api" / ".git").mkdir(parents=True)
    (h / "src" / "api" / "pkg").mkdir()
    (h / "src" / "web").mkdir()
    for name in roots.SENSITIVE:
        (h / name).mkdir()
    (h / "Library" / "Mail").mkdir()
    return h


@pytest.fixture
def ph(tmp_path):
    return tmp_path / "parley"


def test_folder_inside_home_is_accepted(home):
    assert roots.validate(home / "src" / "api", home) == (home / "src" / "api").resolve()


@pytest.mark.parametrize("rel", ["", ".ssh", ".claude", ".parley", "Library", "Library/Mail", ".config"])
def test_home_and_sensitive_folders_are_rejected(home, rel):
    with pytest.raises(roots.RootError):
        roots.validate(home / rel if rel else home, home)


def test_sensitive_folders_are_rejected_in_any_case(home):
    # macOS folders are case-insensitive: ~/LIBRARY is ~/Library, and realpath keeps the case typed.
    for name in ("LIBRARY", ".SSH"):
        (home / name).mkdir(exist_ok=True)
        with pytest.raises(roots.RootError, match="never read"):
            roots.validate(home / name, home)


def test_asking_does_not_need_the_folder_to_exist(home):
    unseen = home / "src" / "unmounted"
    with pytest.raises(roots.RootError):
        roots.validate(unseen, home)
    assert roots.validate(unseen, home, must_exist=False) == unseen.resolve()
    with pytest.raises(roots.RootError):
        roots.validate(home / ".ssh" / "x", home, must_exist=False)

def test_outside_home_missing_file_and_relative_are_rejected(home, tmp_path):
    (tmp_path / "elsewhere").mkdir()
    (home / "notes.txt").write_text("x")
    for bad in (tmp_path / "elsewhere", home / "nope", home / "notes.txt", "src/api", "/"):
        with pytest.raises(roots.RootError):
            roots.validate(bad, home)


def test_line_breaks_are_rejected(home):
    with pytest.raises(roots.RootError, match="line breaks"):
        roots.validate(f"{home}/src\n/etc", home)


def test_symlink_is_judged_by_where_it_lands(home, tmp_path):
    (tmp_path / "outside").mkdir()
    (home / "src" / "out").symlink_to(tmp_path / "outside")
    (home / "src" / "keys").symlink_to(home / ".ssh")
    for link in ("out", "keys"):
        with pytest.raises(roots.RootError):
            roots.validate(home / "src" / link, home)


def test_host_home_comes_from_compose_inside_the_container(home, monkeypatch):
    monkeypatch.setenv("PARLEY_HOST_HOME", str(home))
    assert roots.host_home() == home.resolve()
    roots.validate(home / "src" / "web")  # no explicit home: uses PARLEY_HOST_HOME


def test_add_load_remove_roundtrip(home, ph):
    real, changed = roots.add(ph, home / "src" / "api", home)
    assert changed and roots.load(ph, home) == [real]
    assert roots.add(ph, home / "src" / "api" / ".." / "api", home) == (real, False)  # same folder
    roots.add(ph, home / "src" / "web", home)
    assert len(roots.load(ph, home)) == 2
    assert roots.remove(ph, home / "src" / "api") and roots.load(ph, home) == [(home / "src" / "web").resolve()]
    assert not roots.remove(ph, home / "src" / "api")


def test_hand_edited_bad_line_fails_the_load(home, ph):
    ph.mkdir()
    roots.path(ph).write_text(f"# mine\n{home / 'src' / 'api'}\n\n{home / '.ssh'}\n")
    with pytest.raises(roots.RootError, match=r"\.ssh"):
        roots.load(ph, home)


def test_inside_follows_symlinks_and_rejects_prefix_lookalikes(home, tmp_path):
    api = (home / "src" / "api").resolve()
    (home / "src" / "api2").mkdir()
    (tmp_path / "secret.txt").write_text("x")
    (home / "src" / "api" / "leak").symlink_to(tmp_path / "secret.txt")
    assert roots.inside(home / "src" / "api" / "pkg", [api]) == api / "pkg"
    assert roots.inside(home / "src" / "api" / "pkg" / ".." / ".." / "web", [api]) is None
    assert roots.inside(home / "src" / "api2", [api]) is None
    assert roots.inside(home / "src" / "api" / "leak", [api]) is None


def test_repo_root_finds_the_git_folder(home):
    assert roots.repo_root(home / "src" / "api" / "pkg") == (home / "src" / "api").resolve()
    assert roots.repo_root(home / "src" / "web") is None


def test_override_mounts_each_folder_read_only(home, ph):
    assert "volumes: []" in roots.override_yaml([])
    roots.add(ph, home / "src" / "api", home)
    p = roots.write_override(ph, home)
    text = p.read_text()
    api = str((home / "src" / "api").resolve())
    assert f"source: {json.dumps(api)}, target: {json.dumps(api)}, read_only: true" in text


def test_override_escapes_dollar_for_compose(home):
    odd = home / "src" / "a$b"
    odd.mkdir()
    line = roots.override_yaml([odd]).splitlines()[-1]
    assert "a$$b" in line and "a$b" not in line.replace("a$$b", "")


def test_container_reads_granted_folders_from_the_override_env(home, ph, monkeypatch):
    roots.add(ph, home / "src" / "api", home)
    text = roots.override_yaml(roots.load(ph, home))
    line = next(ln for ln in text.splitlines() if "PARLEY_GRANTED_ROOTS" in ln)
    value = json.loads(line.split(": ", 1)[1]).replace("$$", "$")  # as Compose hands it over
    monkeypatch.setenv("PARLEY_GRANTED_ROOTS", value)
    assert roots.granted(tmp_missing := ph / "nowhere", home) == [(home / "src" / "api").resolve()]
    assert not tmp_missing.exists()
    monkeypatch.setenv("PARLEY_GRANTED_ROOTS", json.dumps([str(home / ".ssh")]))
    with pytest.raises(roots.RootError):
        roots.granted(ph, home)
    monkeypatch.setenv("PARLEY_GRANTED_ROOTS", "not json")
    with pytest.raises(roots.RootError, match="JSON"):
        roots.granted(ph, home)


def test_inside_resolves_the_granted_folder_too(home, tmp_path):
    real = home / "src" / "api"
    (tmp_path / "alias").symlink_to(home / "src")
    # Granted under one spelling, asked under another (macOS /var is /private/var).
    assert roots.inside(real / "pkg", [tmp_path / "alias" / "api"]) == (real / "pkg").resolve()
