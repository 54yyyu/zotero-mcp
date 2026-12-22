"""Profiles are tried in the order Zotero itself would start them.

With a test or development profile beside the everyday one, reading every
prefs.js in name order let "beaver-dev-staging-cli-test" beat
"r6w3wjza.default", so a CLI run without ZOTERO_DB_PATH read the test library.
"""

import json
from pathlib import Path

import pytest

import zotero_mcp.local_db as local_db


def _prefs(folder: Path, data_dir: Path | None) -> None:
    folder.mkdir(parents=True)
    line = f'user_pref("extensions.zotero.dataDir", {json.dumps(str(data_dir))});\n' if data_dir else ""
    (folder / "prefs.js").write_text(line, encoding="utf-8")


def _profile(root: Path, name: str, data_dir: Path | None) -> None:
    _prefs(root / "Profiles" / name, data_dir)
    if data_dir:
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "zotero.sqlite").write_bytes(b"")


@pytest.fixture
def root(tmp_path, monkeypatch):
    root = tmp_path / "Zotero"
    monkeypatch.setattr(local_db, "_zotero_profiles_dirs", lambda: [root / "Profiles"])
    return root


def _names(files):
    return [p.parent.name for p in files]


def test_the_default_profile_comes_before_one_that_sorts_first(root, tmp_path):
    _profile(root, "beaver-dev-staging-cli-test", tmp_path / "Zotero test")
    _profile(root, "r6w3wjza.default", tmp_path / "Zotero main")
    (root / "profiles.ini").write_text(
        "[Profile0]\nName=default\nIsRelative=1\nPath=Profiles/r6w3wjza.default\nDefault=1\n\n"
        "[General]\nStartWithLastProfile=1\nVersion=2\n",
        encoding="utf-8",
    )
    assert _names(local_db._profile_prefs_files()) == ["r6w3wjza.default", "beaver-dev-staging-cli-test"]
    assert local_db._data_dirs_from_profiles()[0] == tmp_path / "Zotero main"


def test_an_install_default_beats_the_profile_marked_default(root, tmp_path):
    for name in ("a.one", "b.two", "c.three"):
        _profile(root, name, tmp_path / name)
    (root / "profiles.ini").write_text(
        "[Install4F96D1932A9F858E]\nDefault=Profiles/c.three\nLocked=1\n\n"
        "[Profile0]\nName=one\nIsRelative=1\nPath=Profiles/a.one\n\n"
        "[Profile1]\nName=two\nIsRelative=1\nPath=Profiles/b.two\nDefault=1\n",
        encoding="utf-8",
    )
    assert _names(local_db._profile_prefs_files()) == ["c.three", "b.two", "a.one"]


def test_an_absolute_profile_path_is_matched(root, tmp_path):
    _profile(root, "a.first", tmp_path / "first")
    _profile(root, "z.main", tmp_path / "main")
    (root / "profiles.ini").write_text(
        f"[Profile0]\nName=main\nIsRelative=0\nPath={root / 'Profiles' / 'z.main'}\nDefault=1\n",
        encoding="utf-8",
    )
    assert _names(local_db._profile_prefs_files()) == ["z.main", "a.first"]


def test_without_a_readable_profiles_ini_the_order_is_by_name(root, tmp_path):
    _profile(root, "b.second", tmp_path / "b")
    _profile(root, "a.first", tmp_path / "a")
    assert _names(local_db._profile_prefs_files()) == ["a.first", "b.second"]
    (root / "profiles.ini").write_bytes(b"\x00garbage without sections")
    assert _names(local_db._profile_prefs_files()) == ["a.first", "b.second"]


def test_on_linux_profiles_ini_sits_beside_the_profile_folders(tmp_path, monkeypatch):
    root = tmp_path / ".zotero" / "zotero"
    monkeypatch.setattr(local_db, "_zotero_profiles_dirs", lambda: [root])
    for name in ("aaa.test", "zzz.default"):
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "prefs.js").write_text("", encoding="utf-8")
    (root / "profiles.ini").write_text(
        "[Profile0]\nName=default\nIsRelative=1\nPath=zzz.default\nDefault=1\n", encoding="utf-8"
    )
    assert _names(local_db._profile_prefs_files()) == ["zzz.default", "aaa.test"]


def test_a_default_profile_that_keeps_zotero_s_default_data_directory_still_wins(root, tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "Zotero").mkdir(parents=True)
    (home / "Zotero" / "zotero.sqlite").write_bytes(b"")
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.delenv("ZOTERO_DB_PATH", raising=False)
    _profile(root, "aaa.test", tmp_path / "Zotero test")
    _profile(root, "zzz.default", None)
    (root / "profiles.ini").write_text(
        "[Profile0]\nName=default\nIsRelative=1\nPath=Profiles/zzz.default\nDefault=1\n\n"
        "[Profile1]\nName=test\nIsRelative=1\nPath=Profiles/aaa.test\n",
        encoding="utf-8",
    )
    assert local_db.LocalZoteroReader().db_path == str(home / "Zotero" / "zotero.sqlite")


def test_the_reader_opens_the_default_profile_s_database(root, tmp_path, monkeypatch):
    monkeypatch.delenv("ZOTERO_DB_PATH", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    _profile(root, "beaver-dev-staging-cli-test", tmp_path / "Zotero test")
    _profile(root, "r6w3wjza.default", tmp_path / "Zotero main")
    (root / "profiles.ini").write_text(
        "[Profile0]\nName=default\nIsRelative=1\nPath=Profiles/r6w3wjza.default\nDefault=1\n", encoding="utf-8"
    )
    assert local_db.LocalZoteroReader().db_path == str(tmp_path / "Zotero main" / "zotero.sqlite")


def test_a_byte_order_mark_does_not_hide_the_default(root, tmp_path):
    _profile(root, "a.first", tmp_path / "a")
    _profile(root, "z.main", tmp_path / "z")
    (root / "profiles.ini").write_text(
        "\ufeff[Profile0]\nName=main\nIsRelative=1\nPath=Profiles/z.main\nDefault=1\n", encoding="utf-8"
    )
    assert _names(local_db._profile_prefs_files()) == ["z.main", "a.first"]


def test_a_listed_profile_outside_the_profiles_folder_is_included(root, tmp_path):
    _profile(root, "a.first", tmp_path / "a")
    elsewhere = tmp_path / "elsewhere" / "main"
    _prefs(elsewhere, tmp_path / "m")
    (root / "profiles.ini").write_text(
        f"[Profile0]\nName=main\nIsRelative=0\nPath={elsewhere}\nDefault=1\n", encoding="utf-8"
    )
    assert local_db._profile_prefs_files() == [elsewhere / "prefs.js", root / "Profiles" / "a.first" / "prefs.js"]


def test_an_unusable_path_in_profiles_ini_is_skipped(root, tmp_path):
    _profile(root, "b.second", tmp_path / "b")
    _profile(root, "a.first", tmp_path / "a")
    (root / "profiles.ini").write_text(
        "[Profile0]\nName=bad\nIsRelative=1\nPath=Profiles/\x00bad\nDefault=1\n\n"
        "[Profile1]\nName=second\nIsRelative=1\nPath=Profiles/b.second\n",
        encoding="utf-8",
    )
    assert _names(local_db._profile_prefs_files()) == ["b.second", "a.first"]


def test_a_broken_profiles_ini_in_one_place_does_not_hide_a_good_one_in_the_other(tmp_path, monkeypatch):
    root = tmp_path / ".zotero" / "zotero"
    monkeypatch.setattr(local_db, "_zotero_profiles_dirs", lambda: [root])
    for name in ("aaa.test", "zzz.default"):
        _prefs(root / name, None)
    (root / "profiles.ini").write_bytes(b"no section header\n")
    (root.parent / "profiles.ini").write_text(
        "[Profile0]\nName=default\nIsRelative=1\nPath=zotero/zzz.default\nDefault=1\n", encoding="utf-8"
    )
    assert _names(local_db._profile_prefs_files()) == ["zzz.default", "aaa.test"]


def test_an_empty_profiles_ini_does_not_hide_the_other_one(root, tmp_path):
    _profile(root, "a.first", tmp_path / "a")
    _profile(root, "z.main", tmp_path / "z")
    (root / "Profiles" / "profiles.ini").write_text("[General]\nVersion=2\n", encoding="utf-8")
    (root / "profiles.ini").write_text(
        "[Profile0]\nName=main\nIsRelative=1\nPath=Profiles/z.main\nDefault=1\n", encoding="utf-8"
    )
    assert _names(local_db._profile_prefs_files()) == ["z.main", "a.first"]


@pytest.mark.parametrize("custom", [True, False])
def test_with_one_profile_the_reader_opens_what_it_opened_before(root, tmp_path, monkeypatch, custom):
    home = tmp_path / "home"
    (home / "Zotero").mkdir(parents=True)
    (home / "Zotero" / "zotero.sqlite").write_bytes(b"")
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.delenv("ZOTERO_DB_PATH", raising=False)
    _profile(root, "only.default", tmp_path / "custom" if custom else None)
    (root / "profiles.ini").write_text(
        "[Profile0]\nName=default\nIsRelative=1\nPath=Profiles/only.default\nDefault=1\n", encoding="utf-8"
    )
    assert local_db._data_dirs_from_profiles() == ([tmp_path / "custom"] if custom else [])
    expected = tmp_path / "custom" if custom else home / "Zotero"
    assert local_db.LocalZoteroReader().db_path == str(expected / "zotero.sqlite")
