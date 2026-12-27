import hashlib

import pytest

from evals import refunder


def test_snapshot_includes_only_pinned_files(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "modules").mkdir(parents=True)
    (source / ".env").write_text("ignored")
    (source / "modules/extra.py").write_text("ignored")
    data = b"def example():\n    return 1\n"
    (source / "modules/example.py").write_bytes(data)
    monkeypatch.setattr(refunder, "FILES", {"modules/example.py": hashlib.sha256(data).hexdigest()})
    target = tmp_path / "snapshot"
    refunder.snapshot(source, target)
    assert [p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()] == ["modules/example.py"]
    assert (target / "modules/example.py").read_bytes() == data


def test_changed_source_stops_before_copy(tmp_path, monkeypatch):
    (tmp_path / "main.py").write_text("changed")
    monkeypatch.setattr(refunder, "FILES", {"main.py": hashlib.sha256(b"old").hexdigest()})
    target = tmp_path / "snapshot"
    with pytest.raises(ValueError, match="main.py"):
        refunder.snapshot(tmp_path, target)
    assert not target.exists()
