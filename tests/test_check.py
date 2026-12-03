from shutil import copyfile
from types import SimpleNamespace

import vet
from src import tess


def test_check_uses_the_shipped_ranking_without_rerunning_it(tmp_path, monkeypatch):
    for name in ("search_candidates.csv", "search_detections.csv"):
        source = vet.RESULTS / name
        if source.exists():
            copyfile(source, tmp_path / name)
    monkeypatch.setattr(vet, "RESULTS", tmp_path)
    monkeypatch.setattr(tess, "toi_sectors", lambda *args: {})
    monkeypatch.setattr(tess, "fetch_all", lambda *args: None)
    monkeypatch.setattr(tess, "load_target", lambda *args: None)
    vet.check(SimpleNamespace(cache=str(tmp_path), sectors=[], controls=40))
    assert (tmp_path / "search_checks.csv").exists()
    assert (tmp_path / "search_check_controls.csv").exists()
