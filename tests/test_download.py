from types import SimpleNamespace

import pandas as pd

import vet
from src import dataset, tess


def test_download_uses_frozen_catalogue_and_sector_map(tmp_path, monkeypatch):
    catalogue = tmp_path / "toi_catalogue.csv"
    sectors = tmp_path / "tess_sectors.json"
    features = tmp_path / "toi_features.csv"
    catalogue.write_text("tic,sectors,label\n164767175,\"3,30\",1\n", encoding="utf-8")
    sectors.write_text('{"3": ["2018263035959", "0123"]}', encoding="utf-8")
    frozen = [path.read_bytes() for path in (catalogue, sectors)]
    cache = tmp_path / "cache"
    monkeypatch.setattr(vet, "DATA", tmp_path)
    monkeypatch.setattr(vet, "CATALOGUE", catalogue)
    monkeypatch.setattr(vet, "FEATURES", features)
    monkeypatch.setattr(tess, "tidy_tois", lambda raw: raw)
    calls = []
    monkeypatch.setattr(tess, "fetch_all", lambda *args: calls.append(args))
    monkeypatch.setattr(dataset, "build", lambda tois, cache: tois)
    vet.download(SimpleNamespace(cache=str(cache)))
    assert calls == [({164767175: [3, 30]}, {3: ("2018263035959", "0123")}, cache)]
    assert pd.read_csv(features).tic.tolist() == [164767175]
    assert [path.read_bytes() for path in (catalogue, sectors)] == frozen
