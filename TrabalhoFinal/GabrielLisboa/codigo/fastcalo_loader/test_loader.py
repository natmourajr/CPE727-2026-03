import numpy as np
import polars as pl
import pytest

from fastcalo_loader import REGIONS, DatasetConfig, FastCaloPreprocessor, load_region


def _write_sample(path):
    n = 8
    rings = [[float(i + 1)] * 100 for i in range(n)]
    rings[0][0] = -999.0
    pl.DataFrame({
        "trig_L2_calo_rings": rings,
        "trig_L2_calo_et": [35e3] * 6 + [50e3, 35e3],
        "trig_L2_calo_eta": [0.1, -0.5, 0.3, 1.4, 0.2, 0.7, 0.1, 0.1],
        "target": [1, 1, 0, 1, 0, 0, 0, 0],
        "id": list(range(n)),
        "bkg_provenance": ["", "", "JZ1", "", "JZ5", "JZ2", "JZ0", "JZ0"],
        "truth_from_z": [True, False, False, True, False, False, False, False],
        "lh_medium": [True, True, False, True, False, False, False, False],
        "truth_any": [False] * 7 + [True],
        "lh_vloose": [False] * n,
        "trig_L2_calo_e237": [1.0, 1.0, 2.0, 1.0, 1.0, -999.0, 1.0, 1.0],
        "trig_L2_calo_e277": [2.0, 2.0, 4.0, 2.0, 2.0, 2.0, 2.0, 2.0],
        "trig_L2_calo_emaxs1": [3.0] * n,
        "trig_L2_calo_e2tsts1": [1.0] * n,
        "trig_L2_calo_ehad1": [350.0] * n,
        "trig_L2_calo_fracs1": [0.2] * n,
        "trig_L2_calo_weta2": [0.01] * n,
        "trig_L2_calo_wstot": [2.0] * n,
    }).write_parquet(path / "data_0000.parquet")


@pytest.fixture
def config(tmp_path):
    _write_sample(tmp_path)
    return DatasetConfig(data_path=str(tmp_path), rings_col="trig_L2_calo_rings", et_col="trig_L2_calo_et",
                         eta_col="trig_L2_calo_eta", label_col="target", id_col="id",
                         background_col="bkg_provenance", background_values=["JZ0", "JZ1", "JZ2", "JZ3"],
                         signal_cuts=["truth_from_z", "lh_medium"], background_vetoes=["truth_any", "lh_vloose"])


def test_selection_and_region(config):
    df = load_region(config, REGIONS["barrel"])
    assert df["row_id"].to_list() == [0, 2, 5]
    assert df["label"].to_list() == [1, 0, 0]


def test_preprocessing(config):
    df = load_region(config, REGIONS["barrel"])
    X = FastCaloPreprocessor().fit_transform(df)
    assert X.shape == (3, 106)
    assert X.dtype == np.float32
    assert X[0, 0] == 0.0
    np.testing.assert_allclose(X[1, :100].sum(), 1.0, rtol=1e-6)
    np.testing.assert_allclose(X[:, 100][2], 0.0)


def test_rings_only(config):
    df = load_region(config, REGIONS["barrel"], shower_shapes=False)
    assert FastCaloPreprocessor(with_shapes=False).fit_transform(df).shape == (3, 100)
