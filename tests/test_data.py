"""Loader tests on fake directory trees built in ``tmp_path``."""

from pathlib import Path

import cv2
import numpy as np

from lumiguard.data import few_shot, lighting_group
from lumiguard.data.folder import FolderDataset
from lumiguard.data.m2ad import M2AD, parse_illumination
from lumiguard.data.mvtec_ad import MVTecAD
from lumiguard.data.mvtec_ad2 import MVTecAD2, parse_lighting
from lumiguard.data.synthetic import SyntheticDataset
from lumiguard.data.visa import VisA


def _img(path: Path, value: int = 128, size: int = 40) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((size, size + 10, 3), value, np.uint8))


def _mask(path: Path, size: int = 40) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    m = np.zeros((size, size + 10), np.uint8)
    m[5:15, 5:15] = 255
    cv2.imwrite(str(path), m)


def test_mvtec_ad2_fake_tree(tmp_path: Path) -> None:
    c = tmp_path / "walnuts"
    for i in range(5):
        _img(c / "train" / "good" / f"{i:03d}_regular.png")
    for i in range(2):
        _img(c / "validation" / "good" / f"{i:03d}_regular.png")
    _img(c / "test_public" / "good" / "000_regular.png")
    _img(c / "test_public" / "good" / "001_overexposed.png")
    _img(c / "test_public" / "bad" / "000_underexposed.png")
    _mask(c / "test_public" / "ground_truth" / "bad" / "000_underexposed_mask.png")
    _img(c / "test_private" / "000.png")
    _img(c / "test_private_mixed" / "000.png")
    _img(c / "test_private_mixed" / "001.png")

    ds = MVTecAD2(tmp_path, image_size=32)
    assert ds.categories() == ["walnuts"]
    assert len(ds.records("walnuts", "train")) == 5
    test = ds.records("walnuts", "test_public")
    assert [r.label for r in test] == [0, 0, 1]
    assert [r.lighting for r in test] == ["regular", "overexposed", "underexposed"]
    assert test[2].mask_path is not None
    item = ds.load(test[2])
    assert item["image"].shape == (32, 32, 3) and item["image"].dtype == np.float32
    assert item["image"].max() <= 1.0
    assert item["mask"].shape == (32, 32) and item["mask"].dtype == np.uint8 and item["mask"].sum() > 0
    assert len(ds.records("walnuts", "test_private_mixed")) == 2
    train, val = ds.train_val("walnuts", k=3, n_val=2, seed=0)
    assert len(train) == 3 and len(val) == 2
    assert all(r.split == "validation" for r in val)


def test_parse_lighting() -> None:
    assert parse_lighting("000_regular") == "regular"
    assert parse_lighting("000_shift_1_mask") == "shift_1"
    assert parse_lighting("000") is None
    assert lighting_group("regular") == "regular"
    assert lighting_group("overexposed") == "changed"
    assert lighting_group(None) == "unknown"


def test_mvtec_ad_fake_tree(tmp_path: Path) -> None:
    c = tmp_path / "bottle"
    for i in range(6):
        _img(c / "train" / "good" / f"{i:03d}.png")
    _img(c / "test" / "good" / "000.png")
    _img(c / "test" / "broken" / "000.png")
    _mask(c / "ground_truth" / "broken" / "000_mask.png")
    ds = MVTecAD(tmp_path, image_size=16)
    test = ds.records("bottle", "test")
    assert sorted(r.label for r in test) == [0, 1]
    train, val = ds.train_val("bottle", k=2, n_val=3, seed=0)
    assert len(train) == 2 and len(val) == 3
    assert not {r.path for r in train} & {r.path for r in val}  # held-out normals are disjoint


def test_visa_and_m2ad_and_folder(tmp_path: Path) -> None:
    v = tmp_path / "visa" / "candle" / "Data"
    for i in range(10):
        _img(v / "Images" / "Normal" / f"{i:04d}.JPG")
    _img(v / "Images" / "Anomaly" / "0000.JPG")
    _mask(v / "Masks" / "Anomaly" / "0000.png")
    visa = VisA(tmp_path / "visa", 16)
    assert visa.categories() == ["candle"]
    assert len(visa.records("candle", "train")) == 8
    assert sum(r.label for r in visa.records("candle", "test")) == 1

    m = tmp_path / "m2ad" / "bird"
    _img(m / "train" / "good" / "0001_v01_i03.png")
    _img(m / "test" / "crack" / "0002_v02_i07.png")
    ds = M2AD(tmp_path / "m2ad", 16)
    assert ds.records("bird", "test")[0].lighting == "i07"
    assert parse_illumination("x_v1") is None

    f = tmp_path / "own" / "coin"
    for i in range(8):
        _img(f / "good" / "lampA" / f"{i}.jpg")
    _img(f / "defect" / "d0.jpg")
    _mask(f / "masks" / "d0.png")
    own = FolderDataset(tmp_path / "own", 16)
    n = sum(len(own.records("coin", s)) for s in ("train", "validation", "test"))
    assert n == 9
    assert own.records("coin", "train")[0].lighting == "lampA"


def test_few_shot_sampler() -> None:
    ds = SyntheticDataset(image_size=32, n_train=10)
    recs = ds.records("synthetic_a", "train")
    a = few_shot(recs, 4, seed=1)
    b = few_shot(recs, 4, seed=1)
    c = few_shot(recs, 4, seed=2)
    assert [r.path for r in a] == [r.path for r in b]
    assert len(a) == 4 and len({r.path for r in a}) == 4
    assert [r.path for r in a] != [r.path for r in c]
    assert len(few_shot(recs, 50, seed=0)) == 10


def test_synthetic_dataset_items() -> None:
    ds = SyntheticDataset(image_size=64)
    test = ds.records("synthetic_a", "test")
    items = [ds.load(r) for r in test[:4]]
    assert items[1]["label"] == 1 and items[1]["mask"].sum() > 0
    assert items[0]["mask"].sum() == 0
    assert all(it["image"].shape == (64, 64, 3) for it in items)
    again = ds.load(test[1])
    assert np.array_equal(again["image"], items[1]["image"])  # deterministic
