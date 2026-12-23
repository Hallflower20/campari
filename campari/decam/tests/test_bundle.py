"""Round trips of the bundle file format."""

import numpy as np
import pytest

from campari.decam.bundle import StampSet, merge_shards, read_stampset, write_stampset
from campari.decam.simulate import simulate_stampset, write_simulated_bundle


def assert_same(a, b):
    np.testing.assert_array_equal(a.epochs, b.epochs)
    for label in ("image", "mask", "psf_grid"):
        np.testing.assert_array_equal(getattr(a, label), getattr(b, label))
    assert a.wcs == b.wcs


def test_round_trip(tmp_path):
    expected, _ = simulate_stampset(mjds=[3.0, 1.0, 2.0], seed=1)
    path, _ = write_simulated_bundle(tmp_path / "SIM.h5", mjds=[3.0, 1.0, 2.0], seed=1)
    got = read_stampset(path)
    assert_same(got, expected)
    assert (got.attrs["name"], got.attrs["ra"], got.attrs["kind"]) == ("SIM0001", 35.0, "bundle")
    assert [p.name for p in tmp_path.iterdir()] == ["SIM.h5"]  # no temporary file left


def test_band_sorts_by_mjd():
    a, _ = simulate_stampset(mjds=[3.0, 1.0], band="r", seed=1)
    b, _ = simulate_stampset(mjds=[2.0], band="i", seed=2)
    both = StampSet.concatenate([a, b])
    assert list(both.band("r").epochs["mjd"]) == [1.0, 3.0]
    assert len(both.band("i")) == 1 and len(both.band("g")) == 0


def test_merge_shards(tmp_path):
    sets = {name: simulate_stampset(name=name, ra=ra, mjds=[2.0, 1.0], seed=k)[0]
            for k, (name, ra) in enumerate({"A": 10.0, "B": 20.0}.items())}
    shards = []
    for k in range(2):  # one shard per exposure, each holding both targets
        shard = StampSet.concatenate([s.select(np.array([k])) for s in sets.values()], attrs={"recipe": "X"})
        shards.append(write_stampset(tmp_path / f"shard{k}.h5", shard, "shard"))
    written = merge_shards(shards, tmp_path / "out", {"A": (10.0, -6.0), "B": (20.0, -6.0), "C": (30.0, 0.0)})
    assert sorted(written) == ["A", "B"]
    merged = read_stampset(written["B"])
    assert_same(merged, sets["B"].select(np.array([1, 0])))
    assert merged.attrs["recipe"] == "X"
    with pytest.raises(ValueError, match="duplicate"):
        merge_shards(shards + shards[:1], tmp_path / "out2", {"A": (10.0, -6.0)})


def test_rejects_other_files(tmp_path):
    import h5py
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f["a"] = [1]
    with pytest.raises(ValueError, match="not a"):
        read_stampset(tmp_path / "x.h5")
