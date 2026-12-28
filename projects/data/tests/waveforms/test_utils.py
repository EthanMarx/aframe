import h5py
import numpy as np
import pytest
from data.waveforms.utils import compute_psds


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_compute_psds_does_not_underflow(tmp_path, dtype):
    """
    PSDs of physical strain are ~1e-46, too small for single precision,
    so single precision background has to be promoted
    """
    sample_rate, asd = 2048, 1e-23
    sigma = asd * (sample_rate / 2) ** 0.5
    rng = np.random.default_rng(0)
    fname = tmp_path / "background.hdf5"
    with h5py.File(fname, "w") as f:
        for ifo in ["H1", "L1"]:
            noise = rng.normal(0, sigma, 256 * sample_rate)
            dataset = f.create_dataset(ifo, data=noise.astype(dtype))
            dataset.attrs["x0"] = 0
            dataset.attrs["dx"] = 1 / sample_rate

    psds = compute_psds(fname, ["H1", "L1"], 1 / 8).numpy()
    # the first and last bins aren't doubled for a one-sided PSD
    np.testing.assert_allclose(
        np.median(psds[:, 1:-1], axis=-1) ** 0.5, asd, rtol=0.05
    )
    assert (psds > 0).all()
