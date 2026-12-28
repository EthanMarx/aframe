import torch
from ml4gw.transforms import IIRFilter
from ml4gw.waveforms import IMRPhenomPv2
from train.data.waveforms.generator.cbc import FFTFiltFilt
from train.prior import EndO3RatesAndPopsBBH


def test_fft_filtfilt_matches_iir_filter():
    sample_rate = 2048
    iir_filter = IIRFilter(
        8, 14 / (sample_rate / 2), btype="highpass", ftype="butterworth"
    )
    fft_filter = FFTFiltFilt(iir_filter, pad=4 * sample_rate)
    x = torch.randn(4, 4 * sample_rate, dtype=torch.float64)
    expected = iir_filter(x)
    error = (fft_filter(x) - expected).abs().max()
    assert error < 1e-3 * expected.abs().max()


def test_masses_are_never_equal():
    """
    IMRPhenomPv2 returns NaNs for masses that are equal to within rounding
    """
    prior = EndO3RatesAndPopsBBH(f_ref=50)
    samples = {name: dist.sample((8,)) for name, dist in prior.priors.items()}
    samples["mass_2_quantile"] = torch.ones(8)
    params = prior.to_waveform_parameters(samples)
    assert (params["mass_2"] < params["mass_1"]).all()

    approximant = IMRPhenomPv2()
    frequencies = torch.arange(20, 1024, 0.5, dtype=torch.float64)
    cross, plus = approximant(frequencies, f_ref=50, **params)
    assert torch.isfinite(cross).all()
    assert torch.isfinite(plus).all()
