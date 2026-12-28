import math
from collections.abc import Callable

import torch
from ml4gw.transforms import IIRFilter
from ml4gw.waveforms.generator import TimeDomainCBCWaveformGenerator

from .generator import WaveformGenerator


class FFTFiltFilt(torch.nn.Module):
    """
    Forward-backward filtering with the coefficients of an
    `ml4gw.transforms.IIRFilter`, giving the same output. `IIRFilter` steps
    through the samples one by one, which can take seconds per batch on a GPU.

    Args:
        iir_filter:
            Filter to take the coefficients from
        pad:
            Number of zeros added to the signal, so that the filter's response
            doesn't wrap around. Must be longer than its impulse response.
    """

    def __init__(self, iir_filter: IIRFilter, pad: int):
        super().__init__()
        self.pad = pad
        self.register_buffer("a", iir_filter.a)
        self.register_buffer("b", iir_filter.b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.size(-1)
        n = 2 ** math.ceil(math.log2(size + self.pad))
        response = torch.fft.rfft(self.b, n) / torch.fft.rfft(self.a, n)
        for _ in range(2):
            x = torch.fft.irfft(torch.fft.rfft(x, n) * response, n)
            x = x[..., :size].flip(-1)
        return x


class CBCGenerator(WaveformGenerator):
    def __init__(
        self,
        *args,
        approximant: Callable,
        duration: float,
        f_min: float,
        f_ref: float,
        **kwargs,
    ):
        """
        A lightweight wrapper around
        `ml4gw.waveforms.generator.TimeDomainCBCWaveformGenerator`
        to make it compatible with
        `aframe.train.train.data.waveforms.generator.WaveformGenerator`.
        Args:
            *args:
                Positional arguments passed to
                `aframe.train.train.data.waveforms.generator.WaveformGenerator`
            approximant:
                A callable that takes parameter tensors
                and returns the cross and plus polarizations.
                For example, `ml4gw.waveforms.IMRPhenomD()`
            duration:
                Duration of the waveform in seconds
            f_min:
                Lowest frequency at which waveform signal content
                is generated
            f_ref:
                Reference frequency
            **kwargs:
                Keyword arguments passed to
                `aframe.train.train.data.waveforms.generator.WaveformGenerator`
        """
        super().__init__(*args, **kwargs)

        self.approximant = approximant
        self.f_ref = f_ref
        self.waveform_generator = TimeDomainCBCWaveformGenerator(
            approximant,
            self.sample_rate,
            duration,
            f_min,
            f_ref,
            self.right_pad,
        )
        # The impulse response of the highpass lasts for tens of cycles
        self.waveform_generator.highpass = FFTFiltFilt(
            self.waveform_generator.highpass,
            pad=int(80 / f_min * self.sample_rate),
        )

    def forward(self, **parameters) -> torch.Tensor:
        hc, hp = self.waveform_generator(**parameters)
        waveforms = torch.stack([hc, hp], dim=1)
        hc, hp = waveforms.transpose(1, 0)
        return hc.float(), hp.float()
