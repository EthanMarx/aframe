from collections.abc import Callable

import torch
from ml4gw.distributions import PowerLaw, Sine, UniformComovingVolume
from ml4gw.waveforms.conversion import bilby_spins_to_lalsim


class AframePrior:
    def __init__(
        self,
        priors: dict[str, torch.distributions.Distribution],
        conversion_function: Callable | None = None,
        constraint_function: Callable | None = None,
    ):
        """
        A class for sampling parameters from a prior distribution

        Args:
            priors:
                A dictionary of parameter samplers that take an integer N
                and return a tensor of shape (N, ...) representing
                samples from the prior distribution
            conversion_function:
                A callable that takes a dictionary of sampled parameters
                and returns a dictionary of waveform generation parameters
            constraint_function:
                A callable that takes a dictionary of sampled parameters,
                discards any that don't satisfy the constraint, and returns
                the remaining parameters
        """
        super().__init__()
        self.priors = priors
        self.conversion_function = conversion_function or (lambda x: x)
        self.constraint_function = constraint_function or (lambda x: x)

    def __call__(
        self,
        N: int,
        device: str = "cpu",
    ) -> dict[str, torch.Tensor]:
        """
        Generates random samples from the prior

        Args:
            N: Number of samples to generate
            device: Device to place the samples
        """
        # sample parameters from prior
        parameters = {
            k: v.sample((N,)).to(device) for k, v in self.priors.items()
        }
        # perform any necessary conversions
        # to from sampled parameters to
        # waveform generation parameters
        parameters = self.conversion_function(parameters)

        # Discard any samples that don't meet the constraint
        parameters = self.constraint_function(parameters)

        keys = list(parameters.keys())
        while len(parameters[keys[0]]) < N:
            new_params = {
                k: v.sample((N,)).to(device) for k, v in self.priors.items()
            }
            new_params = self.conversion_function(parameters)
            new_params = self.constraint_function(parameters)
            parameters = {
                key: torch.cat([parameters[key], new_params[key]])
                for key in keys
            }

        return {k: v[:N] for k, v in parameters.items()}

    def log_prob(self, samples: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Calculate the log probability of samples under the prior.
        TODO: This calculation is incorrect if a constraint function
        is specified. We don't use this function anywhere currently,
        so not too big a deal, but we'll need to fix this if we do.

        Args:
            samples:
                Dictionary where key is parameter and
                value is tensor of samples
        """

        first = samples[list(samples.keys())[0]]
        log_probs = torch.ones(len(first), device=first.device)
        for param, tensor in samples.items():
            log_probs += self.priors[param].log_prob(tensor).to(first.device)
        return log_probs


class EndO3RatesAndPopsBBH(AframePrior):
    """
    The BBH population of `priors.priors.end_o3_ratesandpops`, for generating
    training waveforms on the fly from the same distribution that the
    pipeline draws validation and testing waveforms from.

    Source-frame masses follow p(mass_1) ~ mass_1^-2.35 and
    p(mass_2 | mass_1) ~ mass_2 for mass_2 < mass_1, redshifts are uniform in
    comoving volume, and spins are isotropic with uniform magnitudes. Returns
    detector-frame masses and lalsimulation spins.

    Every waveform has the same distance, since training rescales each to a
    sampled SNR.

    Args:
        f_ref:
            Reference frequency in Hz, at which the spins are defined. Should
            be the same as the waveform generator's.
        min_mass, max_mass:
            Bounds of both source-frame masses in solar masses
        max_redshift:
            Upper bound of the redshift
        distance:
            Luminosity distance of every waveform in Mpc
    """

    def __init__(
        self,
        f_ref: float,
        min_mass: float = 5,
        max_mass: float = 100,
        max_redshift: float = 2,
        distance: float = 1000,
    ):
        uniform = torch.distributions.Uniform
        super().__init__(
            priors={
                "mass_1": PowerLaw(min_mass, max_mass, -2.35),
                "mass_2_quantile": uniform(0, 1),
                "redshift": UniformComovingVolume(0, max_redshift),
                "theta_jn": Sine(),
                "phic": uniform(0, 2 * torch.pi),
                "a_1": uniform(0, 0.998),
                "a_2": uniform(0, 0.998),
                "tilt_1": Sine(),
                "tilt_2": Sine(),
                "phi_12": uniform(0, 2 * torch.pi),
                "phi_jl": uniform(0, 2 * torch.pi),
            },
            conversion_function=self.to_waveform_parameters,
        )
        self.f_ref = f_ref
        self.min_mass = min_mass
        self.distance = distance

    def to_waveform_parameters(
        self, samples: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        # IMRPhenomPv2 returns NaNs if the masses are equal to within rounding,
        # which in single precision is about one waveform in a thousand
        samples = {key: value.double() for key, value in samples.items()}
        mass_1 = samples["mass_1"]
        # Inverse CDF of p(mass_2) ~ mass_2 between min_mass and mass_1
        mass_2 = torch.sqrt(
            self.min_mass**2
            + samples["mass_2_quantile"] * (mass_1**2 - self.min_mass**2)
        )
        mass_2 = torch.minimum(mass_2, mass_1 * (1 - 1e-6))
        mass_1 = mass_1 * (1 + samples["redshift"])
        mass_2 = mass_2 * (1 + samples["redshift"])

        inclination, s1x, s1y, s1z, s2x, s2y, s2z = bilby_spins_to_lalsim(
            samples["theta_jn"],
            samples["phi_jl"],
            samples["tilt_1"],
            samples["tilt_2"],
            samples["phi_12"],
            samples["a_1"],
            samples["a_2"],
            mass_1,
            mass_2,
            self.f_ref,
            samples["phic"],
        )
        return {
            "mass_1": mass_1,
            "mass_2": mass_2,
            "chirp_mass": (mass_1 * mass_2) ** 0.6 / (mass_1 + mass_2) ** 0.2,
            "mass_ratio": mass_2 / mass_1,
            "distance": torch.full_like(mass_1, self.distance),
            "phic": samples["phic"],
            "inclination": inclination,
            "s1x": s1x,
            "s1y": s1y,
            "s1z": s1z,
            "s2x": s2x,
            "s2y": s2y,
            "s2z": s2z,
        }


class ParameterTransformer(torch.nn.Module):
    """
    Helper class for applying preprocessing
    transformations to inference parameters
    """

    def __init__(self, **transforms: Callable):
        super().__init__()
        self.transforms = transforms

    def forward(
        self,
        parameters: dict[str, torch.Tensor],
    ):
        # transform parameters
        transformed = {k: v(parameters[k]) for k, v in self.transforms.items()}
        # update parameter dict
        parameters.update(transformed)
        return parameters
