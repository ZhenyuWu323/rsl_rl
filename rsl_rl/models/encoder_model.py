from __future__ import annotations

import copy
import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.modules import MLP, EmpiricalNormalization, HiddenState
from rsl_rl.modules.distribution import Distribution
from rsl_rl.utils import resolve_class, unpad_trajectories


class EncoderDecoderModel(nn.Module):
    """MLP encoder to a latent, MLP decoder from the latent and observations to the output.

    The encoder reads the ``encoder_obs_set`` observations, the decoder the latent concatenated with the
    ``decoder_obs_set`` observations. Observation normalization applies to the two observation inputs, never to the
    latent.
    """

    is_recurrent: bool = False
    """Whether the model contains a recurrent module."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        encoder_obs_set: str,
        decoder_obs_set: str,
        latent_dim: int,
        encoder_hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        decoder_hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "relu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        freeze_encoder: bool = False,
    ) -> None:
        """Initialize the encoder-decoder model.

        Args:
            obs: Observation dictionary.
            obs_groups: Dictionary mapping observation sets to lists of observation groups.
            obs_set: Observation set the algorithm assigns to this model (e.g. "actor"). Not read: the inputs come
                from ``encoder_obs_set`` and ``decoder_obs_set``.
            output_dim: Dimension of the output.
            encoder_obs_set: Observation set fed to the encoder.
            decoder_obs_set: Observation set fed to the decoder after the latent.
            latent_dim: Dimension of the latent.
            encoder_hidden_dims: Hidden dimensions of the encoder MLP.
            decoder_hidden_dims: Hidden dimensions of the decoder MLP.
            activation: Activation function of both MLPs.
            obs_normalization: Whether to normalize the encoder and decoder observations.
            distribution_cfg: Configuration dictionary for the output distribution. If provided, the model outputs
                stochastic values sampled from the distribution.
            freeze_encoder: Whether the encoder is excluded from training: its parameters do not take gradients
                and its observation normalization keeps its statistics. The decoder and the distribution train.
        """
        super().__init__()

        # get obs
        self.obs_dict = self.__get_obs_dim(obs, obs_groups, encoder_obs_set, decoder_obs_set)
        self.encoder_obs_groups, self.encoder_obs_dim = self.obs_dict["encoder"]
        self.decoder_obs_groups, self.decoder_obs_dim = self.obs_dict["decoder"]

        # observation normalization
        self.obs_normalization = obs_normalization
        if obs_normalization:
            self.encoder_obs_normalization = EmpiricalNormalization(self.encoder_obs_dim)
            self.decoder_obs_normalization = EmpiricalNormalization(self.decoder_obs_dim)
        else:
            self.encoder_obs_normalization = nn.Identity()
            self.decoder_obs_normalization = nn.Identity()

        # distribution
        if distribution_cfg is not None:
            dist_class, dist_cfg = resolve_class(distribution_cfg)
            self.distribution: Distribution | None = dist_class(output_dim, **dist_cfg)
            decoder_output_dim = self.distribution.input_dim
        else:
            self.distribution = None
            decoder_output_dim = output_dim

        # encoder
        self.encoder = MLP(self.encoder_obs_dim, latent_dim, encoder_hidden_dims, activation=activation)
        self.decoder = MLP(
            latent_dim + self.decoder_obs_dim, decoder_output_dim, decoder_hidden_dims, activation=activation
        )

        # initialize distribution parameters
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.decoder)

        # freeze the encoder
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            self.encoder.requires_grad_(False)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState | None = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        """Output of the model. Shape (batch, output_dim).

        Args:
            obs: Observation dictionary.
            masks: Trajectory masks of a padded recurrent mini-batch; when given, the observations are unpadded.
            hidden_state: Unused; the model is not recurrent.
            stochastic_output: Sample from the output distribution instead of returning its deterministic output.
                No effect without a distribution.
        """
        # unpad obs if model is non-recurrent
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        # process encoder obs
        encoder_obs = torch.cat([obs[obs_group] for obs_group in self.encoder_obs_groups], dim=-1)
        encoder_obs = self.encoder_obs_normalization(encoder_obs)
        latent = torch.tanh(self.encoder(encoder_obs))  # latent is bounded to [-1, 1]
        # process decoder obs
        decoder_obs = torch.cat([obs[obs_group] for obs_group in self.decoder_obs_groups], dim=-1)
        decoder_obs = self.decoder_obs_normalization(decoder_obs)
        decoder_output = self.decoder(torch.cat([latent, decoder_obs], dim=-1))

        # sample from distribution if stochastic
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(decoder_output)
                return self.distribution.sample()
            return self.distribution.deterministic_output(decoder_output)
        return decoder_output

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        """Reset the internal state for recurrent models (no-op)."""
        pass

    def get_hidden_state(self) -> HiddenState:
        """Return the recurrent hidden state (``None`` for MLP)."""
        return None

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        """Detach the recurrent hidden state for truncated backpropagation (no-op)."""
        pass

    @property
    def output_mean(self) -> torch.Tensor:
        """Return the mean of the current output distribution."""
        return self.distribution.mean

    @property
    def output_std(self) -> torch.Tensor:
        """Return the standard deviation of the current output distribution."""
        return self.distribution.std

    @property
    def output_entropy(self) -> torch.Tensor:
        """Return the entropy of the current output distribution."""
        return self.distribution.entropy

    @property
    def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
        """Return raw parameters of the current output distribution."""
        return self.distribution.params

    def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        """Compute log-probabilities of outputs under the current distribution."""
        return self.distribution.log_prob(outputs)

    def get_kl_divergence(
        self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Compute KL divergence between two parameterizations of the distribution."""
        return self.distribution.kl_divergence(old_params, new_params)

    def as_jit(self) -> nn.Module:
        """Return a version of the model compatible with Torch JIT export. Inputs: encoder obs, decoder obs."""
        return _TorchEncoderDecoderModel(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        """Return a version of the model compatible with ONNX export. Inputs: encoder obs, decoder obs."""
        return _OnnxEncoderDecoderModel(self, verbose)

    def update_normalization(self, obs: TensorDict) -> None:
        """Update observation-normalization statistics from a batch of observations."""
        if self.obs_normalization:
            # update encoder normalization
            if not self.freeze_encoder:
                encoder_obs = torch.cat([obs[obs_group] for obs_group in self.encoder_obs_groups], dim=-1)
                self.encoder_obs_normalization.update(encoder_obs)
            # update decoder normalization
            decoder_obs = torch.cat([obs[obs_group] for obs_group in self.decoder_obs_groups], dim=-1)
            self.decoder_obs_normalization.update(decoder_obs)

    def __get_obs_dim(
        self, obs: TensorDict, obs_groups: dict[str, list[str]], encoder_obs_set: str, decoder_obs_set: str
    ) -> dict[str, tuple[list[str], int]]:
        """Get the dimension of each observation group."""
        encoder_obs_groups = obs_groups[encoder_obs_set]
        encoder_obs_dim = 0
        decoder_obs_groups = obs_groups[decoder_obs_set]
        decoder_obs_dim = 0

        # compute the dimension of each observation group
        for obs_group in encoder_obs_groups:
            if len(obs[obs_group].shape) != 2:
                raise ValueError(
                    f"The MLP model only supports 1D observations, got shape {obs[obs_group].shape} for '{obs_group}'."
                )
            encoder_obs_dim += obs[obs_group].shape[-1]
        for obs_group in decoder_obs_groups:
            if len(obs[obs_group].shape) != 2:
                raise ValueError(
                    f"The MLP model only supports 1D observations, got shape {obs[obs_group].shape} for '{obs_group}'."
                )
            decoder_obs_dim += obs[obs_group].shape[-1]

        return {
            "encoder": (encoder_obs_groups, encoder_obs_dim),
            "decoder": (decoder_obs_groups, decoder_obs_dim),
        }


class _TorchEncoderDecoderModel(nn.Module):
    """TorchScript-compatible version of ``EncoderDecoderModel``."""

    def __init__(self, model: EncoderDecoderModel) -> None:
        super().__init__()
        self.encoder_obs_normalizer = copy.deepcopy(model.encoder_obs_normalization)
        self.decoder_obs_normalizer = copy.deepcopy(model.decoder_obs_normalization)
        self.encoder = copy.deepcopy(model.encoder)
        self.decoder = copy.deepcopy(model.decoder)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def forward(
        self,
        x_encoder: torch.Tensor,
        x_decoder: torch.Tensor,
    ) -> torch.Tensor:
        """Deterministic output from the concatenated encoder and decoder observations. Shape (batch, output_dim)."""
        x_encoder = self.encoder_obs_normalizer(x_encoder)
        latent = torch.tanh(self.encoder(x_encoder))
        x_decoder = self.decoder_obs_normalizer(x_decoder)
        decoder_output = self.decoder(torch.cat([latent, x_decoder], dim=-1))
        return self.deterministic_output(decoder_output)

    @torch.jit.export
    def reset(self) -> None:
        """Reset the internal state for recurrent models (no-op)."""
        pass


class _OnnxEncoderDecoderModel(nn.Module):
    """ONNX-compatible version of ``EncoderDecoderModel``."""

    is_recurrent: bool = False

    def __init__(self, model: EncoderDecoderModel, verbose: bool) -> None:
        super().__init__()
        self.verbose = verbose
        self.encoder_obs_normalizer = copy.deepcopy(model.encoder_obs_normalization)
        self.decoder_obs_normalizer = copy.deepcopy(model.decoder_obs_normalization)
        self.encoder = copy.deepcopy(model.encoder)
        self.decoder = copy.deepcopy(model.decoder)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()
        self.encoder_obs_dim = model.encoder_obs_dim
        self.decoder_obs_dim = model.decoder_obs_dim

    def forward(
        self,
        x_encoder: torch.Tensor,
        x_decoder: torch.Tensor,
    ) -> torch.Tensor:
        """Deterministic output from the concatenated encoder and decoder observations. Shape (batch, output_dim)."""
        x_encoder = self.encoder_obs_normalizer(x_encoder)
        latent = torch.tanh(self.encoder(x_encoder))
        x_decoder = self.decoder_obs_normalizer(x_decoder)
        decoder_output = self.decoder(torch.cat([latent, x_decoder], dim=-1))
        return self.deterministic_output(decoder_output)

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Get dummy inputs for ONNX export."""
        x_encoder = torch.zeros(1, self.encoder_obs_dim)
        x_decoder = torch.zeros(1, self.decoder_obs_dim)
        return x_encoder, x_decoder

    @property
    def input_names(self) -> list[str]:
        """ONNX input names: the concatenated encoder observations, then the decoder observations."""
        return ["obs_encoder", "obs_decoder"]

    @property
    def output_names(self) -> list[str]:
        """ONNX output name."""
        return ["actions"]
