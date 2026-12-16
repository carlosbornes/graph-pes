from __future__ import annotations

import warnings

import torch
from e3nn import o3
from torch import nn

from graph_pes.atomic_graph import AtomicGraph
from graph_pes.utils.nn import PerElementParameter
from graph_pes.utils.shift_and_scale import (
    guess_per_element_mean_and_var,
    guess_per_element_per_atom_mean_and_var,
)


class LocalEnergiesScaler(nn.Module):
    """
    Scale the local energies by a per-element scaling factor.

    See :func:`~graph_pes.utils.shift_and_scale.guess_per_element_mean_and_var`
    for how the scaling factors are estimated from the training data.
    """

    def __init__(self):
        super().__init__()
        self.per_element_scaling = PerElementParameter.of_length(
            1,
            default_value=1.0,
            requires_grad=True,
        )
        """
        The per-element scaling factors. 
        (:class:`~graph_pes.utils.nn.PerElementParameter`)
        """

    def forward(
        self,
        local_energies: torch.Tensor,
        graph: AtomicGraph,
    ) -> torch.Tensor:
        """
        Scale the local energies by the per-element scaling factor.
        """
        scales = self.per_element_scaling[graph.Z].squeeze()
        return local_energies.squeeze() * scales

    # add typing for mypy etc
    def __call__(
        self, local_energies: torch.Tensor, graph: AtomicGraph
    ) -> torch.Tensor:
        return super().__call__(local_energies, graph)

    @torch.no_grad()
    def pre_fit(self, graphs: AtomicGraph):
        """
        Pre-fit the per-element scaling factors.

        Parameters
        ----------
        graphs
            The training data.
        """
        if "energy" not in graphs.properties:
            warnings.warn(
                "No energy data found in training data: can't estimate "
                "per-element scaling factors for local energies.",
                stacklevel=2,
            )
            return

        means, variances = guess_per_element_mean_and_var(
            graphs.properties["energy"], graphs
        )
        for Z, var in variances.items():
            self.per_element_scaling[Z] = torch.sqrt(torch.tensor(var))

    def non_decayable_parameters(self) -> list[torch.nn.Parameter]:
        """The ``per_element_scaling`` parameter should not be decayed."""
        return [self.per_element_scaling]

    def __repr__(self):
        return self.per_element_scaling._repr(alias=self.__class__.__name__)


class LocalTensorScaler(nn.Module):
    """
    Scale the local energies by a per-element scaling factor.

    See :func:`~graph_pes.utils.shift_and_scale.guess_per_element_mean_and_var`
    for how the scaling factors are estimated from the training data.
    """

    def __init__(self, length):
        super().__init__()
        self.per_element_scaling = PerElementParameter.of_length(
            length, requires_grad=True
        )
        """
        The per-element scaling factors. 
        (:class:`~graph_pes.utils.nn.PerElementParameter`)
        """

    def forward(
        self,
        local_energies: torch.Tensor,
        graph: AtomicGraph,
    ) -> torch.Tensor:
        """
        Scale the local energies by the per-element scaling factor.
        """
        scales = self.per_element_scaling[graph.Z].squeeze()
        return local_energies.squeeze() * scales

    # add typing for mypy etc
    def __call__(
        self, local_energies: torch.Tensor, graph: AtomicGraph
    ) -> torch.Tensor:
        return super().__call__(local_energies, graph)

    @torch.no_grad()
    def pre_fit(self, graphs: AtomicGraph):
        """
        Pre-fit the per-element scaling factors.

        Parameters
        ----------
        graphs
            The training data.
        """
        if "tensor" not in graphs.properties:
            warnings.warn(
                "No tensor data found in training data: can't estimate "
                "per-element scaling factors for local energies.",
                stacklevel=2,
            )
            return

        _, variances = guess_per_element_per_atom_mean_and_var(
            graphs.properties["tensor"], graphs
        )
        for Z, var in variances.items():
            self.per_element_scaling[Z] = torch.sqrt(torch.tensor(var))

    def non_decayable_parameters(self) -> list[torch.nn.Parameter]:
        """The ``per_element_scaling`` parameter should not be decayed."""
        return [self.per_element_scaling]

    def __repr__(self):
        return self.per_element_scaling._repr(alias=self.__class__.__name__)


class IrrepTensorScaler(nn.Module):
    """
    Scale atomic tensors by one factor per element and per irrep.

    Unlike :class:`LocalTensorScaler`, which learns a factor per component,
    all components of an irrep share a factor, as required for equivariance.

    Parameters
    ----------
    irreps
        The irreps of the target tensor, e.g. ``"0e+1e+2e"``.
    """

    def __init__(self, irreps: str | o3.Irreps):
        super().__init__()
        dims = [ir.dim for mul, ir in o3.Irreps(irreps) for _ in range(mul)]
        self.n_irreps = len(dims)
        self.register_buffer(
            "irrep_of_component",
            torch.tensor([i for i, d in enumerate(dims) for _ in range(d)]),
        )
        self.per_element_scaling = PerElementParameter.of_length(
            self.n_irreps, default_value=1.0, requires_grad=True
        )
        """
        The per-element scaling factors. 
        (:class:`~graph_pes.utils.nn.PerElementParameter`)
        """

    def forward(
        self, tensors: torch.Tensor, graph: AtomicGraph
    ) -> torch.Tensor:
        scales = self.per_element_scaling[graph.Z].view(-1, self.n_irreps)
        return (tensors * scales[:, self.irrep_of_component]).squeeze()

    # add typing for mypy etc
    def __call__(
        self, tensors: torch.Tensor, graph: AtomicGraph
    ) -> torch.Tensor:
        return super().__call__(tensors, graph)

    @torch.no_grad()
    def pre_fit(self, graphs: AtomicGraph):
        """
        Pre-fit the factors, pooling the variance over each irrep.

        Parameters
        ----------
        graphs
            The training data.
        """
        if "tensor" not in graphs.properties:
            warnings.warn(
                "No tensor data found in training data: can't estimate "
                "per-element scaling factors for atomic tensors.",
                stacklevel=2,
            )
            return

        _, variances = guess_per_element_per_atom_mean_and_var(
            graphs.properties["tensor"], graphs
        )
        component = self.irrep_of_component.cpu()
        for Z, var in variances.items():
            var = torch.as_tensor(var).reshape(-1)
            for i in range(self.n_irreps):
                self.per_element_scaling[Z, i] = (
                    var[component == i].mean() ** 0.5
                )

    def non_decayable_parameters(self) -> list[torch.nn.Parameter]:
        """The ``per_element_scaling`` parameter should not be decayed."""
        return [self.per_element_scaling]

    def __repr__(self):
        return self.per_element_scaling._repr(alias=self.__class__.__name__)
