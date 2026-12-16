import warnings

import e3nn.util.jit
import pytest
import torch
from ase import Atoms
from ase.build import molecule
from e3nn import o3

from graph_pes import AtomicGraph
from graph_pes.models import (
    IsotropicTensorOffset,
    LearnableTensorOffset,
    TensorAdditionModel,
    TensorMACE,
)
from graph_pes.models.components.scaling import (
    IrrepTensorScaler,
    LocalTensorScaler,
)
from graph_pes.models.e3nn.utils import GatedTPReadOut, NonLinearTPReadOut

CUTOFF = 3.0
HIDDEN = "0e + 1o + 2e + 3o"
FEATURES = o3.Irreps("8x0e + 8x1o + 8x2e + 8x3o")
TARGETS = ["0e+1e+2e", "2e"]

known_bug = pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="not equivariant"
)


def operations() -> list[torch.Tensor]:
    torch.manual_seed(1)
    R = o3.rand_matrix()
    return [R, -torch.eye(3), -R]


def make_model(target: str, method: str = "gated_tp") -> TensorAdditionModel:
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        many_body = TensorMACE(
            elements=["H", "C", "O"],
            cutoff=CUTOFF,
            channels=8,
            hidden_irreps=HIDDEN,
            l_max=3,
            layers=2,
            target_method=method,
            number_of_tps=8,
            irrep_tp="3o",
            target_tensor_irreps=target,
        )
    length = o3.Irreps(target).dim
    offset = (
        IsotropicTensorOffset(target)
        if method == "gated_tp"
        else LearnableTensorOffset(length)
    )
    # mimic fitted (i.e. non-trivial) scales and offsets
    with torch.no_grad():
        many_body.scaler.per_element_scaling.data.uniform_(0.5, 2.0)
        offset._offsets.data.uniform_(-1.0, 1.0)
    return TensorAdditionModel(many_body=many_body, offset=offset).eval()


def predict(model: torch.nn.Module, atoms: Atoms) -> torch.Tensor:
    graph = AtomicGraph.from_ase(atoms, cutoff=CUTOFF)
    return model(graph)["tensor"].detach()


def check_model(model: TensorAdditionModel, target: str):
    atoms = molecule("CH3CH2OH")
    reference = predict(model, atoms)
    for R in operations():
        D = o3.Irreps(target).D_from_matrix(R)
        new_atoms = atoms.copy()
        new_atoms.positions = atoms.positions @ R.numpy().T
        torch.testing.assert_close(
            predict(model, new_atoms), reference @ D.T, atol=1e-4, rtol=1e-4
        )


@pytest.mark.parametrize("target", TARGETS)
def test_gated_tp_equivariance(target: str):
    check_model(make_model(target), target)


@known_bug
@pytest.mark.parametrize("target", TARGETS)
def test_tensor_product_equivariance(target: str):
    check_model(make_model(target, "tensor_product"), target)


def check_readout(readout: torch.nn.Module):
    x = FEATURES.randn(10, -1)
    out = o3.Irreps("0e+1e+2e")
    for R in operations():
        torch.testing.assert_close(
            readout(x @ FEATURES.D_from_matrix(R).T),
            readout(x) @ out.D_from_matrix(R).T,
            atol=1e-4,
            rtol=1e-4,
        )


def test_gated_readout_equivariance():
    check_readout(GatedTPReadOut(FEATURES, "0e+1e+2e", 4, hidden_dim=8))


@known_bug
def test_non_linear_tp_readout_equivariance():
    check_readout(
        NonLinearTPReadOut(
            FEATURES,
            output_irreps="0e+1e+2e",
            hidden_dim=8,
            number_of_tps=8,
            tp_target="3o",
        )
    )


@pytest.mark.parametrize(
    "scaler",
    [
        IrrepTensorScaler("0e+1e+2e"),
        pytest.param(LocalTensorScaler(9), marks=known_bug),
    ],
)
def test_scaler_equivariance(scaler: torch.nn.Module):
    scaler.per_element_scaling.data.uniform_(0.5, 2.0)
    graph = AtomicGraph.from_ase(molecule("CH3CH2OH"), cutoff=CUTOFF)
    irreps = o3.Irreps("0e+1e+2e")
    x = irreps.randn(len(graph.Z), -1)
    for R in operations():
        D = irreps.D_from_matrix(R)
        torch.testing.assert_close(
            scaler(x @ D.T, graph), scaler(x, graph) @ D.T
        )


def test_gated_tp_on_inversion_centre():
    # C sits on an inversion centre: all even-parity parts are allowed by
    # symmetry, so they must not be forced to vanish
    pairs = [(1.1, 0.3, 0.2), (-0.4, 1.4, 0.1), (0.2, -0.3, 1.7)]
    positions = [(0, 0, 0)]
    for x, y, z in pairs:
        positions += [(x, y, z), (-x, -y, -z)]
    atoms = Atoms("COOHHHH", positions=positions)

    model = make_model("0e+1e+2e")["many_body"]
    centre = predict(model, atoms)[0]
    assert centre[0].abs() > 1e-5
    assert centre[4:].norm() > 1e-5


@pytest.mark.parametrize("target", TARGETS)
def test_gated_tp_scripting(target: str, tmp_path):
    model = make_model(target)
    atoms = molecule("CH3CH2OH")
    reference = predict(model, atoms)

    scripted = e3nn.util.jit.script(model)
    torch.jit.save(scripted, tmp_path / "model.pt")
    loaded = torch.jit.load(tmp_path / "model.pt")
    graph = AtomicGraph.from_ase(atoms, cutoff=CUTOFF)
    torch.testing.assert_close(loaded(graph)["tensor"], reference)


def test_tensor_scaler_pre_fit():
    torch.manual_seed(0)
    graph = AtomicGraph.from_ase(molecule("CH3CH2OH"), cutoff=CUTOFF)
    graph.properties["tensor"] = torch.randn(len(graph.Z), 9)
    scaler = IrrepTensorScaler("0e+1e+2e")
    scaler.pre_fit(graph)
    assert scaler.per_element_scaling[1].shape == (3,)
    assert not torch.allclose(scaler.per_element_scaling[1], torch.ones(3))
