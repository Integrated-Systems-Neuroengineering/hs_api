"""Software-only tests for nir_general_importer's tau -> Lambda conversion."""
import re
import warnings

import nir
import numpy as np
import pytest

from nir_general_importer import import_nir_graph

NOT_POWER = "not a power of 2"
OUT_OF_RANGE = "outside the range 1 to 2^63"


def lif_graph(taus):
    """Input -> LIF -> Output with one neuron per tau; the LIF node is 'lif'."""
    n = len(taus)
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "lif": nir.LIF(
                tau=np.array(taus, dtype=np.float32),
                r=np.ones(n, dtype=np.float32),
                v_leak=np.zeros(n, dtype=np.float32),
                v_threshold=np.ones(n, dtype=np.float32),
                v_reset=np.zeros(n, dtype=np.float32),
            ),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "lif"), ("lif", "output")],
    )


def imported_lambdas(graph):
    _, connections, _ = import_nir_graph(graph)
    return [neuron.get_Lambda() for _, neuron in connections.values()]


@pytest.mark.parametrize(
    "tau, problem, used_tau, Lambda",
    [
        (10.0, NOT_POWER, 8, 3),
        (15.0, NOT_POWER, 16, 4),
        (5.75, NOT_POWER, 4, 2),  # nearest by value; rounding log2(tau) would give 8
        (12.0, NOT_POWER, 8, 3),  # tie goes to the smaller Lambda
        (0.02, OUT_OF_RANGE, 1, 0),
        (2.0**70, OUT_OF_RANGE, 2**63, 63),
        (np.inf, OUT_OF_RANGE, 2**63, 63),
    ],
)
def test_approximated_tau_warns(tau, problem, used_tau, Lambda):
    message = (
        f"LIF node 'lif': tau={np.float32(tau)} is {problem}; "
        f"using tau={used_tau} (Lambda={Lambda}) instead."
    )
    with pytest.warns(UserWarning, match=re.escape(message)) as record:
        assert imported_lambdas(lif_graph([tau])) == [Lambda]
    assert len(record) == 1


def test_exact_powers_of_two_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lambdas = imported_lambdas(lif_graph([2.0**k for k in range(64)]))
    assert lambdas == list(range(64))


def test_warns_once_per_distinct_tau():
    with pytest.warns(UserWarning) as record:
        assert imported_lambdas(lif_graph([10.0, 8.0, 10.0, 15.0])) == [3, 3, 3, 4]
    assert len(record) == 2


def test_warning_survives_nir_file_round_trip(tmp_path):
    path = tmp_path / "graph.nir"
    nir.write(path, lif_graph([10.0]))
    with pytest.warns(UserWarning, match=r"tau=10\.0 is not a power of 2"):
        assert imported_lambdas(nir.read(path)) == [3]


@pytest.mark.parametrize("tau", [0.0, -4.0, np.nan])
def test_invalid_tau_raises(tau):
    with pytest.raises(ValueError, match="LIF node 'lif'.*must be positive"):
        import_nir_graph(lif_graph([tau]))
