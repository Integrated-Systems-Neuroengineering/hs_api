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


def imported_lambdas(graph, **kwargs):
    _, connections, _ = import_nir_graph(graph, **kwargs)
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


@pytest.mark.parametrize(
    "tau, dt, steps, problem, used_steps, used_tau, Lambda",
    [
        (0.02, 1e-3, "20", NOT_POWER, 16, "0.016", 4),
        (0.02, 1e-4, "200", NOT_POWER, 256, "0.0256", 8),
        (20.0, 0.5, "40", NOT_POWER, 32, "16", 5),  # ms
        (5e-4, 1e-3, "0.5", OUT_OF_RANGE, 1, "0.001", 0),
    ],
)
def test_dt_approximated_tau_warns(
    tau, dt, steps, problem, used_steps, used_tau, Lambda
):
    message = (
        f"LIF node 'lif': tau={np.float32(tau)} is {steps} steps at dt={dt:g}, "
        f"which is {problem}; using {used_steps} steps, tau={used_tau} "
        f"(Lambda={Lambda}) instead."
    )
    with pytest.warns(UserWarning, match=re.escape(message)) as record:
        assert imported_lambdas(lif_graph([tau]), dt=dt) == [Lambda]
    assert len(record) == 1


@pytest.mark.parametrize("dt", [1e-4, 1e-3, 0.1, 0.5, 2])
def test_dt_exact_powers_of_two_do_not_warn(dt):
    """Float rounding in tau / dt must not trigger a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lambdas = imported_lambdas(lif_graph([2.0**k * dt for k in range(64)]), dt=dt)
    assert lambdas == list(range(64))


def test_dt_does_not_change_weights():
    """With r = tau/dt, NIR's per-step input gain r*dt/tau is 1."""
    dt, tau = 1e-3, 0.016

    def lif():
        return nir.LIF(
            tau=np.full(2, tau),
            r=np.full(2, tau / dt),
            v_leak=np.zeros(2),
            v_threshold=np.full(2, 5.0),
        )

    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            "lin1": nir.Linear(weight=np.array([[3.0, 0.0], [0.0, 4.0]])),
            "lif1": lif(),
            "rec": nir.Linear(weight=np.array([[0.0, 2.0], [0.0, 0.0]])),
            "lin2": nir.Linear(weight=np.array([[5.0, 0.0], [6.0, 7.0]])),
            "lif2": lif(),
            "output": nir.Output(output_type={"output": np.array([2])}),
        },
        edges=[
            ("input", "lin1"),
            ("lin1", "lif1"),
            ("lif1", "rec"),
            ("rec", "lif1"),
            ("lif1", "lin2"),
            ("lin2", "lif2"),
            ("lif2", "output"),
        ],
    )
    axons, connections, _ = import_nir_graph(graph, dt=dt)
    assert axons == {"axon_0": [("lif1_0", 3)], "axon_1": [("lif1_1", 4)]}
    assert {name: synapses for name, (synapses, _) in connections.items()} == {
        "lif1_0": [("lif2_0", 5), ("lif2_1", 6)],
        "lif1_1": [("lif1_0", 2), ("lif2_1", 7)],
        "lif2_0": [],
        "lif2_1": [],
    }
    assert all(neuron.get_Lambda() == 4 for _, neuron in connections.values())


@pytest.mark.parametrize("dt", [0, -1e-3, np.nan, np.inf])
def test_invalid_dt_raises(dt):
    with pytest.raises(ValueError, match="dt must be positive and finite"):
        import_nir_graph(lif_graph([8.0]), dt=dt)
