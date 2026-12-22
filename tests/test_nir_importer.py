"""Software-only tests for nir_general_importer and nir_write."""
import re
import warnings

import nir
import numpy as np
import pytest

from hs_api.api import CRI_network
from hs_api.neuron_models import LIF_neuron
from nir_general_importer import import_nir_graph, tau_to_lambda
from nir_write import hiaer_spike_to_nir

NOT_POWER = "not a power of 2"
OUT_OF_RANGE = "outside the range 1 to 2^63"


def lif_graph(taus, dt=1):
    """Input -> LIF -> Output with one neuron per tau; the LIF node is 'lif'."""
    n = len(taus)
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "lif": nir.LIF(
                tau=np.array(taus, dtype=np.float32),
                r=np.array(taus, dtype=np.float32) / dt,  # input gain 1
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
        assert imported_lambdas(lif_graph([tau], dt), dt=dt) == [Lambda]
    assert len(record) == 1


@pytest.mark.parametrize("dt", [1e-4, 1e-3, 0.1, 0.5, 2])
def test_dt_exact_powers_of_two_do_not_warn(dt):
    """Float rounding in tau / dt must not trigger a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lambdas = imported_lambdas(
            lif_graph([2.0**k * dt for k in range(64)], dt), dt=dt
        )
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


def test_infinite_tau_is_lambda_63():
    assert tau_to_lambda(np.inf) == 63


# ---- Weight and threshold scaling ----


def dense_graph(weight, threshold, tau=16.0, r=16.0):
    """Input -> Linear -> LIF -> Output."""
    weight = np.array(weight, dtype=np.float32)
    n, channels = weight.shape
    full = lambda value: np.broadcast_to(np.float32(value), n).copy()
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([channels])}),
            "linear": nir.Linear(weight=weight),
            "lif": nir.LIF(
                tau=full(tau), r=full(r), v_leak=full(0), v_threshold=full(threshold)
            ),
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "linear"), ("linear", "lif"), ("lif", "output")],
    )


def imported_weights_and_thetas(graph, **kwargs):
    axons, connections, _ = import_nir_graph(graph, **kwargs)
    index = {name: i for i, name in enumerate(connections)}
    weights = np.zeros((len(connections), len(axons)), dtype=np.int64)
    for j, synapses in enumerate(axons.values()):
        for name, weight in synapses:
            assert type(weight) is int
            weights[index[name], j] = weight
    return weights.tolist(), [n.get_theta() for _, n in connections.values()]


@pytest.fixture
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def test_fractional_weights_and_threshold_share_a_factor(no_warnings):
    weights, thetas = imported_weights_and_thetas(
        dense_graph([[0.25, -0.5], [0.75, 0.0]], threshold=[1.0, 0.5])
    )
    # 0.75 * 2^15 is the largest that fits in 16 bits
    assert weights == [[2**13, -(2**14)], [3 * 2**13, 0]]
    assert thetas == [2**15, 2**14]


def test_integers_that_fit_are_not_scaled(no_warnings):
    graph = dense_graph([[3, -32767], [32767, 1]], threshold=100000)
    assert imported_weights_and_thetas(graph) == (
        [[3, -32767], [32767, 1]],
        [100000, 100000],
    )


def test_oversized_weights_are_scaled_down(no_warnings):
    graph = dense_graph([[40000, -80000]], threshold=1000)
    assert imported_weights_and_thetas(graph) == ([[10000, -20000]], [250])


def test_input_gain_is_applied_per_neuron(no_warnings):
    """Gain is r*dt/tau: here 4*0.5/16 = 1/8 and 32*0.5/16 = 1."""
    graph = dense_graph([[8.0], [8.0]], threshold=[2.0, 2.0], r=[4.0, 32.0])
    assert imported_weights_and_thetas(graph, dt=0.5) == ([[1], [8]], [2, 2])


def test_scaling_leaves_room_for_one_step_of_input(no_warnings):
    """The 32-bit membrane wraps, so theta alone fitting is not enough."""
    theta = 2**31 - 2**17
    graph = dense_graph(np.full((1, 1000), 300), threshold=theta)
    assert theta + 1000 * 300 > 2**31 - 1
    assert imported_weights_and_thetas(graph) == ([[150] * 1000], [theta // 2])


def test_warns_when_weights_are_too_small_for_threshold():
    graph = dense_graph([[0.5]], threshold=2.0**30)
    with pytest.warns(UserWarning, match="LIF node 'lif'.*1 of 1 neurons.*too small"):
        imported_weights_and_thetas(graph)


def test_non_finite_values_raise():
    with pytest.raises(ValueError, match="LIF node 'lif'.*must be finite"):
        import_nir_graph(dense_graph([[np.nan]], threshold=1.0))


# ---- A network like a trained one: fractional weights, threshold 1 ----

DT = 1e-4  # snnTorch's NIR export uses this dt and r = tau/dt
SIZES = (12, 16, 6)


def trained_like_weights():
    """Random weights with the size and spread typical of a trained network."""
    rng = np.random.default_rng(0)
    n_in, n_hidden, n_out = SIZES
    return {
        "w_in": rng.normal(0.05, 0.25, (n_hidden, n_in)).astype(np.float32),
        "w_rec": rng.normal(0.0, 0.1, (n_hidden, n_hidden)).astype(np.float32),
        "w_out": rng.normal(0.05, 0.3, (n_out, n_hidden)).astype(np.float32),
    }


def trained_like_graph(w):
    def lif(n):
        return nir.LIF(
            tau=np.full(n, 16 * DT, dtype=np.float32),
            r=np.full(n, 16, dtype=np.float32),
            v_leak=np.zeros(n, dtype=np.float32),
            v_threshold=np.ones(n, dtype=np.float32),
        )

    n_in, n_hidden, n_out = SIZES
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n_in])}),
            "w_in": nir.Linear(weight=w["w_in"]),
            "hidden": lif(n_hidden),
            "w_rec": nir.Linear(weight=w["w_rec"]),
            "w_out": nir.Linear(weight=w["w_out"]),
            "out": lif(n_out),
            "output": nir.Output(output_type={"output": np.array([n_out])}),
        },
        edges=[
            ("input", "w_in"),
            ("w_in", "hidden"),
            ("hidden", "w_rec"),
            ("w_rec", "hidden"),
            ("hidden", "w_out"),
            ("w_out", "out"),
            ("out", "output"),
        ],
    )


def input_spikes(steps=100):
    return np.random.default_rng(1).random((steps, SIZES[0])) < 0.3


def float_reference(w, inputs):
    """The original network in floating point, in HiAER-Spike's update order."""
    hidden, out, spikes = np.zeros(SIZES[1]), np.zeros(SIZES[2]), []
    for x in inputs:
        hidden_fired, out_fired = hidden > 1, out > 1
        spikes.append(out_fired)
        hidden = np.where(hidden_fired, 0, hidden) * (1 - 1 / 16)
        hidden = hidden + w["w_in"] @ x + w["w_rec"] @ hidden_fired
        out = np.where(out_fired, 0, out) * (1 - 1 / 16) + w["w_out"] @ hidden_fired
    return np.array(spikes)


def simulate(axons, connections, outputs, inputs):
    network = CRI_network(
        axons=axons, connections=connections, outputs=outputs, target="simpleSim"
    )
    names = list(axons)
    fired = [set(network.step([names[i] for i in np.nonzero(x)[0]])) for x in inputs]
    return np.array([[name in f for name in outputs] for f in fired])


def test_trained_like_network_spikes_match_float_reference(tmp_path, no_warnings):
    w = trained_like_weights()
    nir.write(tmp_path / "trained.nir", trained_like_graph(w))
    network = import_nir_graph(nir.read(tmp_path / "trained.nir"), dt=DT)

    inputs = input_spikes()
    expected = float_reference(w, inputs)
    assert 0.05 < expected.mean() < 0.95  # the comparison means something
    np.testing.assert_array_equal(simulate(*network, inputs), expected)


def test_trained_like_network_round_trips_exactly(tmp_path, no_warnings):
    """Import, write with nir_write and import again: nothing may change."""
    first = import_nir_graph(trained_like_graph(trained_like_weights()), dt=DT)
    nir.write(tmp_path / "round_trip.nir", hiaer_spike_to_nir(*first))
    second = import_nir_graph(nir.read(tmp_path / "round_trip.nir"))

    # NIR stores no neuron names, so match them up by position
    def by_position(axons, connections, outputs):
        index = {name: i for i, name in enumerate(connections)}
        rows = lambda synapses: sorted((index[name], w) for name, w in synapses)
        return (
            [rows(synapses) for synapses in axons.values()],
            [
                (rows(synapses), neuron.get_theta(), neuron.get_Lambda())
                for synapses, neuron in connections.values()
            ],
            [index[name] for name in outputs],
        )

    assert by_position(*first) == by_position(*second)


def test_written_graph_has_unit_input_gain_and_exact_thetas():
    theta = 2**30 + 1  # not representable in float32
    neuron = LIF_neuron(theta=theta, nu=-17, Lambda=6)
    graph = hiaer_spike_to_nir({"x": [("a", 7)]}, {"a": ([], neuron)}, ["a"])
    lif = graph.nodes["lif"]
    assert lif.tau.tolist() == lif.r.tolist() == [64]
    assert lif.v_threshold.tolist() == [theta]
