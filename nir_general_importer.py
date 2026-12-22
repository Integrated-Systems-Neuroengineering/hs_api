"""
General-purpose NIR -> HiAER-Spike importer.

Unlike the two earlier demos (which hand-coded a specific graph shape),
this walks an arbitrary NIR graph made of Input, Output, LIF, and Linear
nodes -- including recurrent connectivity (a LIF population connected back
to itself via a Linear node) -- and builds HiAER-Spike's axons/connections
format automatically.

Current limitations (first general version, to be extended):
- Only Input, Output, LIF, and Linear node types are supported. Other types
  (IF, CubaLIF, AdEx, Conv2d, etc.) raise NotImplementedError.
- Exactly one Input and one Output node are supported.
- A feedforward chain of LIF/Linear layers is supported, each LIF layer may
  additionally have its own recurrent Linear loop.
- All imported neurons use nu=-17 (no noise); NIR doesn't currently have a
  stochasticity field on LIF to translate from anyway.
- theta/Lambda are recovered via the tau/dt=2^Lambda mapping worked out
  earlier. A tau/dt that isn't 2^Lambda for an integer Lambda in 0-63 is
  replaced by the nearest one that is, with a warning.
- v_leak and v_reset are ignored; every neuron leaks and resets to 0.

Scaling: each weight is multiplied by its target neuron's input gain per step,
r*dt/tau in NIR's LIF equation. The weights into a LIF node and its thresholds
are then multiplied by one shared power of 2 so that they use the hardware's
integer range, which leaves the spikes unchanged but makes membrane potentials
read back from HiAER-Spike larger by that factor. A LIF node whose weights and
thresholds are already integers that fit is not scaled.
"""
import math
import warnings

import numpy as np
import nir
from hs_api.neuron_models import LIF_neuron

MAX_LAMBDA = 63
MAX_WEIGHT = 2 ** 15 - 1  # 16-bit signed synaptic weight
MAX_MEMBRANE = 2 ** 31 - 1  # 32-bit signed threshold and membrane potential
MIN_PRECISE_WEIGHT = 128  # below this, rounding costs more than about 0.4%


def tau_to_lambda(tau):
    """
    Return the Lambda in 0-63 whose 2^Lambda is nearest to tau.

    Nearest means the smallest |tau - 2^Lambda|, with ties going to the
    smaller Lambda. A tau outside [1, 2^63] is clamped to that range.
    """
    tau = float(tau)
    if not tau > 0:  # also catches NaN
        raise ValueError(f"tau must be positive, got tau={tau}")
    if tau >= 2.0 ** MAX_LAMBDA:
        return MAX_LAMBDA
    return min(range(MAX_LAMBDA + 1), key=lambda Lambda: abs(tau - 2.0 ** Lambda))


def _lambdas_for_lif(lif_name, taus, dt):
    """Lambda for each tau, warning once per distinct tau that is approximated."""
    lambdas = {}
    for tau in taus:
        if tau in lambdas:
            continue
        steps = float(tau) / dt
        try:
            Lambda = tau_to_lambda(steps)
        except ValueError:
            raise ValueError(
                f"LIF node '{lif_name}': tau must be positive, got tau={tau}"
            ) from None
        lambdas[tau] = Lambda
        # The tolerance absorbs float32 storage and division error, e.g.
        # 0.016 / 1e-3 is not exactly 16.
        if math.isclose(steps, 2.0 ** Lambda, rel_tol=1e-6):
            continue
        in_range = 1 <= steps <= 2.0 ** MAX_LAMBDA
        problem = "not a power of 2" if in_range else "outside the range 1 to 2^63"
        if dt == 1:
            message = f"tau={tau} is {problem}; using tau={2 ** Lambda} (Lambda={Lambda})"
        else:
            message = (
                f"tau={tau} is {steps:g} steps at dt={dt:g}, which is {problem}; "
                f"using {2 ** Lambda} steps, tau={2 ** Lambda * dt:g} (Lambda={Lambda})"
            )
        warnings.warn(
            f"LIF node '{lif_name}': {message} instead.",
            stacklevel=3,  # point at the caller of import_nir_graph
        )
    return [lambdas[tau] for tau in taus]


def _scale_to_hardware(lif_name, weights, thetas):
    """
    Scale a LIF node's weights and thresholds to integers by one shared factor.

    One factor for the whole node, rather than one per neuron, keeps neurons
    with equal thresholds equal: a core only holds 16 distinct neuron types.
    A power of 2 adds no rounding error of its own.

    Parameters
    ----------
    lif_name : str
    weights : np.ndarray
        All incoming weights, shape (neurons, sources), input gain applied.
    thetas : np.ndarray
        One threshold per neuron.

    Returns
    -------
    (weights, thetas) as int64 arrays
    """
    if not (np.isfinite(weights).all() and np.isfinite(thetas).all()):
        raise ValueError(
            f"LIF node '{lif_name}': weights, r and v_threshold must be finite"
        )

    # The membrane wraps on overflow, so leave room above the threshold for one
    # step of maximum input, plus rounding of each weight.
    peak_weight = np.abs(weights).max(initial=0)
    peak_membrane = (np.abs(thetas) + weights.clip(min=0).sum(axis=1)).max(initial=0)
    max_membrane = MAX_MEMBRANE - weights.shape[1]

    fits = peak_weight <= MAX_WEIGHT and peak_membrane <= max_membrane
    if fits and _near_integer(weights).all() and _near_integer(thetas).all():
        return np.rint(weights).astype(np.int64), np.rint(thetas).astype(np.int64)

    room = min(
        limit / peak
        for limit, peak in ((MAX_WEIGHT, peak_weight), (max_membrane, peak_membrane))
        if peak > 0
    )
    factor = 2.0 ** math.floor(math.log2(room))

    int_weights = np.rint(weights * factor).astype(np.int64)
    # Neurons fire strictly above theta and the membrane is an integer, so
    # rounding theta down keeps the comparison the same.
    thetas = thetas * factor
    int_thetas = np.where(_near_integer(thetas), np.rint(thetas), np.floor(thetas))

    has_input = (weights != 0).any(axis=1)
    imprecise = has_input & (np.abs(int_weights).max(axis=1, initial=0) < MIN_PRECISE_WEIGHT)
    if imprecise.any():
        warnings.warn(
            f"LIF node '{lif_name}': the weights into {imprecise.sum()} of "
            f"{len(thetas)} neurons are too small compared with the node's largest "
            f"weight or threshold to be represented accurately, and may become 0. "
            f"Check r, tau and dt: weights are multiplied by r*dt/tau.",
            stacklevel=3,  # point at the caller of import_nir_graph
        )
    return int_weights, int_thetas.astype(np.int64)


def _near_integer(values):
    """True where a value is an integer up to float32 storage error."""
    return np.isclose(values, np.rint(values), rtol=1e-6, atol=0)


def import_nir_graph(nir_graph, dt=1):
    """
    Convert a NIR graph into HiAER-Spike's (axons, connections, outputs) format.

    Parameters
    ----------
    nir_graph : nir.NIRGraph
    dt : float
        Length of one HiAER-Spike timestep, in the same units as the graph's
        tau: e.g. 1e-3 for 1 ms steps when tau is in seconds. The default of 1
        means tau is already in timesteps.

    Returns
    -------
    axons : dict
    connections : dict
    outputs : list
    """
    if not (dt > 0 and math.isfinite(dt)):
        raise ValueError(f"dt must be positive and finite, got dt={dt}")

    nodes = nir_graph.nodes
    edges = nir_graph.edges

    outgoing = {name: [] for name in nodes}
    incoming = {name: [] for name in nodes}
    for src, dst in edges:
        outgoing[src].append(dst)
        incoming[dst].append(src)

    # Locate Input/Output
    input_names = [n for n, obj in nodes.items() if isinstance(obj, nir.Input)]
    output_names = [n for n, obj in nodes.items() if isinstance(obj, nir.Output)]
    if len(input_names) != 1 or len(output_names) != 1:
        raise NotImplementedError(
            "Only graphs with exactly one Input and one Output node are currently supported"
        )
    input_name = input_names[0]
    output_name = output_names[0]

    # Check for unsupported node types
    supported_types = (nir.Input, nir.Output, nir.LIF, nir.Linear)
    for name, obj in nodes.items():
        if not isinstance(obj, supported_types):
            raise NotImplementedError(
                f"Node '{name}' has unsupported type {type(obj).__name__}; "
                f"only Input, Output, LIF, and Linear are currently supported"
            )

    # Classify Linear nodes as recurrent (loops back to a node that feeds it)
    # or feedforward (connects two different things)
    linear_names = [n for n, obj in nodes.items() if isinstance(obj, nir.Linear)]
    recurrent_linears = {}
    feedforward_linears = []
    for lin in linear_names:
        srcs = set(incoming[lin])
        dsts = set(outgoing[lin])
        loop_targets = srcs & dsts
        if loop_targets:
            recurrent_linears[lin] = list(loop_targets)[0]
        else:
            feedforward_linears.append(lin)

    # Expand each LIF node into individually named neurons
    lif_names = [n for n, obj in nodes.items() if isinstance(obj, nir.LIF)]
    neuron_names_by_lif = {}
    for lif_name in lif_names:
        lif_node = nodes[lif_name]
        n = len(lif_node.tau)
        names = [f"{lif_name}_{i}" for i in range(n)]
        neuron_names_by_lif[lif_name] = names

    # Collect what feeds each LIF node, as (source synapse lists, weight matrix)
    # pairs. The synapses are only added once all of a node's inputs are known,
    # because they share one scale factor.
    inputs_by_lif = {lif_name: [] for lif_name in lif_names}
    synapses = {name: [] for names in neuron_names_by_lif.values() for name in names}

    # Build axons from Input -> [Linear ->] LIF. Input may connect directly
    # to a LIF with no Linear in between (as in the single-neuron demo) --
    # treat that as an implicit identity connection (weight 1 per channel),
    # as long as the channel count matches the neuron count exactly.
    axons = {}
    num_input_channels = int(list(nodes[input_name].input_type.values())[0][0])
    input_axon_names = [f"axon_{i}" for i in range(num_input_channels)]
    for axon_name in input_axon_names:
        axons[axon_name] = []

    direct_lif_targets = [dst for dst in outgoing.get(input_name, []) if isinstance(nodes[dst], nir.LIF)]
    for target_lif in direct_lif_targets:
        target_neurons = neuron_names_by_lif[target_lif]
        if len(target_neurons) != num_input_channels:
            raise NotImplementedError(
                f"Input connects directly to LIF node '{target_lif}' with no Linear "
                f"node, but channel count ({num_input_channels}) doesn't match neuron "
                f"count ({len(target_neurons)}). An implicit identity connection only "
                f"makes sense when these match; a mismatched direct connection isn't "
                f"supported."
            )
        inputs_by_lif[target_lif].append(
            (list(axons.values()), np.eye(num_input_channels))
        )

    for lin in feedforward_linears:
        if input_name in incoming[lin]:
            target_lif = outgoing[lin][0]
            inputs_by_lif[target_lif].append(
                (list(axons.values()), nodes[lin].weight)
            )

    # Recurrent connections (within one LIF population)
    for lin, lif_name in recurrent_linears.items():
        sources = [synapses[name] for name in neuron_names_by_lif[lif_name]]
        inputs_by_lif[lif_name].append((sources, nodes[lin].weight))

    # Feedforward connections between different LIF populations
    for lin in feedforward_linears:
        if input_name in incoming[lin]:
            continue  # already handled as an axon above
        source_lif = incoming[lin][0]
        target_lif = outgoing[lin][0] if outgoing[lin] else None
        if source_lif not in neuron_names_by_lif or target_lif not in neuron_names_by_lif:
            continue  # connects to something other than a LIF (e.g. straight to Output)
        sources = [synapses[name] for name in neuron_names_by_lif[source_lif]]
        inputs_by_lif[target_lif].append((sources, nodes[lin].weight))

    # Scale each LIF node, then create its neurons and incoming synapses
    connections = {}
    for lif_name in lif_names:
        lif_node = nodes[lif_name]
        names = neuron_names_by_lif[lif_name]
        lambdas = _lambdas_for_lif(lif_name, lif_node.tau, dt)

        # Input gain per step from tau * dv/dt = (v_leak - v) + r * I
        tau = np.asarray(lif_node.tau, dtype=np.float64)
        gain = np.asarray(lif_node.r, dtype=np.float64) * dt / tau
        sources = [source for group, _ in inputs_by_lif[lif_name] for source in group]
        weights = np.hstack(
            [np.empty((len(names), 0))]
            + [np.asarray(w, dtype=np.float64) for _, w in inputs_by_lif[lif_name]]
        )
        int_weights, thetas = _scale_to_hardware(
            lif_name,
            weights * gain[:, np.newaxis],
            np.asarray(lif_node.v_threshold, dtype=np.float64),
        )

        for target_idx, source_idx in np.argwhere(int_weights):
            sources[source_idx].append(
                (names[target_idx], int(int_weights[target_idx, source_idx]))
            )
        for name, theta, Lambda in zip(names, thetas, lambdas):
            neuron = LIF_neuron(theta=int(theta), nu=-17, Lambda=Lambda)
            connections[name] = (synapses[name], neuron)

    # Outputs: whichever LIF population feeds directly into Output
        # Outputs: either a LIF population feeds directly into Output (whole
    # population is output), or a Linear node sits between them, selecting
    # a specific subset. HiAER-Spike can only report individual neurons'
    # spikes, not weighted combinations, so a selection Linear must have
    # exactly one nonzero (weight=1) entry per output row.
    outputs = []
    for lif_name in lif_names:
        if output_name in outgoing[lif_name]:
            outputs.extend(neuron_names_by_lif[lif_name])

    for lin in linear_names:
        if output_name in outgoing.get(lin, []):
            source_lif = incoming[lin][0]
            weight_matrix = nodes[lin].weight
            neuron_list = neuron_names_by_lif[source_lif]
            for row in weight_matrix:
                nonzero_indices = np.nonzero(row)[0]
                if len(nonzero_indices) != 1 or row[nonzero_indices[0]] != 1:
                    raise NotImplementedError(
                        "A Linear node selecting outputs must have exactly one "
                        "weight=1 entry per row (a direct neuron selection); "
                        "weighted combinations as outputs aren't representable "
                        "in HiAER-Spike, which can only report individual "
                        "neurons' spikes."
                    )
                outputs.append(neuron_list[nonzero_indices[0]])
    return axons, connections, outputs


if __name__ == "__main__":
    # ---- Self-test 1: reproduce the single-neuron demo ----
    print("=== Test 1: single neuron ===")
    theta, Lambda = 3, 6
    tau = 2.0 ** Lambda
    graph1 = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([1])}),
            "lif": nir.LIF(
                tau=np.array([tau], dtype=np.float32),
                r=np.array([tau], dtype=np.float32),  # input gain 1
                v_leak=np.array([0.0], dtype=np.float32),
                v_threshold=np.array([theta], dtype=np.float32),
                v_reset=np.array([0.0], dtype=np.float32),
            ),
            "output": nir.Output(output_type={"output": np.array([1])}),
        },
        edges=[("input", "lif"), ("lif", "output")],
    )
    axons1, connections1, outputs1 = import_nir_graph(graph1)
    print(f"Axons: {axons1}")
    print(f"Connections: { {k: v[0] for k, v in connections1.items()} }")
    print(f"Outputs: {outputs1}")
    assert axons1 == {'axon_0': [('lif_0', 1)]}, f"FAIL: expected identity weight=1, got {axons1}"
    assert connections1 == {'lif_0': ([], connections1['lif_0'][1])}, f"FAIL: unexpected connections, got {connections1}"
    assert outputs1 == ['lif_0'], f"FAIL: outputs incorrect, got {outputs1}"
    print("PASS: direct Input->LIF connection correctly imported as identity (weight=1)")

    # ---- Self-test 2: reproduce Gwen's 4-neuron network demo ----
    print("\n=== Test 2: Gwen's 4-neuron recurrent network ===")
    thetas = np.array([3, 3, 4, 5], dtype=np.float32)
    lambdas = np.array([63, 63, 2, 63], dtype=np.float32)
    taus = 2.0 ** lambdas
    axon_weights = np.array([[3, 0], [0, 3], [2, 0], [0, 0]], dtype=np.float32)
    recurrent_weights = np.array([
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
        [2, 0, 0, 0],
    ], dtype=np.float32)

    graph2 = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            "linear_in": nir.Linear(weight=axon_weights),
            "lif": nir.LIF(
                tau=taus,
                r=taus,  # input gain 1
                v_leak=np.zeros(4, dtype=np.float32),
                v_threshold=thetas,
                v_reset=np.zeros(4, dtype=np.float32),
            ),
            "linear_rec": nir.Linear(weight=recurrent_weights),
            "output": nir.Output(output_type={"output": np.array([4])}),
        },
        edges=[
            ("input", "linear_in"),
            ("linear_in", "lif"),
            ("lif", "linear_rec"),
            ("linear_rec", "lif"),
            ("lif", "output"),
        ],
    )

    axons2, connections2, outputs2 = import_nir_graph(graph2)
    print(f"Axons: {axons2}")
    print(f"Connections: { {k: v[0] for k, v in connections2.items()} }")
    print(f"Outputs: {outputs2}")

    assert axons2 == {'axon_0': [('lif_0', 3), ('lif_2', 2)], 'axon_1': [('lif_1', 3)]}, \
        f"FAIL: axons don't match expected topology, got {axons2}"
    expected_conn_topology = {'lif_0': [('lif_1', 1), ('lif_3', 2)], 'lif_1': [], 'lif_2': [], 'lif_3': [('lif_2', 1)]}
    actual_conn_topology = {k: v[0] for k, v in connections2.items()}
    assert actual_conn_topology == expected_conn_topology, \
        f"FAIL: connections don't match expected topology, got {actual_conn_topology}"
    assert set(outputs2) == {'lif_0', 'lif_1', 'lif_2', 'lif_3'}, f"FAIL: outputs incorrect, got {outputs2}"

    print("\nPASS: general importer produces exactly the expected topology on the recurrent network")

    # ---- Self-test 3: a genuine two-layer feedforward network ----
    # Input (2 channels) -> Linear -> LIF1 (2 neurons) -> Linear -> LIF2 (1 neuron) -> Output
    # This tests cross-population connectivity, distinct from Test 2's single
    # recurrent population -- closer to what a real multi-layer NIR-exported
    # model (e.g. from PyTorch) would actually look like.
    print("\n=== Test 3: two-layer feedforward network ===")
    layer1_thetas = np.array([2, 2], dtype=np.float32)
    layer1_lambdas = np.array([4, 4], dtype=np.float32)
    layer2_thetas = np.array([3], dtype=np.float32)
    layer2_lambdas = np.array([5], dtype=np.float32)

    w_in = np.array([[1, 0], [0, 1]], dtype=np.float32)  # 2 channels -> 2 neurons, identity
    w_out = np.array([[2, 3]], dtype=np.float32)  # 2 neurons -> 1 neuron

    graph3 = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            "linear1": nir.Linear(weight=w_in),
            "lif1": nir.LIF(
                tau=2.0 ** layer1_lambdas,
                r=2.0 ** layer1_lambdas,  # input gain 1
                v_leak=np.zeros(2, dtype=np.float32),
                v_threshold=layer1_thetas,
                v_reset=np.zeros(2, dtype=np.float32),
            ),
            "linear2": nir.Linear(weight=w_out),
            "lif2": nir.LIF(
                tau=2.0 ** layer2_lambdas,
                r=2.0 ** layer2_lambdas,  # input gain 1
                v_leak=np.zeros(1, dtype=np.float32),
                v_threshold=layer2_thetas,
                v_reset=np.zeros(1, dtype=np.float32),
            ),
            "output": nir.Output(output_type={"output": np.array([1])}),
        },
        edges=[
            ("input", "linear1"),
            ("linear1", "lif1"),
            ("lif1", "linear2"),
            ("linear2", "lif2"),
            ("lif2", "output"),
        ],
    )

    axons3, connections3, outputs3 = import_nir_graph(graph3)
    print(f"Axons: {axons3}")
    print(f"Connections: { {k: v[0] for k, v in connections3.items()} }")
    print(f"Outputs: {outputs3}")

    assert axons3 == {'axon_0': [('lif1_0', 1)], 'axon_1': [('lif1_1', 1)]}, \
        f"FAIL: axons don't match expected topology, got {axons3}"
    expected_conn3 = {'lif1_0': [('lif2_0', 2)], 'lif1_1': [('lif2_0', 3)], 'lif2_0': []}
    actual_conn3 = {k: v[0] for k, v in connections3.items()}
    assert actual_conn3 == expected_conn3, f"FAIL: connections don't match expected, got {actual_conn3}"
    assert outputs3 == ['lif2_0'], f"FAIL: outputs incorrect, got {outputs3}"

    print("\nPASS: general importer correctly handles cross-population feedforward connectivity")