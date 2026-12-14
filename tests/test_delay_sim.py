"""
simpleSim vs the F11/F12 hardware tests for the per-synapse delay (64-bit synapse delay field).

Rule (test_bio_features_hw._model): an input sent at step t through a synapse with delay d
arrives at step t + d.  There it takes the normal Phase 2 path (weight >= 0 -> I_ex,
weight < 0 -> I_in, or straight into V for a legacy neuron), so with exponential PSC it first
moves V at step t + d + 1.  Delay 0 must be identical to having no delay at all.

Run: cd tests && python -m pytest -q test_delay_sim.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # hw_ref_model.py lives here

from hw_ref_model import simulate
from hs_api.api import CRI_network
from hs_api._simple_sim import simple_sim
from hs_api.neuron_models import LIF_neuron

# expected traces of the hardware tests (test_bio_features_hw.py F11 / F12), from hw_ref_model
F11_TRACE = [0, 818, 1487, 2034, 2481, 2847, 3146, 3390, 3589, 3751, 3883, 3991]
F12_TRACE = [0, 0, 0, 818, 1487, 2034, 2481, 2847, 3146, 3390, 3589, 3751, 3883, 3991]
THETA = 1000012  # F12's threshold, never reached


def run_sim(steps, syn_delay=0, weight=1000, sched=(0,), theta=THETA, **neuron_kw):
    """One neuron, A0 -> N0, A0 firing at the steps in `sched`. Returns V after each step."""
    net = CRI_network(axons={"A0": [("N0", weight)]},
                      connections={"N0": ([], LIF_neuron(theta=theta, nu=-17, Lambda=63, **neuron_kw))},
                      outputs=["N0"], target="simpleSim", syn_delay=syn_delay)
    vs = []
    for t in range(steps):
        net.step(["A0"] if t in sched else [])
        vs.append(int(net.read_membrane(["N0"])[0]))
    return vs


def run_ref(steps, delay, weight=1000, sched=(0,), **p):
    inputs = {}
    for t in sched:
        inputs.setdefault(t + delay, []).append(weight)
    return simulate(steps, inputs, dict(threshold=THETA, **p))[0]


def test_F12_delay_2():
    """Fired at step 0, delay 2: arrives at step 2, enters I_ex, first moves V at step 3."""
    assert run_sim(14, syn_delay=2, decay_ex=3354) == F12_TRACE


def test_F11_delay_0():
    """Delay 0 must reproduce F11 (= F01) exactly."""
    assert run_sim(12, syn_delay=0, decay_ex=3354) == F11_TRACE


def test_delay_0_same_as_no_delay_argument():
    assert run_sim(12, syn_delay=0, decay_ex=3354) == run_sim(12, decay_ex=3354)


def test_F12_is_F11_shifted():
    assert run_sim(14, syn_delay=2, decay_ex=3354)[2:] == F11_TRACE


@pytest.mark.parametrize("delay", [1, 2, 5, 31, 32, 63])
def test_matches_reference_model(delay):
    """Delays across the 6-bit range, including 32 (delay[5] set, the fix-19 case) and 63."""
    steps = delay + 8
    assert run_sim(steps, syn_delay=delay, decay_ex=3354) == run_ref(steps, delay, delta_mode=0,
                                                                     decay_ex=3354)


def test_repeated_inputs_with_delay():
    """Inputs at several steps, each delayed independently; overlapping deliveries add up."""
    sched = (0, 1, 4, 5, 6)
    assert run_sim(16, syn_delay=3, sched=sched, weight=300, decay_ex=3354) == \
        run_ref(16, 3, weight=300, sched=sched, delta_mode=0, decay_ex=3354)


def test_inhibitory_weight_delayed_into_I_in():
    """A negative weight keeps its sign routing after the delay: it lands in I_in."""
    assert run_sim(10, syn_delay=2, weight=-600, decay_in=3354) == \
        run_ref(10, 2, weight=-600, delta_mode=0, decay_in=3354)


def test_legacy_neuron_delay():
    """Legacy (delta mode) neuron: the delayed weight goes straight into V at step t + d."""
    vs = run_sim(6, syn_delay=2, weight=1000)
    assert vs == run_ref(6, 2, delta_mode=1) == [0, 0, 1000, 1000, 1000, 1000]


def test_per_synapse_delay_override():
    """Two axons onto one neuron, A0 undelayed and A1 delayed 3 (simulator-level override)."""
    sim = simple_sim(axons={0: [(0, 1000)], 1: [(0, 500)]},
                     connections={0: ([], LIF_neuron(theta=THETA, nu=-17, Lambda=63, decay_ex=3354))},
                     outputs=[0], synapse_delays={("axon", 1, 0): 3})
    vs = []
    for t in range(10):
        sim.step_run([0, 1] if t == 0 else [])
        vs.append(int(sim.get_membranePotentials()[0]))
    ref = simulate(10, {0: [1000], 3: [500]}, dict(delta_mode=0, decay_ex=3354, threshold=THETA))[0]
    assert vs == ref


@pytest.mark.parametrize("bad", [-1, 64])
def test_delay_out_of_range(bad):
    with pytest.raises(ValueError):
        run_sim(1, syn_delay=bad, decay_ex=3354)
