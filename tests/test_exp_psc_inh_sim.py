"""
simpleSim vs hw_ref_model.py for the exponential PSC, inhibitory path (F03) and its
interaction with the excitatory path (F04).

hw_ref_model.py is written directly from internal_events_processor.v, so every case below
must match it exactly at every step. Inhibitory rules being checked:
  - a synapse with a negative weight adds to I_in (not to V, and not to I_ex)
  - I_in' = wrap12((I_in * decay_in) >>> 12): arithmetic shift, so it rounds toward -inf
  - I_in is a 12-bit signed register (-2048..2047) and wraps on overflow
  - synapses are routed one by one by their own sign, so +800 and -400 arriving in the
    same step land in I_ex and I_in separately (not as a net +400)

Run: cd tests && python -m pytest -q test_exp_psc_inh_sim.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # hw_ref_model.py lives here

from hw_ref_model import simulate
from hs_api.api import CRI_network
from hs_api.neuron_models import LIF_neuron

BIG = 1000000  # threshold the neuron never reaches, as in test_bio_features_hw.py


def run_sim(syn, sched, steps, decay_ex=0, decay_in=0):
    """syn: axon -> weight onto N0; sched: axon -> steps it fires. Returns V after each step."""
    neuron = LIF_neuron(threshold=BIG, shift=-17, leak=63, decay_ex=decay_ex, decay_in=decay_in)
    axons = {ax: [("N0", w)] for ax, w in syn.items()}
    net = CRI_network(axons=axons, connections={"N0": ([], neuron)}, outputs=["N0"],
                      target="simpleSim")
    vs = []
    for t in range(steps):
        net.step([ax for ax, ts in sched.items() if t in ts])
        vs.append(int(net.read_membrane(["N0"])[0]))
    return vs


def run_ref(syn, sched, steps, decay_ex=0, decay_in=0):
    inputs = {}
    for ax, ts in sched.items():
        for t in ts:
            inputs.setdefault(t, []).append(syn[ax])
    vs, _ = simulate(steps, inputs, dict(delta_mode=0, decay_ex=decay_ex, decay_in=decay_in,
                                         threshold=BIG))
    return vs


CASES = {
    # the F03 hardware test, same settings as test_bio_features_hw.py
    "F03_inhibitory": dict(syn={"A0": -600}, sched={"A0": [0]}, steps=12, decay_in=3354),
    # the F04 hardware test: +800 and -400 in the SAME step, different time constants
    "F04_dual_tau": dict(syn={"A0": 800, "A1": -400}, sched={"A0": [0], "A1": [0]},
                         steps=14, decay_ex=3800, decay_in=1500),
    # floor rounding: -5 decays -3, -2, -1, then stays -1 forever (never reaches 0)
    "small_negative_never_reaches_zero": dict(syn={"A0": -5}, sched={"A0": [0]}, steps=10,
                                              decay_in=2048),
    # inhibitory input every step accumulates and decays
    "repeated_inhibition": dict(syn={"A0": -300}, sched={"A0": list(range(0, 12, 2))},
                                steps=14, decay_in=3354),
    # -2100 does not fit in 12 bits: wraps to +1996 (hardware behaviour, documented not fixed)
    "twelve_bit_wrap": dict(syn={"A0": -2100}, sched={"A0": [0]}, steps=5, decay_in=4095),
    # decay_in = 0 with PSC on: the hardware zeroes I_in at the next step, inhibition is lost
    "decay_in_zero_drops_inhibition": dict(syn={"A0": -600}, sched={"A0": [0]}, steps=5,
                                           decay_ex=3354),
    # excitatory only (F01) must be unchanged
    "F01_excitatory_unchanged": dict(syn={"A0": 1000}, sched={"A0": [0]}, steps=12,
                                     decay_ex=3354),
}


@pytest.mark.parametrize("name", list(CASES))
def test_matches_reference_model(name):
    c = CASES[name]
    kw = dict(decay_ex=c.get("decay_ex", 0), decay_in=c.get("decay_in", 0))
    sim = run_sim(c["syn"], c["sched"], c["steps"], **kw)
    ref = run_ref(c["syn"], c["sched"], c["steps"], **kw)
    assert sim == ref, "%s\n  sim = %s\n  ref = %s" % (name, sim, ref)


def test_F03_known_values():
    """Hand-checkable: -600 * 3354 / 4096 = -491.3 -> floor -492; -492 * 3354 / 4096 = -402.9 -> -403."""
    sim = run_sim({"A0": -600}, {"A0": [0]}, 3, decay_in=3354)
    assert sim == [0, -492, -492 - 403], sim
