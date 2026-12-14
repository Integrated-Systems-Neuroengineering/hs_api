"""
simpleSim vs hw_ref_model.py for COBA (conductance-based) synapses, coba_mode=1.

hw_ref_model.py:61-66 (from internal_events_processor.v):
  v12 = wrap12(V)
  dex = wrap24(I_ex' * (E_ex - v12)) >>> 12
  din = wrap24(I_in' * (E_in - v12)) >>> 12
  V  += dex + din                       (CUBA instead adds I_ex' + I_in')

Every case must match the reference at every step.

Run: cd tests && python -m pytest -q test_coba_sim.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # hw_ref_model.py lives here

from hw_ref_model import simulate
from hs_api.api import CRI_network
from hs_api.neuron_models import LIF_neuron

BIG = 1000000  # threshold the neuron never reaches


def run_sim(syn, sched, steps, **kw):
    """syn: axon -> weight onto N0; sched: axon -> steps it fires. Returns V after each step."""
    neuron = LIF_neuron(theta=BIG, nu=-17, Lambda=63, **kw)
    axons = {ax: [("N0", w)] for ax, w in syn.items()}
    net = CRI_network(axons=axons, connections={"N0": ([], neuron)}, outputs=["N0"],
                      target="simpleSim")
    vs = []
    for t in range(steps):
        net.step([ax for ax, ts in sched.items() if t in ts])
        vs.append(int(net.read_membrane(["N0"])[0]))
    return vs


def run_ref(syn, sched, steps, **kw):
    inputs = {}
    for ax, ts in sched.items():
        for t in ts:
            inputs.setdefault(t, []).append(syn[ax])
    vs, _ = simulate(steps, inputs, dict(delta_mode=0, threshold=BIG, **kw))
    return vs


CASES = {
    # excitatory COBA: drive shrinks as V approaches E_ex
    "coba_excitatory": dict(syn={"A0": 1000}, sched={"A0": [0, 3, 6]}, steps=14,
                            decay_ex=3354, coba_mode=1, E_ex=1500),
    # inhibitory COBA: negative weight goes to I_in, scaled by (E_in - V)
    "coba_inhibitory": dict(syn={"A0": -600}, sched={"A0": [0, 2, 4]}, steps=12,
                            decay_in=3354, coba_mode=1, E_in=-1000),
    # both paths in the same step, different time constants and reversal potentials
    "coba_mixed": dict(syn={"A0": 900, "A1": -500}, sched={"A0": [0, 4], "A1": [0, 2, 6]},
                       steps=14, decay_ex=3800, decay_in=1500, coba_mode=1,
                       E_ex=1800, E_in=-1200),
    # E_ex = 0 with V starting at 0: no driving force, V must stay 0
    "coba_zero_driving_force": dict(syn={"A0": 1000}, sched={"A0": [0]}, steps=6,
                                    decay_ex=3354, coba_mode=1, E_ex=0),
    # CUBA (coba_mode=0) must be unchanged, even with E_ex/E_in set
    "cuba_unchanged": dict(syn={"A0": 800, "A1": -400}, sched={"A0": [0], "A1": [0]},
                           steps=14, decay_ex=3800, decay_in=1500, coba_mode=0,
                           E_ex=1500, E_in=-1000),
}


@pytest.mark.parametrize("name", list(CASES))
def test_matches_reference_model(name):
    c = dict(CASES[name])
    syn, sched, steps = c.pop("syn"), c.pop("sched"), c.pop("steps")
    sim = run_sim(syn, sched, steps, **c)
    ref = run_ref(syn, sched, steps, **c)
    assert sim == ref, f"{name}\n sim={sim}\n ref={ref}"


def test_coba_differs_from_cuba():
    """Guard against COBA being silently ignored (e.g. coba_mode not stored on the model)."""
    kw = dict(decay_ex=3354, E_ex=1500)
    coba = run_sim({"A0": 1000}, {"A0": [0]}, 6, coba_mode=1, **kw)
    cuba = run_sim({"A0": 1000}, {"A0": [0]}, 6, coba_mode=0, **kw)
    assert coba != cuba, (coba, cuba)
