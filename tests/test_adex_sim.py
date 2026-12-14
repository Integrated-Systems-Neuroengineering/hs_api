"""
simpleSim vs hw_ref_model.py for AdEx spike-frequency adaptation (F06).

hw_ref_model.py is written directly from internal_events_processor.v. The rules checked
(delta_mode=0, PSC neurons only):
  - w is unsigned 8-bit, starts at 0
  - every step, including refractory:  w' = ((w * decay_w) & 0xFFFF) >> 8
  - membrane update:  Vn = wrap32(V + drive_ex + drive_in - w')
  - on a spike:  w = (w' + delta_w) & 0xFF   (wraps past 255, does not saturate)
  - otherwise:   w = w'

Spike timing: simpleSim checks the threshold at the TOP of the next step, while the hardware
checks it within the step that crossed it. So when the neuron fires in step t:
  - the hardware reports V(t) after the reset (0, or Vn - theta with soft reset) and spike at t;
  - simpleSim reports Vn at step t and lists the spike in the output of step t + 1.
_sim_as_hardware() applies exactly that mapping, and asserts that simpleSim's V crossed the
threshold in every step where it then reports a spike. Every other value must be identical.

Run: cd tests && python -m pytest -q test_adex_sim.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # hw_ref_model.py lives here

from hw_ref_model import simulate
from hs_api.api import CRI_network
from hs_api.neuron_models import LIF_neuron

EVERY = lambda n: list(range(n))

# the F06 hardware test, same settings as test_bio_features_hw.py
F06 = dict(weight=300, theta=600, steps=30, decay_ex=2048, decay_w=128, delta_w=40)

CASES = {
    "F06_adex": F06,
    # adaptation off: must give exactly the plain exponential-PSC behaviour
    "F06_no_adaptation": dict(F06, delta_w=0),
    "F06_adex_params_zero": dict(F06, decay_w=0, delta_w=0),
    # slow decay: w builds up across spikes, inter-spike interval grows 3 -> 4 -> 5
    "strong_adaptation": dict(F06, steps=40, decay_w=240, delta_w=60),
    # decay_w = 0 zeroes w at the next step, so delta_w never reaches V (hardware behaviour)
    "decay_w_zero_has_no_effect": dict(F06, decay_w=0, delta_w=40),
    # w' + delta_w > 255 wraps: 199 + 200 = 399 -> 143
    "eight_bit_wrap": dict(F06, steps=40, decay_w=255, delta_w=200),
    # soft reset subtracts theta; adaptation continues across it
    "soft_reset_with_adaptation": dict(F06, steps=40, decay_w=240, delta_w=60, soft_reset=True),
}


def _neuron(c):
    return LIF_neuron(theta=c["theta"], nu=-17, Lambda=63, soft_reset_en=c.get("soft_reset", False),
                      decay_ex=c["decay_ex"], decay_w=c.get("decay_w", 0), delta_w=c.get("delta_w", 0))


def _sim_as_hardware(vs, fired, c):
    """Map simpleSim's per-step V and spikes onto the hardware's timing (see module docstring)."""
    hw_v, hw_spikes = [], []
    for t, v in enumerate(vs):
        spiked = fired[t + 1]
        assert spiked == (v > c["theta"]), "step %d: V=%d, spike reported next step=%s" % (t, v, spiked)
        if spiked:
            v = v - c["theta"] if c.get("soft_reset") else 0
        hw_v.append(v)
        hw_spikes.append(spiked)
    return hw_v, hw_spikes


def run_sim(c):
    """One neuron, axon A0 -> N0 firing every step. Returns (V, spikes) on the hardware's timing."""
    net = CRI_network(axons={"A0": [("N0", c["weight"])]}, connections={"N0": ([], _neuron(c))},
                      outputs=["N0"], target="simpleSim")
    vs, fired = [], [False]
    for t in range(c["steps"] + 1):  # one extra step to see a spike in the last step
        out = net.step(["A0"] if t < c["steps"] else [])
        fired.append("N0" in out)
        if t < c["steps"]:
            vs.append(int(net.read_membrane(["N0"])[0]))
    return _sim_as_hardware(vs, fired[1:], c)


def run_ref(c):
    p = dict(delta_mode=0, decay_ex=c["decay_ex"], decay_w=c.get("decay_w", 0),
             delta_w=c.get("delta_w", 0), threshold=c["theta"], soft_reset=c.get("soft_reset", False))
    return simulate(c["steps"], {t: [c["weight"]] for t in EVERY(c["steps"])}, p)


@pytest.mark.parametrize("name", list(CASES))
def test_matches_reference_model(name):
    c = CASES[name]
    sim_v, sim_s = run_sim(c)
    ref_v, ref_s = run_ref(c)
    assert sim_v == ref_v, "%s V\n  sim = %s\n  ref = %s" % (name, sim_v, ref_v)
    assert sim_s == ref_s, "%s spikes\n  sim = %s\n  ref = %s" % (
        name, [t for t, s in enumerate(sim_s) if s], [t for t, s in enumerate(ref_s) if s])


def test_F06_known_values():
    """Hand-checkable from the table in the F06 write-up: w = 40 after the spike at t=3,
    then w' = 20 at t=4 (V = 281 - 20), w' = 10 at t=5 (V = 261 + 290 - 10)."""
    v, s = run_sim(F06)
    assert v[:6] == [0, 150, 375, 0, 261, 541], v[:6]
    assert [t for t, x in enumerate(s) if x][:3] == [3, 6, 9]


def test_no_adaptation_unchanged():
    """delta_w = 0 must reproduce a neuron built without the AdEx arguments at all."""
    plain = dict(F06)
    plain.pop("decay_w"), plain.pop("delta_w")
    assert run_sim(dict(F06, delta_w=0)) == run_sim(plain)


def test_adaptation_slows_firing():
    """Strong adaptation must actually lower the spike count over 40 steps."""
    _, adapted = run_sim(CASES["strong_adaptation"])
    _, plain = run_sim(dict(CASES["strong_adaptation"], delta_w=0))
    assert sum(adapted) < sum(plain), (sum(adapted), sum(plain))


def test_per_neuron_independence():
    """Two neurons on one axon: only N0 adapts; N1 must match its own no-adaptation reference."""
    c0, c1 = CASES["strong_adaptation"], dict(CASES["strong_adaptation"], delta_w=0, decay_w=0)
    net = CRI_network(axons={"A0": [("N0", 300), ("N1", 300)]},
                      connections={"N0": ([], _neuron(c0)), "N1": ([], _neuron(c1))},
                      outputs=["N0", "N1"], target="simpleSim")
    vs = {"N0": [], "N1": []}
    fired = {"N0": [False], "N1": [False]}
    for t in range(c0["steps"] + 1):
        out = net.step(["A0"] if t < c0["steps"] else [])
        for n in vs:
            fired[n].append(n in out)
        if t < c0["steps"]:
            for n, v in zip(("N0", "N1"), net.read_membrane(["N0", "N1"])):
                vs[n].append(int(v))
    for n, c in (("N0", c0), ("N1", c1)):
        assert _sim_as_hardware(vs[n], fired[n][1:], c) == run_ref(c), n
