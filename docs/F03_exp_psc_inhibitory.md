# F03: Exponential PSC, inhibitory (I_in), in simpleSim

Branch `bio-features-v14-psc-inh`, based on `bio-features-v14` (Priya's F01 excitatory PSC, `b35b851`).

## 1. What the feature is

In legacy mode (`delta_mode=1`, L6m) a spike adds its weight straight to the membrane
potential V, once. With the exponential post-synaptic current (PSC, `delta_mode=0`) the weight
goes into a synaptic current instead. The current decays by a fixed fraction every step and
feeds V every step, so one input spike changes V over many steps.

Each neuron has two such currents:

| Current | Gets | Decay factor |
|---|---|---|
| `I_ex` (F01) | synapses with weight >= 0 | `decay_ex` |
| `I_in` (F03, this change) | synapses with weight < 0 | `decay_in` |

The decay factor is a 12-bit fraction: `decay = round(exp(-dt/tau) * 4096)`. For example
3354 = 0.819, so the current keeps about 82% of itself each step.

## 2. Exact rules (bit-exact with the hardware)

Source: `tests/hw_ref_model.py`, Omowuyi's bit-exact model written from
`internal_events_processor.v` (it cites IEP lines 509-526, 1748-1860, 1950-1985).

Every step, in this order:

1. **Phase 0, decay and update V** (uses the currents left by the previous step):
   ```
   I_ex' = wrap12((I_ex * decay_ex) >>> 12)
   I_in' = wrap12((I_in * decay_in) >>> 12)
   V     = V + I_ex' + I_in'          (leak term is 0 for leak >= 32)
   ```
2. **Phase 2, new inputs**: for every synapse that delivers this step,
   `weight >= 0 -> I_ex = wrap12(I_ex + weight)`, `weight < 0 -> I_in = wrap12(I_in + weight)`.

So an input at step t first shows up in V at step t+1, already decayed once.

### The three details that make the inhibitory path different

1. **Rounding goes toward minus infinity.** `>>>` is an arithmetic shift, which floors. For a
   positive current that is the same as truncating, but for a negative one it is not:
   `-600 * 3354 / 4096 = -491.3` becomes **-492**, not -491. A small negative current therefore
   never decays to 0. It gets stuck at -1 (`-1 * 3354 >> 12 = -1`), so an inhibited neuron keeps
   losing 1 per step. Python's `>>` on integers is also an arithmetic shift, so the code uses
   `>>`. Using `/` with `int()` or `np.trunc` would be wrong (tested, see section 4).
2. **The currents are 12-bit signed registers** (-2048..2047) and wrap on overflow:
   `wrap12(-2100) = +1996`. That is what the hardware does, so the simulator copies it. In practice,
   keep `|weight|` and the summed current under 2048 on PSC neurons.
3. **Routing is per synapse, by the sign of its own weight.** If +800 and -400 arrive in the
   same step, the hardware puts +800 into I_ex and -400 into I_in. Because I_ex and I_in decay
   at different rates (F04), this is not the same as adding the net +400 to I_ex.

### Worked example (the F03 hardware test: one -600 input at step 0, decay_in = 3354)

| Step | I_in after Phase 0 | V | I_in after Phase 2 |
|---|---|---|---|
| 0 | 0 | 0 | -600 |
| 1 | floor(-600 * 3354 / 4096) = -492 | -492 | -492 |
| 2 | floor(-492 * 3354 / 4096) = -403 | -895 | -403 |
| 3 | -330 | -1225 | -330 |

## 3. How it is implemented (`hs_api/_simple_sim.py`, `hs_api/neuron_models.py`)

- `LIF_neuron(..., decay_in=0)` and `get_decay_in()`, next to F01's `decay_ex`.
- `simple_sim.I_in`: one int32 per neuron, next to `I_ex`.
- A neuron is a PSC neuron if `decay_ex > 0` or `decay_in > 0`. For PSC neurons, both
  currents follow the rules above. (On the hardware `delta_mode` is set per core with CMD 13;
  the simulator uses the per-neuron decay values to choose, as F01 does.)
- Decay: `_wrap12((I * decay) >> 12)` on int64 copies, so `I * decay` cannot overflow.
- Routing: the weight matrices are split into their negative part (`_negative_part`), and
  `inh = W_neg @ inputs`, `exc = total - inh`. That keeps each synapse's sign. The old code
  looped over neurons and routed the *net* sum, which was wrong whenever signs mixed.

Consequences to know:
- A PSC neuron with `decay_in = 0` loses all inhibitory input: I_in is zeroed at the next
  Phase 0. This matches the hardware (`decay_in` resets to 0). Before this change, the simulator
  added negative weights straight to V for such neurons, which the hardware does not do.
- `I_ex` is now also wrapped to 12 bits, as in the hardware. F01's test (weight 1000) is unchanged.

## 4. Tests

`tests/test_exp_psc_inh_sim.py` runs the simulator and `hw_ref_model.simulate` side by side
and requires identical V at every step:

| Case | Checks |
|---|---|
| F03_inhibitory | the F03 hardware test settings (-600, decay_in 3354) |
| F04_dual_tau | +800 and -400 in the same step, decay_ex 3800, decay_in 1500 |
| small_negative_never_reaches_zero | floor rounding: -5 -> -3 -> -2 -> -1 -> -1 ... |
| repeated_inhibition | accumulation of repeated inputs |
| twelve_bit_wrap | -2100 wraps to +1996 |
| decay_in_zero_drops_inhibition | negative input with decay_in = 0 is lost |
| F01_excitatory_unchanged | F01 still matches |
| test_F03_known_values | hand-computed -492, -895 |

Each rule was checked to be caught by a test: putting back net-sum routing fails F04,
truncating instead of flooring fails 4 cases, removing the 12-bit wrap fails twelve_bit_wrap,
and the old Lambda >= 32 leak fails 3 cases.

Simulator regression (`tests/test_bitstream_software.py`, 11 tests):

| Code | Result |
|---|---|
| before F01 (`7c70e97`) | 7 passed, 4 failed |
| `bio-features-v14` tip (F01) | 2 passed, 9 failed |
| this change | **8 passed, 3 failed** |

The 3 remaining failures are the `test_LIF_neuron_with_noise` cases, which also fail before
F01. `test_LIF_neuron_negative_input` now passes because of fix 2 below.

## 5. Problems found in existing code (fixed here, please review)

1. **F01 crashed any network with an `ANN_neuron`** (`'ANN_neuron' object has no attribute
   'get_decay_ex'`). This caused 5 of the 9 failures above. The hardware 42-test suite does not
   run simpleSim, so it could not catch this. Fix: read `decay_ex`/`decay_in` with
   `getattr(model, ..., 0)`, which also works for models pickled before these fields existed.
2. **The Lambda >= 32 leak (`7c70e97`) was wrong for negative V.** It clamped the leak to 32 and
   floor-divided, and `-492 // 2**32 = -1`, so every negative V rose by 1 per step. The
   reference model says the leak term is 0 for Lambda >= 32. Positive V never showed it
   (`492 // 2**32 = 0`); inhibition is the first feature that makes V negative. Fix: leak term = 0.
3. **Net-sum routing** (see section 3).

## 6. Known difference not fixed here (affects F06-F10)

In PSC mode the simulator fires one step late. It checks the threshold before adding the decayed
current, while the hardware computes `Vn = V + I_ex' + I_in'` and then checks `Vn`. With +300
every step, decay_ex 2048, threshold 603: the hardware spikes at steps 3, 6, 9 (V reads 0 at
the spike step), and the simulator at 4 and 7 (V reads 637 at step 3). Subthreshold values match.
This changes the order of the whole update, so it is left for a separate change.

## 7. Verified against the RTL

Checked in `internal_events_processor.v` from Omowuyi's exp_psc sources dated Nov 3
(crisdsc2:`/data/multicore_noc_exp_psc_from_crisdsc3_2026-11-10/round34c_out/src19/`), then
diffed against the v14 file (crisdsc3:`/data/omowuyi/hiaer-spike-hardware/multi-core/v14/rtl/`).
The only v14 change touching these paths is "fix 33" in the legacy (`delta_mode=1`) accumulation,
which now keeps bit 35 of the row instead of writing 0; none of the PSC lines below changed.
Line numbers are from the Nov 3 file.

| Rule | RTL lines | What the code does |
|---|---|---|
| Decay rounds toward -inf | 520-527 | `i_in_prod = rowb_i_in * $signed({1'b0, decay_in})` (25-bit signed), then `i_in_prod >>> 12` |
| 12-bit signed, wraps, no saturation | 514-515, 1986-1995 | `I_in` is `signed [11:0]`; Phase 2 adds `I[11:0] + weight[11:0]` inside a concatenation, so the carry is dropped |
| Routed by the sign of each weight | 490, 1984, 2000 | `reg_signext = weight[15] ? {19'h7FFFF, weight} : {19'h0, weight}`; bit 34 (= `weight[15]`) picks I_ex or I_in |
| Leak term 0 for Lambda >= 32 | 855-873 | `psc_leak_term = (leak_param >= 32) ? 0 : V >>> leak_param`; the comment at 855-857 describes the same -1 problem fixed in section 5 |

The same file also confirms section 6: the threshold is compared against
`V - leak + drive_ex + drive_in - w + noise` (lines 1796-1801), i.e. after adding the decayed currents.

Not covered by the tests: currents keep accumulating while a neuron is refractory (line 1977),
and the AdEx `w` term and COBA mode in the same update are separate features.

The F03 and F04 hardware tests (`tests/test_bio_features_hw.py`) compare the v14 board with the
same reference model, so a PASS there plus these tests ties the simulator to the hardware.
