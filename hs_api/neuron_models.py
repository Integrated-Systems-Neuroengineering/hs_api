#!/usr/bin/env python3

from abc import ABC, abstractmethod


# Old attribute names (pre-L6m rename) -> current names. Used to load pickles
# written before the rename and to keep `obj.shift = ...` style patching working.
_LEGACY_ATTRS = {
    "threshold": "theta",
    "shift": "nu",
    "leak": "Lambda",
    "soft_reset": "soft_reset_en",
}


class neuron_model(ABC):
    @abstractmethod
    def get_theta(self):
        pass

    @abstractmethod
    def get_neuronModel(self):
        pass

    @abstractmethod
    def get_nu(self):
        pass

    @abstractmethod
    def get_Lambda(self):
        pass

    def __hash__(self):
        return hash(
            (
                self.get_theta(),
                self.get_neuronModel(),   # v13 S6: the value, not the bound method
                self.get_nu(),
                self.get_Lambda(),
            )
        )

    def __lt__(self, other):
        return hash(self) < hash(other)

    def __le__(self, other):
        return hash(self) <= hash(other)

    # Shared optional parameters. getattr defaults keep objects unpickled from
    # older versions (which lack these attributes) working.
    def get_refractory_max(self):
        return getattr(self, 'refractory_max', 0)

    def get_dual_synapse_en(self):
        return getattr(self, 'dual_synapse_en', 0)

    def get_delay_value(self):
        return getattr(self, 'delay_value', 0)

    def get_shadow_uram_offset(self):
        return getattr(self, 'shadow_uram_offset', 0)

    def get_legacy_noise_en(self):
        return getattr(self, 'legacy_noise_en', 0)

    # Bio feature parameters
    def get_soft_reset_en(self):
        return getattr(self, 'soft_reset_en', False)

    def get_decay_ex(self):
        return getattr(self, 'decay_ex', 0)

    def get_coba_mode(self):
        return getattr(self, 'coba_mode', 0)

    def get_E_ex(self):
        return getattr(self, 'E_ex', 0)

    def get_E_in(self):
        return getattr(self, 'E_in', 0)

    # --- Backward compatibility with the threshold/shift/leak names ---
    def __setstate__(self, state):
        for old, new in _LEGACY_ATTRS.items():
            if old in state:
                state.setdefault(new, state.pop(old))
        self.__dict__.update(state)

    def get_threshold(self):
        return self.get_theta()

    def get_shift(self):
        return self.get_nu()

    def get_leak(self):
        return self.get_Lambda()

    threshold = property(lambda self: self.theta,
                         lambda self, v: setattr(self, 'theta', v))
    shift = property(lambda self: self.nu,
                     lambda self, v: setattr(self, 'nu', v))
    leak = property(lambda self: self.Lambda,
                    lambda self, v: setattr(self, 'Lambda', v))


class LIF_neuron(neuron_model):
    """
    LIF neuron model.

    nu: int
        noise perturbation magnitude

    """

    def __init__(self, theta, nu=-17, Lambda=63, refractory_max=0, dual_synapse_en=False, delay_value=0,
             shadow_uram_offset=0, legacy_noise_en=0,
             soft_reset_en=False, decay_ex=0, decay_in=0, coba_mode=0, E_ex=0, E_in=0,
             decay_w=0, delta_w=0):
        self.theta = theta
        self.nu = nu
        self.Lambda = Lambda
        self.refractory_max = refractory_max
        self.dual_synapse_en = 1 if dual_synapse_en else 0
        self.delay_value = delay_value
        self.shadow_uram_offset = shadow_uram_offset
        self.legacy_noise_en = legacy_noise_en
        self.soft_reset_en = soft_reset_en
        self.decay_ex = decay_ex
        self.decay_in = decay_in
        self.coba_mode = coba_mode
        self.E_ex = E_ex
        self.E_in = E_in
        self.decay_w = decay_w  # AdEx adaptation decay, x256 (8-bit, CMD 13 bits 32:25)
        self.delta_w = delta_w  # AdEx adaptation increment on spike (8-bit, CMD 13 bits 40:33)

    def get_theta(self):
        return self.theta

    def get_nu(self):
        return self.nu

    def get_Lambda(self):
        return self.Lambda

    def get_neuronModel(self):
        return 2

    def get_refractory_max(self):
        return getattr(self, 'refractory_max', 0)

    def get_dual_synapse_en(self):
        return getattr(self, 'dual_synapse_en', False)

    def get_delay_value(self):
        return getattr(self, 'delay_value', 0)

    def get_soft_reset_en(self):
        return getattr(self, 'soft_reset_en', False)

    def get_decay_ex(self):
        return getattr(self, 'decay_ex', 0)

    def get_decay_in(self):
        return getattr(self, 'decay_in', 0)

    def get_decay_w(self):
        return getattr(self, 'decay_w', 0)

    def get_delta_w(self):
        return getattr(self, 'delta_w', 0)

    def get_shadow_uram_offset(self):
        return getattr(self, 'shadow_uram_offset', 0)
    def get_legacy_noise_en(self):
        return getattr(self, 'legacy_noise_en', 0)


class ANN_neuron(neuron_model):
    """
    Memory-less neuron model.

    Lambda : int
        set to 0 for memory-less neuron

    """

    def __init__(self, theta, nu=-17, Lambda=0, refractory_max=0, dual_synapse_en=False, delay_value=0,
                 shadow_uram_offset=0, legacy_noise_en=0, soft_reset_en=False):
        self.theta = theta
        self.nu = nu
        self.Lambda = Lambda
        self.refractory_max = refractory_max
        self.dual_synapse_en = 1 if dual_synapse_en else 0
        self.delay_value = delay_value
        self.shadow_uram_offset = shadow_uram_offset
        self.legacy_noise_en = legacy_noise_en
        self.soft_reset_en = soft_reset_en

    def get_theta(self):
        return self.theta

    def get_nu(self):
        return self.nu

    def get_Lambda(self):
        return self.Lambda

    def get_neuronModel(self):
        return 0


class IF_neuron(neuron_model):
    """
    IF (Integrate-and-Fire) neuron model.

    True non-leaky integrate-and-fire. MP only changes via synaptic weight
    accumulation. No leak, no noise. Use with soft_reset_en=True to approximate
    ReLU activation (residual MP preserved after spike).
    """

    def __init__(self, theta, nu=-17, Lambda=63, refractory_max=0, dual_synapse_en=False, delay_value=0,
                 shadow_uram_offset=0, legacy_noise_en=0,
                 soft_reset_en=False, decay_ex=0, coba_mode=0, E_ex=0, E_in=0):
        self.theta = theta
        self.nu = nu
        self.Lambda = Lambda  # stored only; IF is non-leaky, get_Lambda() returns 0
        self.refractory_max = refractory_max
        self.dual_synapse_en = 1 if dual_synapse_en else 0
        self.delay_value = delay_value
        self.shadow_uram_offset = shadow_uram_offset
        self.legacy_noise_en = legacy_noise_en
        self.soft_reset_en = soft_reset_en
        self.decay_ex = decay_ex
        self.coba_mode = coba_mode
        self.E_ex = E_ex
        self.E_in = E_in

    def get_theta(self):
        return self.theta

    def get_nu(self):
        return getattr(self, 'nu', -17)

    def get_Lambda(self):
        return 0

    def get_soft_reset_en(self):
        return int(getattr(self, 'soft_reset_en', False))

    def get_soft_reset(self):
        return self.get_soft_reset_en()

    def get_neuronModel(self):
        return 3
