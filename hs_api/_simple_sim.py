# from numba import jit
import numpy as np
import yaml
from ast import literal_eval
import copy
from scipy.sparse import dok_array, csr_matrix
from fxpmath import Fxp
from fxpmath.functions import leftshiftArr, rightshiftArr


def _wrap12(x):
    """Two's-complement wrap to 12 bits, like the RTL's 12-bit signed I_ex/I_in registers
    (hw_ref_model.wrap12): 2047 + 1 -> -2048."""
    x = np.asarray(x, dtype=np.int64)
    return ((x + 2048) & 0xFFF) - 2048


def _wrap24(x):
    """Two's-complement wrap to 24 bits, like the RTL's COBA product (hw_ref_model.wrap24)."""
    x = np.asarray(x, dtype=np.int64)
    return ((x + 8388608) & 0xFFFFFF) - 8388608


def _dense_int(x):
    """A sparse or dense column/vector of synaptic sums as a flat int64 array."""
    x = np.asarray(x.todense() if hasattr(x, "todense") else x).flatten()
    return np.rint(x).astype(np.int64)


MAX_SYN_DELAY = 63  # 6-bit delay field of the 64-bit synapse entry


def _negative_part(weights):
    """Keep only the negative (inhibitory) entries of a weight matrix, sparse or dense."""
    if hasattr(weights, "minimum"):
        return weights.minimum(0)
    return np.minimum(weights, 0)


def load_network(input, connex, output):
    """Loads the network specification.

    This function loads the inputs and connections specified for the network.
    Also determines the number of FPGA cores to be used.

    Parameters
    ----------
    input : str, optional
        Path to file specifying network inputs. (the default is the path in config.yaml)
    connex : str, optional
        Path to file specifying network connections. (the default is the path in config.yaml)

    Returns
    -------
    axons : dict
        Dictionary specifying axons in the network. Key: axon number Value: Synapse Weights
    connections : dict
        Dictionary specifying neurons in the network. Key: Neuron Number Value: Synapse Weights
    inputs : dict
        Dictionary specifying inputs to the network. Key, Time Step Value, axon
    outputs : dict
        TODO: I'm not sure what the outputs are for. I belive it's unused
    ncores : int
        The number of cores peresent in the CRI system

    """
    axons = {}
    connections = {}
    inputs = {}
    outputs = {}

    # Load in the connectivity file
    ax = None
    with open(connex, "r") as f:
        for line in f:
            if not line.startswith("#"):
                if "axons" in line.lower():
                    ax = True
                elif "neurons" in line.lower():
                    ax = False
                else:
                    pre, post = line.split(":")
                    weights = literal_eval(post.strip())
                    weights = [(int(i[0]), float(i[1])) for i in weights]
                    if ax:
                        axons[int(pre.strip())] = weights
                    else:
                        connections[int(pre.strip())] = weights

    # Load in the inputs file
    with open(input, "r") as f:
        for line in f:
            if not line.startswith("#"):
                pre, post = line.split(":")
                inputs[int(pre.strip())] = literal_eval(post.strip())

    with open(output, "r") as f:
        for line in f:
            if not line.startswith("#"):
                pre, post = line.split(":")
                outputs[int(pre.strip())] = literal_eval(post.strip())

    ## Get the number of cores to map to
    # n_cores = 0
    # for fpga_cluster_num, fpga_cluster in enumerate(ARCH):
    #    for fpga_num, fpga in enumerate(fpga_cluster['FPGA']):
    #        for core_cluster_num, core_cluster, in enumerate(fpga['Core_cluster']):
    #            for core_num in range(int(core_cluster['Cores'])):
    #                n_cores += 1
    #
    # print(n_cores)

    # assignment = partition(connex,n_cores)

    assert len(connections.keys()) - 1 in connections.keys()

    return axons, connections, inputs, outputs  # , n_cores


# @jit(nopython=True)
def phase_one(neuronModel, threshold, membranePotentials, firedNeurons):
    """updates neuron membrane potentials and looks for spikes

    This function scans through the neurons in the network, checks if any neurons have spiked, and updates membrane potenntialsu

    Parameters
    ----------
    neuronModel : int
        The neuron model that defines the membrane potential update.
    threshold : int
        The membrane potential above which the neuron will spike.
    membranePotentials : numpy array
        A numpy array containing the current membrane potential of each neuron in the network. Each index is the membrane potential of the neuorn at the
        corresponding index.
    firedNeurons : list
        A list to enter fired neurons into.

    Returns
    -------
    membranePotentials : numpy array
        A numpy array containing the updated membrane potential of each neuron in the network. Each index is the membrane potential of the neuorn at the
        corresponding index.
    firedNeurons : list
        A list containing the indicies of neurons that fired.

    Notes
    -----
    (Neuron Model = 0) ==> memory-less neuron
    (Neuron Model = 1) ==> Incremental I&F Neuron (We can leave out this neuron type in the simulator as this needs the abstraction of the neuron group).
    (Neuron Model = 2) ==> Leaky I&F Neuron
    (Neuron Model = 3) ==> Non-leaky I&F Neuron

    """
    for neuron, potential in enumerate(membranePotentials):
        if potential > threshold:
            membranePotentials[neuron] = 0  # subtraction model
            firedNeurons.append(neuron)  # np.append(firedNeurons, neuron)
        else:
            # match neuronModel:
            if neuronModel == 0:
                membranePotentials[neuron] = 0
            elif neuronModel == 2:
                membranePotentials[neuron] = membranePotentials[neuron] - (
                    membranePotentials[neuron] // (2**3)
                )
            elif neuronModel == 3:
                membranePotentials[neuron] = membranePotentials[neuron]
            else:
                raise Exception(
                    "Invaled Neuron model supplied, note neuron model 1 not supported"
                )
    return membranePotentials, firedNeurons


# @jit(nopython=True) # can't pass dict
def phase_two(firedNeurons, currentInputs, membranePotentials, axons, connections):
    """Processes spikes

    This function scans through the spiked neurons and axons in the network, and updates the membrane potential of all immediate postsynaptic neurons

    Parameters
    ----------
    firedNeurons : list
        A list containing the indicies of neurons that fired.
    currentInputs : list
        A list containing the indicies of spiked axons.
    membranePotentials : numpy array
        A numpy array containing the current membrane potential of each neuron in the network. Each index is the membrane potential of the neuorn at the
        corresponding index.
    axons : dict
        Dictionary specifying axons in the network. Key: axon number Value: Synapse Weights
    connections : dict
        Dictionary specifying neurons in the network. Key: Neuron Number Value: Synapse Weights

    Returns
    -------
    membranePotentials : numpy array
        A numpy array containing the updated membrane potential of each neuron in the network. Each index is the membrane potential of the neuorn at the
        corresponding index.

    """
    for input in currentInputs:
        synapses = axons[input]
        for synapse in synapses:
            # synapse[0] = neuron index, synapse[1] = synapse weight
            membranePotentials[synapse[0]] = membranePotentials[synapse[0]] + synapse[1]
            # go through all neurons the axon has synapses to and update the membrane potentials

    for spike in firedNeurons:
        synapses = connections[spike]
        for synapse in synapses:
            membranePotentials[synapse[0]] = membranePotentials[synapse[0]] + synapse[1]
            # go through all neurons the fired neuron has synapses to and update the membrane potentials

    return membranePotentials


def simulate(neuronModel, threshold, axons, connections, inputs):
    """
    Simulates the network

    This function simulates the SNN as processed on the CRI hardware in python and prints spiked neurons/ membrane potentials to terminal for
    each timestep

    Parameters
    ----------
    neuronModel : int
        The neuron model that defines the membrane potential update.
    threshold : int
        The membrane potential above which the neuron will spike.
    axons : dict
          Dictionary specifying axons in the network. Key: axon number Value: Synapse Weights
    connections : dict
          Dictionary specifying neurons in the network. Key: Neuron Number Value: Synapse Weights
    inputs : dict
          Dictionary specifying inputs to the network. Key, Time Step Value, axon

    Notes
    -----
    (Neuron Model = 0) ==> memory-less neuron
    (Neuron Model = 1) ==> Incremental I&F Neuron (We can leave out this neuron type in the simulator as this needs the abstraction of the neuron group).
    (Neuron Model = 2) ==> Leaky I&F Neuron
    (Neuron Model = 3) ==> Non-leaky I&F Neuron

    In the below equations, curr_potential is what we read from the memory and next_potential is what we write into the memory for updates.

    For Phase 1:-

    For all neurons:-

      if (curr_potential  > threshold)           next_potential = 36'd0;

      else    if (neuron_model==2'd0)  next_potential  = 36'd0;

                  else if (neuron_model==2'd1)  next_potential   =  curr_potential  + i+1;  //where i is the neuron group index.

                  else if (neuron_model==2'd2)  next_potential   =   curr_potential    - ( curr_potential  >>> 3);
                  else if (neuron_model==2'd3)  next_potential   = curr_potential  ;

    For Phase 2:-

                for all synapse connections of active inputs and fired neurons:-

                              next_potential  =  curr_potential  + synapse weight;
    """
    # = load_network()
    timesteps = range(
        len(inputs)
    )  # TODO What if not every timestep is enumerated in inputs
    numNeurons = len(connections)
    membranePotentials = np.zeros(numNeurons)
    firedNeurons = []  # np.array([], dtype=np.single)
    for time in timesteps:
        currentInputs = np.array(inputs[time])
        # do phase one
        membranePotentials, firedNeurons = phase_one(
            neuronModel, threshold, membranePotentials, firedNeurons
        )
        # phase_one(threshold,membranePotentials,firedNeurons)#look for any spiked neurons

        # do phase two
        # print(time, firedNeurons)
        membranePotentials = phase_two(
            firedNeurons, currentInputs, membranePotentials, axons, connections
        )  # update the membrane potentials

        # print(time, 'Vmem', membranePotentials)

        firedNeurons = []  # np.array([])


def read_config(config_path):
    """reads in the network configuaration file

    Parameters
    ----------
    config_path : str
        The path to the yaml file specifying the network parameters

    Returns
    -------
    config : dict
        A dicitonary containing the configuration parameters from the yaml file. Key: parameter name Value: parameter value

    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    return config


def map_neuron_type_to_int(neuron_type):
    """maps neuron type strings to integer

    Parameters
    ----------
    neuron_type : str
        neuron type specifier: I&F for integrate and fire, LI&F for leaky integrate and fire, ANN for memoryless neuron

    Returns
    -------
    neuron_int : int
        Integer specifier for neuon type, I&F:3 LI&F:2 ANN:0

    Raises
    ------
    Exception
        If neuron_type doesn't match one of the specified types

    """
    mapping = {"I&F": 3, "LI&F": 2, "ANN": 0}
    try:
        neuron_int = mapping[neuron_type]
        return neuron_int
    except:
        raise Exception("Invalid neuron type")


def run_sim():
    """Reads in netwokr parameters from config file and runs network simulation
    Reads in network parameters from config.yaml and simulates the network. At each timestep fired neurons and post firing membrane potentials are printed to the terminal.

    """
    config_path = r"./config.yaml"
    config = read_config(config_path)

    input = config["inputs_file"]
    connex = config["connectivity_file"]
    output = config["outputs_file"]
    neuron_model = map_neuron_type_to_int(config["neuron_type"])
    threshold = config["global_neuron_params"]["v_thr"]

    axons, connections, inputs, outputs = load_network(
        input=input, connex=connex, output=output
    )

    simulate(neuron_model, threshold, axons, connections, inputs)


class simple_sim:
    def __init__(self, axons, connections, outputs, syn_delay=0, synapse_delays=None):
        """
        syn_delay : int, 0-63
            network-wide synapse delay in steps (CRI_network(syn_delay=d); on the hardware the
            6-bit delay field of every 64-bit synapse entry).
        synapse_delays : dict, optional
            per-synapse overrides, {("axon" | "neuron", pre_index, post_index): delay}, with the
            simulator's internal indices.  Synapses not listed use syn_delay.
        """
        self.stepNum = 0
        self.syn_delay = int(syn_delay)
        self.synapse_delays = dict(synapse_delays or {})
        for d in [self.syn_delay] + list(self.synapse_delays.values()):
            if not 0 <= int(d) <= MAX_SYN_DELAY:
                raise ValueError("synapse delay %d outside 0-%d" % (d, MAX_SYN_DELAY))
        self.formatDict = {
            "membrane_potential": "fxp-s35/0",
            "synapse_weights": "fxp-s16/0",
            "voltage_threshold": "fxp-s35/0",
            "perturbation": "fxp-s17/0",
            "shift": "fxp-s6/0",
        }
        # self.neuronModel = neuronModel
        # self.threshold = Fxp(threshold,dtype=self.formatDict['voltage_threshold'])
        self.axons = axons
        self.connections = connections
        self.outputs = outputs
        # self.perturb = perturb
        # self.perturbMag = perturbMag
        # self.leak = leak
        # TODO: remove the self.sparse option it's just for testing
        # self.sparse = sparse
        # self.inputs = inputs
        # self.timesteps = range(len(inputs)) #TODO What if not every timestep is enumerated in inputs
        self.numNeurons = len(connections)
        self.gen_weights()
        self._gen_delay_groups()

        self.initialize_sim_vars(self.numNeurons)


    def get_membranePotentials(self):
        return self.membranePotentials

    def set_perturbMag(self, perturbMag):
        self.perturbMag = perturbMag

    def initialize_sim_vars(self, numNeurons):
        self.membranePotentials = Fxp(
            np.zeros(numNeurons), dtype=self.formatDict["membrane_potential"]
        )
        self.I_ex = np.zeros(numNeurons, dtype=np.int32)
        self.I_in = np.zeros(numNeurons, dtype=np.int32)
        self.w = np.zeros(numNeurons, dtype=np.int32)  # AdEx adaptation, unsigned 8-bit (0..255)
        # Per-synapse delay buffer: delivery step -> [total, inhibitory] per-neuron weight sums.
        # Keeping the inhibitory (negative-weight) part separate preserves the per-synapse sign
        # routing into I_ex / I_in when the weights are finally delivered.
        self.delay_buffer = {}
        self.firedNeurons = []  # np.array([], dtype=np.single)

    """
    def free_run(self):
        for time in self.timesteps:
            currentInputs = np.array(self.inputs[time])
            #do phase one
            self.membranePotentials, self.firedNeurons = phase_one(self.neuronModel, self.threshold, self.membranePotentials, self.firedNeurons)
            # phase_one(threshold,membranePotentials,firedNeurons)#look for any spiked neurons

            #do phase two
            #print(time, self.firedNeurons)
            self.membranePotentials = phase_two(self.firedNeurons, currentInputs, self.membranePotentials, self.axons, self.connections)#update the membrane potentials

            #print(time, 'Vmem', self.membranePotentials)

            self.firedNeurons = [] #np.array([])
            #
    """

    def gen_weights(self):
        nNeurons = len(self.connections)
        nAxons = len(self.axons)
        S = dok_array((nNeurons, nNeurons), dtype=np.float32)
        for key, value in self.connections.items():
            for synapse in value[0]:
                presynapticIdx = key
                postsynapticIdx, weight = synapse
                S[presynapticIdx, postsynapticIdx] = weight

        A = dok_array((nAxons, nNeurons), dtype=np.float32)
        for key, value in self.axons.items():
            for synapse in value:
                presynapticIdx = key
                postsynapticIdx, weight = synapse
                A[presynapticIdx, postsynapticIdx] = weight
        ##breakpoint()
        # self.neuronWeights = np.transpose(S)
        # self.axonWeights = np.transpose(A)
        # breakpoint()
        self.neuronWeights = Fxp(
            csr_matrix(S.transpose()), dtype=self.formatDict["synapse_weights"]
        )
        self.axonWeights = Fxp(
            csr_matrix(A.transpose()), dtype=self.formatDict["synapse_weights"]
        )

    def _gen_delay_groups(self):
        """Group the synapses by delay.  None means no synapse is delayed (the original path).
        Otherwise {delay: (axon_mask, neuron_mask)}, masks shaped like axonWeights/neuronWeights
        (post x pre) with 1 where a synapse has that delay; mask None = every synapse."""
        delays = {self.syn_delay} | {int(d) for d in self.synapse_delays.values()}
        if delays == {0}:
            self._delay_groups = None
            return
        if not self.synapse_delays:
            self._delay_groups = {self.syn_delay: None}
            return
        nNeurons, nAxons = len(self.connections), len(self.axons)
        masks = {d: (dok_array((nNeurons, nAxons), dtype=np.float32),
                     dok_array((nNeurons, nNeurons), dtype=np.float32)) for d in delays}
        for kind, pres, m in (("axon", self.axons, 0), ("neuron", self.connections, 1)):
            for pre, value in pres.items():
                for post, _w in (value if kind == "axon" else value[0]):
                    d = int(self.synapse_delays.get((kind, pre, post), self.syn_delay))
                    masks[d][m][post, pre] = 1
        self._delay_groups = {d: (csr_matrix(ma), csr_matrix(mn)) for d, (ma, mn) in masks.items()}

    def _synaptic_input(self, a, spikeVec, mask):
        """This step's (total, inhibitory) weight sums per neuron for the synapses in `mask`."""
        Wa, Wn = self.axonWeights.get_val(), self.neuronWeights.get_val()
        if mask is not None:
            Wa, Wn = Wa.multiply(mask[0]), Wn.multiply(mask[1])
        total = _dense_int(Wa @ a + Wn @ spikeVec)
        inh = _dense_int(_negative_part(Wa) @ a + _negative_part(Wn) @ spikeVec)
        return total, inh

    def write_synapse(self, preIndex, postIndex, weight, axonFlag=False):
        ##breakpoint()
        # do the new code
        if axonFlag:
            self.axonWeights[postIndex, preIndex] = weight
        else:
            self.neuronWeights[postIndex, preIndex] = weight
        """
        if axonFlag:
            synapses = self.axons[preIndex]
        else:
            synapses = self.connections[preIndex]
        search_synapses = [idx for idx,i in enumerate(synapses) if i[0] == postIndex ]
        if (len(search_synapses) != 1):
            raise ValueError('0 or multiple valid synapses found')
        synapseIdx = (search_synapses[0])
        if axonFlag:
            self.axons[preIndex][synapseIdx] = (self.axons[preIndex][synapseIdx][0],weight)
        else:
            self.connections[preIndex][synapseIdx] = (self.connections[preIndex][synapseIdx][0],weight)
        """

    def read_synapse(self, preIndex, postIndex, axonFlag=False):
        # #breakpoint()
        if axonFlag:
            return self.axonWeights[postIndex, preIndex]()
        else:
            return self.neuornWeights[postIndex, preIndex]()
        """
        if axonFlag:
            synapses = self.axons[preIndex]
        else:
            synapses = self.connections[preIndex]
        search_synapses = [idx for idx,i in enumerate(synapses) if i[0] == postIndex ]
        if (len(search_synapses) != 1):
            raise ValueError('0 or multiple valid synapses found')
        synapseIdx = (search_synapses[0])
        if axonFlag:
            return self.axons[preIndex][synapseIdx]
        else:
            return self.connections[preIndex][synapseIdx]
        """

    def get_perturbMag(self):
        perturbs = [
            self.connections[key][1].get_nu() for key in self.connections.keys()
        ]  # get the nth element of each tuple which is neuron model
        return perturbs

    def get_theta(self):
        threshs = [
            self.connections[key][1].get_theta() for key in self.connections.keys()
        ]  # get the nth element of each tuple which is neuron model
        return threshs

    def get_Lambda(self):
        # breakpoint()
        leaks = [
            self.connections[key][1].get_Lambda() for key in self.connections.keys()
        ]  # get the nth element of each tuple which is neuron model
        return leaks

    def get_model(self):
        # breakpoint()
        leaks = [
            self.connections[key][1].get_neuronModel() for key in self.connections.keys()
        ]  # get the nth element of each tuple which is neuron model
        return leaks

    def step_run(self, inputs):
        # breakpoint()
        #
        leaks = np.array(self.get_Lambda())
        # getattr: ANN_neuron and models pickled before these fields existed have no decay_ex/decay_in
        models = [self.connections[key][1] for key in self.connections.keys()]
        decay_exs = np.array([getattr(m, 'decay_ex', 0) for m in models], dtype=np.int64)
        decay_ins = np.array([getattr(m, 'decay_in', 0) for m in models], dtype=np.int64)
        coba_modes = np.array([getattr(m, 'coba_mode', 0) for m in models], dtype=np.int64)
        E_exs = np.array([getattr(m, 'E_ex', 0) for m in models], dtype=np.int64)
        E_ins = np.array([getattr(m, 'E_in', 0) for m in models], dtype=np.int64)
        decay_ws = np.array([getattr(m, 'decay_w', 0) for m in models], dtype=np.int64)
        delta_ws = np.array([getattr(m, 'delta_w', 0) for m in models], dtype=np.int64)
        psc_neurons = np.where((decay_exs > 0) | (decay_ins > 0))[0]
        threshs = self.get_theta()
        perturbs = self.get_perturbMag()
        lifNeurons = np.where(np.array(self.get_model()) == 2)[0]
        memLessNeurons = np.where(np.array(self.get_model()) == 0)[0]

        if False:  # (self.stepNum == self.timesteps):
            print("Reinitializing simulation to timestep zero")
            initialize_sim_vars()
            self.stepNum == 0
        else:
            # membranePotentials = copy.deepcopy(self.membranePotentials)
            nNeurons = len(self.connections)
            nAxons = len(self.axons)
            perturbBits = 17
            # generate nNueron number of random numbers in [-2^16, 2^16]
            perturbation = Fxp(
                np.random.randint(
                    -1 * 2 ** (perturbBits - 1), 2 ** (perturbBits - 1), size=nNeurons
                ),
                dtype=self.formatDict["membrane_potential"],
            )  # upper is exclusive so no need to subtract one
            # balancing the positive and negative distribution by setting LSB to 1
            perturbation(perturbation | Fxp(1, dtype="fxp-u35/0"))
            # signed left shift increase the magnitude of the perturbation
            perturbation = leftshiftArr(perturbation, perturbs, np.greater(perturbs, 0))
            # signed right shift decrease the magnitude of the perturbation
            perturbation = rightshiftArr(
                perturbation, np.absolute(perturbs), np.less(perturbs, 0)
            )
            # add the noise to the membrane potential
           # if any(a != -16 for a in perturbs):
           #     self.membranePotentials(self.membranePotentials + perturbation)

            # spike when the membrane potential > self.threshold
            spiked_inds = np.nonzero(self.membranePotentials() > threshs)

            soft_resets = np.array([self.connections[key][1].get_soft_reset_en() 
                         for key in self.connections.keys()])
            soft_reset_inds = spiked_inds[0][soft_resets[spiked_inds[0]].astype(bool)]
            hard_reset_inds = spiked_inds[0][~soft_resets[spiked_inds[0]].astype(bool)]
            if len(hard_reset_inds) > 0:
                self.membranePotentials[hard_reset_inds] = 0
            if len(soft_reset_inds) > 0:
                self.membranePotentials[soft_reset_inds] = (
                    self.membranePotentials[soft_reset_inds] - 
                    np.array(threshs)[soft_reset_inds]
                )
            # TODO: you may be able to avoid the transpose if you use fortran ordering flatten
            self.firedNeurons = np.transpose(spiked_inds).flatten().tolist()

            # AdEx spike increment, hw_ref_model.py:72: w = (w' + delta_w) & 0xFF.
            # The simulator sees a spike at the top of the step AFTER the one where V crossed
            # threshold, and w still holds that step's decayed w', so adding delta_w here and
            # decaying below gives the same w sequence as the hardware.
            if psc_neurons.size > 0 and len(spiked_inds[0]) > 0:
                spiked_psc = np.intersect1d(spiked_inds[0], psc_neurons)
                self.w[spiked_psc] = (self.w[spiked_psc].astype(np.int64) + delta_ws[spiked_psc]) & 0xFF

            # you'll need to do extra work here depending on neuron type
            # if self.neuronModel == 0:
            # memoryless neuron
            # in this scenario you "might" be able to save some time by not reseting
            # the spiked neurons above
            #    self.membranePotentials.fill(0)
            # if self.neuronModel == 2:
            # Leaky Integrate and fire
            #breakpoint()
            #update LIF neurons
            #
            # COBA driving force uses V as it was BEFORE the leak (RTL: Vn = V - leak + drive,
            # drive computed from V[11:0]), so take a copy before the leak changes it.
            V_pre_leak = np.rint(np.asarray(self.membranePotentials(), dtype=np.float64)).astype(np.int64)
            if lifNeurons.size > 0:
                # Lambda >= 32 means no leak (hw_ref_model: "leak>=32 -> 0"). Clamping to 32 and
                # floor-dividing is NOT the same for negative V: -492 // 2**32 = -1, so V would
                # creep up by 1 every step. Use exactly 0 instead.
                clamped_leaks = np.where(leaks[lifNeurons] >= 32, 32, leaks[lifNeurons])
                leak_terms = self.membranePotentials[lifNeurons] // np.power(2, clamped_leaks)
                leak_terms = np.where(leaks[lifNeurons] >= 32, 0, leak_terms)
                self.membranePotentials[lifNeurons] = self.membranePotentials[lifNeurons] - leak_terms      

            #update ANN neurons
            if memLessNeurons.size > 0:
                self.membranePotentials[memLessNeurons] = 0
            # Exponential PSC (delta_mode=0), from hw_ref_model.py / internal_events_processor.v:
            #   I' = wrap12((I * decay) >>> 12) for I_ex and I_in, then V += I_ex' + I_in'.
            #   >> on numpy ints is an arithmetic shift (floor), like the RTL's >>>, so a
            #   negative I_in decays toward -1, not 0.
            if psc_neurons.size > 0:
                I_ex = self.I_ex[psc_neurons].astype(np.int64)
                I_in = self.I_in[psc_neurons].astype(np.int64)
                self.I_ex[psc_neurons] = _wrap12((I_ex * decay_exs[psc_neurons]) >> 12)
                self.I_in[psc_neurons] = _wrap12((I_in * decay_ins[psc_neurons]) >> 12)
                dex = self.I_ex[psc_neurons].astype(np.int64)
                din = self.I_in[psc_neurons].astype(np.int64)
                # COBA (coba_mode=1), hw_ref_model.py:61-66: the decayed currents act as
                # conductances scaled by the driving force (E - V), using only V's low 12 bits:
                #   dex = wrap24(I_ex' * (E_ex - wrap12(V))) >>> 12   (same for I_in', E_in)
                # CUBA (coba_mode=0) adds I_ex' + I_in' directly.
                coba = coba_modes[psc_neurons] != 0
                if coba.any():
                    v12 = _wrap12(V_pre_leak[psc_neurons][coba])
                    dex[coba] = _wrap24(dex[coba] * (E_exs[psc_neurons][coba] - v12)) >> 12
                    din[coba] = _wrap24(din[coba] * (E_ins[psc_neurons][coba] - v12)) >> 12
                # AdEx decay, hw_ref_model.py:56: w' = ((w * decay_w) & 0xFFFF) >> 8, every step.
                # w' is unsigned and only ever subtracted: Vn = V + drive_ex + drive_in - w'.
                w = self.w[psc_neurons].astype(np.int64)
                self.w[psc_neurons] = ((w * decay_ws[psc_neurons]) & 0xFFFF) >> 8
                self.membranePotentials[psc_neurons] = (
                    self.membranePotentials[psc_neurons] + dex + din
                    - self.w[psc_neurons].astype(np.int64)
                )


            # leakage = Fxp(self.membranePotentials, dtype=self.formatDict['membrane_potential'])
            # leakage(leakage >> leaks)
            # self.membranePotentials(self.membranePotentials() - leakage)

            # now let's try phase two
            a = np.zeros(nAxons)
            a[inputs] = 1
            a = np.atleast_2d(a)
            a = csr_matrix(np.transpose(a))
            # a = Fxp(csr_matrix(a),dtype=self.formatDict['membrane_potential'])
            spikeVec = np.zeros(nNeurons)
            spikeVec[spiked_inds] = 1
            spikeVec = np.atleast_2d(spikeVec)
            spikeVec = csr_matrix(np.transpose(spikeVec))
            # s = Fxp(csr_matrix(s),dtype=self.formatDict['membrane_potential'])

            # breakpoint()
            # membraneUpdatesAxon = self.axonWeights.matmul(a)
            # membraneUpdates = self.neuronWeights.matmul(spikeVec)
            # do things a little lazy for now
            membraneUpdatesAxon = self.axonWeights.get_val() @ a
            membraneUpdates = self.neuronWeights.get_val() @ spikeVec
            # breakpoint()
            membraneUpdatesAxon = Fxp(
                membraneUpdatesAxon, dtype=self.formatDict["membrane_potential"]
            )
            # breakpoint()
            membraneUpdates = Fxp(
                membraneUpdates, dtype=self.formatDict["membrane_potential"]
            )

            # breakpoint()
            combinedUpdates = (membraneUpdates + membraneUpdatesAxon).transpose().get_val().toarray().flatten()
            inh = None
            # Per-synapse delay (64-bit synapse delay field): a weight sent in step t with delay d
            # is delivered in Phase 2 of step t + d, exactly where an undelayed weight would land,
            # so it enters I_ex/I_in at t + d and first moves V at t + d + 1 (test_bio_features_hw
            # _model(): inputs shifted by syn_delay).  Not modelled: the 1,023-entry slot limit.
            if self._delay_groups is not None:
                total = np.zeros(nNeurons, dtype=np.int64)
                inh = np.zeros(nNeurons, dtype=np.int64)
                for d, mask in self._delay_groups.items():
                    t_d, i_d = self._synaptic_input(a, spikeVec, mask)
                    if d == 0:
                        total += t_d
                        inh += i_d
                    elif t_d.any() or i_d.any():
                        slot = self.delay_buffer.setdefault(
                            self.stepNum + d,
                            [np.zeros(nNeurons, dtype=np.int64), np.zeros(nNeurons, dtype=np.int64)])
                        slot[0] += t_d
                        slot[1] += i_d
                due = self.delay_buffer.pop(self.stepNum, None)
                if due is not None:
                    total += due[0]
                    inh += due[1]
                combinedUpdates = total.astype(np.float64)
            # PSC neurons: each synapse is routed by the sign of ITS weight (RTL Phase 2):
            # weight >= 0 -> I_ex, weight < 0 -> I_in. Splitting the weight matrices keeps a
            # +300 and a -500 arriving in the same step apart (their net sum would be wrong).
            if psc_neurons.size > 0:
                if inh is None:
                    inh = _dense_int(
                        _negative_part(self.axonWeights.get_val()) @ a
                        + _negative_part(self.neuronWeights.get_val()) @ spikeVec
                    )
                total = np.rint(combinedUpdates).astype(np.int64)
                exc = total - inh
                self.I_ex[psc_neurons] = _wrap12(self.I_ex[psc_neurons].astype(np.int64) + exc[psc_neurons])
                self.I_in[psc_neurons] = _wrap12(self.I_in[psc_neurons].astype(np.int64) + inh[psc_neurons])
                combinedUpdates[psc_neurons] = 0
            membranePotentials = self.membranePotentials + Fxp(combinedUpdates, dtype=self.formatDict["membrane_potential"])
            membranePotentials = membranePotentials.flatten()
            self.membranePotentials(membranePotentials)
            # breakpoint()
            self.stepNum = self.stepNum + 1
            ##breakpoint()
            outputSpikes = [i for i in self.firedNeurons if i in self.outputs]
            return self.membranePotentials(), outputSpikes
