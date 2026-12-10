from hs_api._simple_sim import simple_sim, map_neuron_type_to_int

# from cri_simulations import network
# from cri_simulations.utils import *
from connectome_utils.connectome import *
from bidict import bidict
import os
import copy
import logging
import numpy as np

# handle the ordering of the elements of an entry in the neurons dictionary
synapseIdx = 0
modelIdx = 1


class perturbMagError(ValueError):
    pass


class CRI_network:
    """
    This class represents a CRI network which initializes the network, checks hardware, generates connectome,
    formats input, reads and writes synapse, and runs simulation steps.

    Attributes
    ----------
    userAxons : dict
        A copy of the axons dictionary provided by the user.
    userConnections : dict
        A copy of the connections dictionary provided by the user.
    config : dict
        The configuration parameters for the network.
    perturb : bool
        A boolean value indicating whether to perturb the network.
    perturbMag : int
        The magnitude of perturbation.
    simpleSim : str
        A string representing the simple simulation.
    key2index : dict
        A dictionary mapping keys to indices.
    simDump : bool
        A boolean value indicating whether to dump simulation results.
    connectome : str
        A string representing the connectome of the network.
    axons : dict
        The formatted axons dictionary.
    connections : dict
        The formatted connections dictionary.


    Examples
    --------
    >>> axons = {'axon1': [('neuron1', 1), ('neuron2', 2)]}
    >>> connections = {'neuron1': [('axon1', 1)], 'neuron2': [('axon1', 2)]}
    >>> config = {'neuron_type': 'type1', 'global_neuron_params': {'v_thr': 1.0}}
    >>> outputs = ['output1', 'output2']
    >>> network = CRI_network(axons, connections, config, outputs)
    """

    # TODO: remove inputs
    # TODO: move target config.yaml
    def __init__(
            self, axons, connections, outputs, target=None, simDump=False, coreID=0,
            syn_64bit=False, syn_delay=0, membership=None, n_cores=None, plasticity=None
    ):
        # return
        # breakpoint()
        if target:  # check if user provides an override for target
            self.target = target
        else:
            if (
                self.checkHw()
            ):  # if not check for the magic file and set to run on hardware if the magic file exists
                self.target = "CRI"
            else:
                self.target = "simpleSim"

        if self.target == "CRI":
            from hs_bridge import network

        self.outputs = outputs  # outputs is a list
        # Checking for the axon type and synapse length
        if type(axons) == dict:
            for keys in axons:
                for values in axons[keys]:
                    if not ((type(values) == tuple) and (len(values) in (2, 3, 4))):
                        logging.error(
                            "Each synapse should only consists of 2 elements: neuron, weight"
                        )
        else:
            logging.error("Axons should be a dictionary")
        self.userAxons = copy.deepcopy(
            axons
        )  # Checking for the connection type and synapse length
        if type(connections) == dict:
            for keys in connections:
                # print(keys)
                if connections[keys]:
                    for values in connections[keys][
                        synapseIdx
                    ]:  # synapse list is first element in tuple
                        if not ((type(values) == tuple) and (len(values) in (2, 3, 4))):
                            logging.error(
                                "Each synapse should only consists of 2 elements: neuron, weight"
                            )
        else:
            logging.error("Connections should be a dictionary")
        self.userConnections = copy.deepcopy(connections)

        # Checking for config type and keys
        # self.perturb = perturb
        # if perturbMag > 35 or perturbMag < 0 or not isinstance(perturbMag, int):
        #    raise perturbMagError('bad perturbMag')
        # self.perturbMag = perturbMag
        # if perturbMag:
        #    if perturbMag > 16:
        #        logging.error("perturbMag must be less than 16")
        # self.leak = leak
        # if leak > 2**6:
        #    logging.error("Leak must be less than two to the sixth")
        # self.perturbMag = perturbMag
        self.simpleSim = None
        self.key2index = {}
        self.simDump = simDump
        self.connectome = None
        self._delay_queue = []
        self._delay_map = {}
        self.syn_64bit = syn_64bit
        self._check_hw_delays(axons, connections)
        self._preprocess_delayed_synapses()
        self.gen_connectome()
        # breakpoint()
        self.axons, self.connections = self.__format_input(
            copy.deepcopy(axons), copy.deepcopy(connections)
        )

        if self.target == "CRI":
            logging.info("Initilizing to run on hardware")
            # The partition has to be applied BEFORE pad_models: padding is per
            # (core, model) to a multiple of 32 and cutoffs are per core, so
            # both are wrong if every neuron is still on the default core 0
            # when the padding runs.
            self.membership = membership
            self.n_cores = n_cores
            self.noc_plan = None
            if membership is not None and len(set(membership.values())) > 1:   # v13 multi-core: the NoC compiler
                pass   # v13 NOC64: 64-bit synapses, delays and plasticity are carried by the NoC compiler per core
                for key, core in membership.items():
                    obj = self.connectome.get_neuron_by_key(key)
                    if obj is None: raise KeyError("membership names %r, which is not in the network" % (key,))
                    obj.set_core(core)
                self.connectome.pad_models()
                import noc_compiler.hs_integration as _noc
                self.noc_plan = _noc.plan_from_connectome(self.connectome, simDump=self.simDump)   # v15: router size from the card
            else:
                if membership is not None:
                    self.connectome.apply_partition(membership)
                self.connectome.pad_models()
            formatedOutputs = self.connectome.get_outputs_idx()
            print("formatedOutputs:", formatedOutputs)
            self.CRI = network(
                self.connectome,
                formatedOutputs,
                simDump=simDump,
                coreOveride=coreID,
                syn_64bit=syn_64bit,
                syn_delay=syn_delay,
                membership=membership,
                n_cores=n_cores,
                plasticity=plasticity,
                noc_plan=self.noc_plan,
            )
            self.CRI.initalize_network()
            if self.noc_plan is not None: self.CRI.load_noc_routes(self.noc_plan)
            else: self._load_noc_routing()
        elif self.target == "simpleSim":
            formatedOutputs = self.connectome.get_outputs_idx()
            self.simpleSim = simple_sim(
                self.axons,
                self.connections,
                outputs=formatedOutputs
            )

    def set_perturbMag(self, perturbMag):
        if self.target == "simpleSim":
            self.simpleSim.set_perturbMag(perturbMag)
        elif self.target == "CRI":
            self.CRI.set_perturbMag(perturbMag)
        else:
            logging.error("invalid target")

    def checkHw(self):
        """
        Checks if the magic file exists to demark that we're running on a system with CRI hardware accessible.

        Returns
        -------
        bool
            True if the magic file exists, False otherwise.

        Examples
        --------
        >>> network = CRI_network(axons, connections, config, outputs)
        >>> network.checkHw()
        True
        """
        pathToFile = os.path.join(os.path.dirname(__file__), "magic.txt")
        return os.path.exists(pathToFile)

    @staticmethod
    def _hw_delay(syn, syn_64bit):
        """v15: a synapse (target, weight, delay[, rule]) whose third element is an int (not a bool) carries a HARDWARE delay
        of that many steps when syn_64bit=True (0..63, in the 64-bit synapse entry).  A bool (or any value with 32-bit
        synapses) keeps the old meaning: True = software-delayed by the neuron model's delay_value.  Returns the delay or None."""
        if not syn_64bit or len(syn) < 3 or isinstance(syn[2], bool) or not isinstance(syn[2], (int, np.integer)):
            return None
        return int(syn[2])

    def _check_hw_delays(self, axons, connections):
        for key, syns in list(axons.items()) + [(k, v[0]) for k, v in connections.items()]:
            for syn in syns:
                d = self._hw_delay(syn, self.syn_64bit)
                if d is not None and not 0 <= d <= 63:
                    raise ValueError("synapse %s -> %s: delay %d outside 0..63 steps" % (key, syn[0], d))

    def _preprocess_delayed_synapses(self):
        """Move delayed synapses into synthetic axons before connectome is built (the old software delay; hardware delays
        given as an int with syn_64bit=True stay synapses, see _hw_delay)."""
        for neuron_key in list(self.userConnections.keys()):
            synapse_list, model = self.userConnections[neuron_key][0], self.userConnections[neuron_key][1]
            delay_val = getattr(model, 'delay_value', 0)
            kept = []
            for syn in synapse_list:
                is_delayed = len(syn) == 3 and syn[2] and self._hw_delay(syn, self.syn_64bit) is None
                if is_delayed:
                    axon_key = "_DELAY_" + neuron_key + "_" + syn[0]
                    self.userAxons[axon_key] = [(syn[0], syn[1])]
                    self._delay_map.setdefault(neuron_key, []).append((axon_key, delay_val))
                else:
                    kept.append(syn)
            self.userConnections[neuron_key] = (kept, model)

    def gen_connectome(self):
        """
        Generates a connectome for the CRI network.

        Notes
        -----
        The function resets the count of neurons and creates a new connectome. It then adds neurons/axons and assigns synapses to them.

        Examples
        --------
        >>> network = CRI_network(axons, connections, config, outputs)
        >>> network.gen_connectome()
        """

        neuron.reset_count()  # reset static variables for neuron class
        self.connectome = connectome()

        # add axons to connectome
        for axonKey in self.userAxons:
            self.connectome.addNeuron(neuron(axonKey, "axon", axonType="Uaxon"))
        # add neurons to connectome
        for neuronKey in self.userConnections:
            neuron_model = self.userConnections[neuronKey][modelIdx]
            self.connectome.addNeuron(
                neuron(
                    neuronKey,
                    "neuron",
                    output=neuronKey in self.outputs,
                    neuronModel=neuron_model,
                )
            )
        # print("added neurons to connectome")

        # assign synapses to neurons in connectome
        for axonKey in self.userAxons:
            synapses = self.userAxons[axonKey]
            for axonSynapse in synapses:
                weight = axonSynapse[1]
                hwd = self._hw_delay(axonSynapse, self.syn_64bit)   # v15: hardware delay
                delayed = (axonSynapse[2] if len(axonSynapse) >= 3 else False) if hwd is None else False
                rule = axonSynapse[3] if len(axonSynapse) == 4 else 0     # plasticity rule slot
                postsynapticNeuron = self.connectome.connectomeDict[axonSynapse[0]]
                self.connectome.connectomeDict[axonKey].addSynapse(
                    postsynapticNeuron, weight, delayed=delayed, rule=rule, delay=hwd
                )
        # print("added axon synpases")
        for neuronKey in self.userConnections:
            # breakpoint()
            synapses = self.userConnections[neuronKey][synapseIdx]
            # breakpoint()
            for neuronSynapse in synapses:
                weight = neuronSynapse[1]
                hwd = self._hw_delay(neuronSynapse, self.syn_64bit)   # v15: hardware delay
                delayed = (neuronSynapse[2] if len(neuronSynapse) >= 3 else False) if hwd is None else False
                rule = neuronSynapse[3] if len(neuronSynapse) == 4 else 0     # plasticity rule slot
                postsynapticNeuron = self.connectome.connectomeDict[neuronSynapse[0]]
                self.connectome.connectomeDict[neuronKey].addSynapse(
                    postsynapticNeuron, weight, delayed=delayed, rule=rule, delay=hwd
                )
        # print("added neuron synapses")

        # print("generated Connectome")

    def __format_input(self, axons, connections):
        """
        Formats the input axons and connections.

        Parameters
        ----------
        axons : dict
            A dictionary containing axon data.
        connections : dict
            A dictionary containing connection data.

        Returns
        -------
        tuple
            A tuple containing two dictionaries for formatted axons and connections.

        Raises
        ------
        Exception
            If Axon and Connection Keys are not mutually exclusive.

        Examples
        --------
        >>> network = CRI_network(axons, connections, config, outputs)
        >>> axons = {'axon1': [('neuron1', 1), ('neuron2', 2)]}
        >>> connections = {'neuron1': [('axon1', 1)], 'neuron2': [('axon1', 2)]}
        >>> network.__format_input(axons, connections)
        """

        # breakpoint()
        axonKeys = axons.keys()
        connectionKeys = connections.keys()
        # ensure keys in axon and neuron dicts are mutually exclusive
        if set(axonKeys) & set(connectionKeys):
            raise Exception("Axon and Connection Keys must be mutually exclusive")

        axonIndexDict = {}
        # construct axon dictionary with ordinal numbers as keys
        for idx, symbol in enumerate(axonKeys):
            axonIndexDict[idx] = axons[symbol]
        connectionIndexDict = {}
        # construct connections dicitonary with ordinal numbers as keys
        for idx, symbol in enumerate(connectionKeys):
            connectionIndexDict[idx] = connections[symbol]

        # go through and change symbol based postsynaptic neuron values to corresponding index
        for idx in axonIndexDict:
            for listIdx in range(len(axonIndexDict[idx])):
                oldTuple = axonIndexDict[idx][listIdx]
                newTuple = (
                    self.connectome.get_neuron_by_key(oldTuple[0]).get_coreTypeIdx(),
                    oldTuple[1],
                )
                axonIndexDict[idx][listIdx] = newTuple

        for idx in connectionIndexDict:
            # breakpoint()
            for listIdx in range(len(connectionIndexDict[idx][0])):
                oldTuple = connectionIndexDict[idx][0][listIdx]
                newTuple = (
                    self.connectome.get_neuron_by_key(oldTuple[0]).get_coreTypeIdx(),
                    oldTuple[1],
                )
                connectionIndexDict[idx][0][listIdx] = newTuple
        # breakpoint()
        return axonIndexDict, connectionIndexDict

    # wrap with a function to accept list input/output
    def write_synapse(self, preKey, postKey, weight):
        """
        Writes a synapse to the connectome.

        Parameters
        ----------
        preKey : str
            A string representing the key of the presynaptic neuron.
        postKey : str
            A string representing the key of the postsynaptic neuron.
        weight : int
            An integer representing the weight of the synapse.

        Raises
        ------
        Exception
            If the target is not valid ("simpleSim" or "CRI").

        Examples
        --------
        >>> network = CRI_network(axons, connections, config, outputs)
        >>> network.write_synapse('axon1', 'neuron1', 1)
        """

        self.connectome.get_neuron_by_key(preKey).get_synapse(postKey).set_weight(
            weight
        )  # update synapse weight in the connectome
        # TODO: you must update the connectome!!!
        # convert user defined symbols to indicies
        preIndex = self.connectome.get_neuron_by_key(preKey).get_coreTypeIdx()
        synapseType = self.connectome.get_neuron_by_key(preKey).get_neuron_type()

        if synapseType == "axon":
            axonFlag = True
        else:
            axonFlag = False

        postIndex = self.connectome.get_neuron_by_key(postKey).get_coreTypeIdx()

        index = (
            self.connectome.get_neuron_by_key(preKey).get_synapse(postKey).get_index()
        )

        if self.target == "simpleSim":
            self.simpleSim.write_synapse(preIndex, postIndex, weight, axonFlag)
        elif self.target == "CRI":
            self.CRI.write_synapse(preIndex, index, weight, axonFlag)
        else:
            raise Exception("Invalid Target")

    # ---------------------------------------------------------------- v15: per-axon delays and in-place weight updates
    def _axon_places(self, key):
        """[(core, input index)] of an axon: every core its targets are on (multi-core), or its own core (one core)."""
        if getattr(self, "noc_plan", None) is not None:
            return list(self.noc_plan["input_map"].get(key, []))
        obj = self.connectome.get_neuron_by_key(key)
        return [(self.CRI.core_target.get(obj.get_core(), obj.get_core()), obj.get_coreTypeIdx())]

    def axon_rows(self):
        """{(core, row): [axon keys]}: the axons that share a delay row (16 consecutive inputs of one core)."""
        rows = {}
        for key in self.userAxons:
            for core, idx in self._axon_places(key):
                rows.setdefault((core, idx // 16), []).append(key)
        return rows

    def set_axon_delays(self, delays):
        """delays = {axon key: steps 0..63}: an input on that axon is applied that many steps later (CMD 14).  The hardware
        keeps one delay per row of 16 inputs, so every axon in a row must get the same delay; axons not named keep the delay
        they have (0 after loading).  A conflicting request is refused with nothing sent.  Returns {(core, row): delay}."""
        if self.target != "CRI":
            raise Exception("set_axon_delays needs target='CRI'")
        from hs_bridge.FPGA_Execution.fpga_controller import set_axon_delay, bitstream_features, FEAT_AXON_DELAY_TABLE
        cur = getattr(self, "_axon_delay", {})
        want = dict(cur); want.update({k: int(v) for k, v in delays.items()})
        for k, v in want.items():
            if k not in self.userAxons: raise KeyError("%r is not an axon of this network" % (k,))
            if not 0 <= v <= 63: raise ValueError("axon %s: delay %d outside 0..63" % (k, v))
        rows = self.axon_rows(); out = {}
        for (core, row), keys in rows.items():
            if not any(k in delays for k in keys): continue
            vals = {want.get(k, 0) for k in keys}
            if len(vals) > 1:
                raise ValueError("core %d input row %d holds axons %s, which would get different delays %s: the hardware keeps one "
                                 "delay per row of 16 inputs" % (core, row, sorted(keys), sorted(vals)))
            out[(core, row)] = vals.pop()
        if not self.simDump:
            for core in {c for c, _ in out}:
                if not bitstream_features(core) & FEAT_AXON_DELAY_TABLE:
                    raise RuntimeError("the bitstream on core %d has no axon delay table (CMD 14)" % core)
        for (core, row), d in sorted(out.items()):
            r = set_axon_delay(row, d, simDump=self.simDump, coreID=core)
            if self.simDump: self.CRI.cmdDump.extend(r)
        self._axon_delay = want
        return out

    def update_weights(self, changes):
        """changes = {(pre key, post key): new weight}: change synapse weights on the card in place, between steps, without
        reloading.  Multi-core networks: the plan is compiled again with the new weights (same placement and addresses; that
        is checked), every core's HBM image is encoded again, and only the HBM rows whose contents changed are rewritten
        (CMD 2).  Not with plasticity (the card owns those weights).  Returns {core: rows written}."""
        if self.target != "CRI":
            raise Exception("update_weights needs target='CRI'")
        for (pre, post), w in changes.items():
            obj = self.connectome.get_neuron_by_key(pre)
            if obj is None: raise KeyError("%r is not in the network" % (pre,))
            obj.get_synapse(post).set_weight(int(w))
        if getattr(self, "noc_plan", None) is None:
            for (pre, post), w in changes.items(): self.write_synapse(pre, post, w)
            return {self.CRI.primary_core: len(changes)}
        import noc_compiler.hs_integration as _noc
        new = _noc.plan_from_connectome(self.connectome, simDump=self.simDump, route_blocks=self.noc_plan.get("route_blocks"))
        for c in range(len(new["images"])):
            a, b = self.noc_plan["images"][c], new["images"][c]
            for f in ("neuron_idx", "spike_addrs", "host_map", "route", "host_axons", "num_inputs"):
                if a.get(f) != b.get(f): raise RuntimeError("update_weights: core %d's %s changed when compiled again" % (c, f))
        written = self.CRI.update_noc_weights(new)
        self.noc_plan = new
        return written

    # Update a list of synapses
    def write_listofSynapses(self, preKeys, postKeys, weights):
        """
        Writes a list of synapses to the connectome.

        Parameters
        ----------
        preKeys : list of str
            A list of strings representing the keys of the presynaptic neurons.
        postKeys : list of str
            A list of strings representing the keys of the postsynaptic neurons.
        weights : list of int
            A list of integers representing the weights of the synapses.

        Examples
        --------
        >>> network = CRI_network(axons, connections, config, outputs)
        >>> preKeys = ['axon1', 'axon2']
        >>> postKeys = ['neuron1', 'neuron2']
        >>> weights = [1, 2]
        >>> network.write_listofSynapses(preKeys, postKeys, weights)
        """
        for i in range(len(preKeys)):
            self.write_synapse(preKeys[i], postKeys[i], weights[i])

    def read_synapse(self, preKey, postKey):
        """
        Reads a synapse from the connectome.

        Parameters
        ----------
        preKey : str
            A string representing the key of the presynaptic neuron.
        postKey : str
            A string representing the key of the postsynaptic neuron.

        Returns
        -------
        int
            The weight of the synapse.

        Raises
        ------
        Exception
            If the target is not valid ("simpleSim" or "CRI").

        Examples
        --------
        >>> network = CRI_network(axons, connections, config, outputs)
        >>> network.read_synapse('axon1', 'neuron1')
        1
        """
        # convert user defined symbols to indicies
        preIndex = self.connectome.get_neuron_by_key(preKey).get_coreTypeIdx()
        synapseType = self.connectome.get_neuron_by_key(preKey).get_neuron_type()

        if synapseType == "axon":
            axonFlag = True
        else:
            axonFlag = False

        postIndex = self.connectome.get_neuron_by_key(postKey).get_coreTypeIdx()

        index = (
            self.connectome.get_neuron_by_key(preKey).get_synapse(postKey).get_index()
        )

        if self.target == "simpleSim":
            return self.simpleSim.read_synapse(preIndex, postIndex, axonFlag)
        elif self.target == "CRI":
            return self.CRI.read_synapse(preIndex, index, axonFlag)
        else:
            raise Exception("Invalid Target")

    def sim_flush(self, file):
        """
        Flushes the simulation results to a file.

        Parameters
        ----------
        file : str
            A string representing the file to which to flush the simulation results.

        Returns
        -------
        None

        Raises
        ------
        Exception
            If the target is not "CRI" or if the target is invalid.

        Examples
        --------
        >>> network = CRI_network(axons, connections, config, outputs)
        >>> network.sim_flush('results.txt')
        """
        if self.target == "simpleSim":
            raise Exception("sim_flush not available for simpleSim")
        elif self.target == "CRI":
            return self.CRI.sim_flush(file)
        else:
            raise Exception("Invalid Target")

    def read_membrane(self,neuronList):


        if self.target == "simpleSim":
            membranePotentials = self.simpleSim.get_membranePotentials()
            #get the indicies of the potentials we want by key
            #
            #Slice the membrane potential array
            #
            formated_neurons = [
                self.connectome.get_neuron_by_key(symbol).get_coreTypeIdx()
                for symbol in neuronList
            ]

            selectedPotentials = membranePotentials[formated_neurons]
            return selectedPotentials



        if self.target == "CRI":
            # Group the requested neurons by core: an index is only meaningful
            # alongside the core it belongs to, and each core is read
            # separately.
            byCore = {}
            for symbol in neuronList:
                neuronObj = self.connectome.get_neuron_by_key(symbol)
                byCore.setdefault(neuronObj.get_core(), []).append(
                    neuronObj.get_hbmIdx())
            formatedResults = []
            for core in sorted(byCore):
                results = self.CRI.readMP(byCore[core], core=core)
                #each membrane potential contains (membraneIdx, row, column, potential)
                formatedResults = formatedResults + [
                    (self.connectome.get_neuron_by_core_idx(core, element[0]).get_user_key(),
                     element[3]) for element in results]
            return formatedResults


    def _load_noc_routing(self):
        """Program each core's NoC routing table.

        Only meaningful once neurons live on more than one core: an unwritten
        entry resets to LOCAL, which is exactly right for a single-core
        network, so nothing is sent in that case.
        """
        if getattr(self, "membership", None) is None:
            return
        try:
            import noc_routing
        except ImportError:
            logging.warning(
                "neurons are partitioned across cores but noc_routing is not "
                "importable -- routing tables were NOT loaded, so spikes will "
                "not cross cores")
            return
        try:
            edges = []
            for preKey in self.userConnections:
                entry = self.userConnections[preKey]
                if not entry:
                    continue
                for syn in entry[synapseIdx]:
                    edges.append((preKey, syn[0]))
            tables = noc_routing.from_connectome(self.connectome, edges)
            bad = noc_routing.check_alignment(
                {k: n.get_core() for k, n in self.connectome.get_neurons().items()},
                core_index={k: n.get_coreTypeIdx()
                            for k, n in self.connectome.get_neurons().items()})
            if bad:
                logging.warning(
                    "%d routing block(s) span more than one core; those blocks "
                    "multicast to every core holding part of them", len(bad))
            sent = noc_routing.load_tables(tables, verbose=False)
            logging.info("NoC routing: %d entries loaded across %d cores",
                         sent, len(tables))
        except Exception as e:
            logging.error("NoC routing tables were NOT loaded (%s) -- the "
                          "network will run with every core isolated", e)

    def reward(self, R):
        """Plasticity: reward R (signed, Q8.8 weight units) to every core; eligibility rules apply it."""
        self.CRI.reward(R)

    def _spike_keys(self, spikeList):
        """Reported spikes (counter, per-core index, core) -> neuron keys.  An address that belongs to no neuron of this
        network is counted in self.unknown_spikes, logged, and left out; a nonzero count means the card reported
        something it should not have."""
        if getattr(self, "noc_plan", None) is not None:   # v13: global and secondary addresses fold into their neuron
            import noc_compiler.hs_integration as _noc
            def _unknown(core, addr):
                self.unknown_spikes = getattr(self, 'unknown_spikes', 0) + 1
                logging.warning('spike from core %d address %d belongs to no neuron of this network '
                                '(unknown spikes so far: %d)' % (core, addr, self.unknown_spikes))
            return _noc.spike_keys(self.noc_plan, spikeList, _unknown)
        keys = []
        cri = getattr(self, "CRI", None); p2c = {}   # v13 SPIKECORE: spike words carry the physical core; map it back
        for c, ph in (getattr(cri, "core_target", None) or {}).items(): p2c.setdefault(int(ph), int(c))
        if not p2c and getattr(cri, "coreOveride", None) is not None: p2c = {int(cri.coreOveride): 0}
        for spike in spikeList:
            core = spike[2] if len(spike) > 2 else 0
            core = p2c.get(int(core), core)   # v13 SPIKECORE: physical core -> connectome core
            n = self.connectome.get_neuron_by_core_idx(core, spike[1])
            if n is None:
                self.unknown_spikes = getattr(self, 'unknown_spikes', 0) + 1
                logging.warning('spike from core %d address %d belongs to no neuron of this network '
                                '(unknown spikes so far: %d)' % (core, spike[1], self.unknown_spikes))
                continue
            keys.append(n.get_user_key())
        return keys

    def _cont_spike_keys(self, spikeList):
        """run_cont spikes (step counter, index) -> (step counter, key); an unknown index is counted and logged as in
        _spike_keys."""
        out = []
        for spike in spikeList:
            n = self.connectome.get_neuron_by_idx(spike[1])
            if n is None:
                self.unknown_spikes = getattr(self, 'unknown_spikes', 0) + 1
                logging.warning('run_cont: spike at index %d belongs to no neuron of this network '
                                '(unknown spikes so far: %d)' % (spike[1], self.unknown_spikes))
                continue
            out.append((spike[0], n.get_user_key()))
        return out

    def step(self, inputs, target="simpleSim", membranePotential=False):
        """
        Runs a step of the simulation.

        Parameters
        ----------
        inputs : list
            A list of inputs for the simulation.
        target : str, optional
            A string representing the target for the simulation. Default is "simpleSim".
        membranePotential : bool, optional
            A boolean value indicating whether to return the membrane potential. Default is False.

        Returns
        -------
        list or tuple
            The simulation outputs or a tuple containing the simulation outputs and spike outputs.

        Raises
        ------
        Exception
            If the target is invalid.

        Examples
        --------
        >>> network = CRI_network(axons, connections, config, outputs)
        >>> network.step(['input1', 'input2'])
        """
        # breakpoint()
        # formated_inputs = [self.symbol2index[symbol][0] for symbol in inputs] #convert symbols to internal indicies
        new_q = []
        for axon_key, remaining in self._delay_queue:
            if remaining <= 0:
                inputs.append(axon_key)
            else:
                new_q.append((axon_key, remaining - 1))
        self._delay_queue = new_q
        # An axon index is per core, so inputs are grouped by the core that
        # owns the axon.  With one core this is a single-entry dict and the
        # order within it is the order the flat list had.
        formated_inputs = {}
        for symbol in inputs:
            axonObj = self.connectome.get_neuron_by_key(symbol)
            formated_inputs.setdefault(axonObj.get_core(), []).append(
                axonObj.get_coreTypeIdx())
        if getattr(self, "noc_plan", None) is not None:   # v13: an input feeds every core its targets are on
            formated_inputs = {}
            for symbol in inputs:
                for core, idx in self.noc_plan["input_map"][symbol]:
                    formated_inputs.setdefault(core, []).append(idx)
        if self.target != "CRI":
            formated_inputs = [i for core in sorted(formated_inputs)
                               for i in formated_inputs[core]]
        if self.target == "simpleSim":
            output, spikeOutput = self.simpleSim.step_run(formated_inputs)
            spikeOutput = [
                self.connectome.get_neuron_by_idx(spike).get_user_key()
                for spike in spikeOutput
            ]
            for sk in spikeOutput:
                if sk in self._delay_map:
                    for ak, dv in self._delay_map[sk]:
                        self._delay_queue.append((ak, max(0, dv - 1)))
            if membranePotential == True:
                output = [
                    (self.connectome.get_neuron_by_idx(idx).get_user_key(), potential)
                    for idx, potential in enumerate(output)
                ]
                return output, spikeOutput
            else:
                return spikeOutput

        elif self.target == "CRI":
            if self.simDump:
                return self.CRI.run_step(formated_inputs)
            else:
                if membranePotential == True:
                    output, spikeResult = self.CRI.run_step(
                        formated_inputs, membranePotential
                    )
                    # breakpoint()
                    spikeList = spikeResult[0]
                    # we currently ignore the run execution counter.  A spike is
                    # (counter, per-core index, core); the pair identifies the
                    # neuron, the index alone does not.
                    spikeList = self._spike_keys(spikeList)
                    for sk in spikeList:
                        if sk in self._delay_map:
                            for ak, dv in self._delay_map[sk]:
                                self._delay_queue.append((ak, max(0, dv - 1)))
                    numNeurons = len(self.connections)
                    # we currently only print the membrane potential, not the other contents of the spike packet
                    output = [
                        (self.connectome.get_neuron_by_hbmIdx(idx).get_user_key(), data[3])
                        for idx, data in enumerate(output)
                    ]  # because the number of neurons will always be a perfect multiple of 16 there will be extraneous neurons at the end so we slice the output array just to get the numNerons valid neurons, due to the way we construct networks the valid neurons will be first
                    return output, (spikeList, spikeResult[1], spikeResult[2])
                else:
                    # breakpoint()
                    spikeResult = self.CRI.run_step(formated_inputs, membranePotential)
                    # breakpoint()
                    spikeList = spikeResult[0]
                    spikeList = self._spike_keys(spikeList)
                    for sk in spikeList:
                        if sk in self._delay_map:
                            for ak, dv in self._delay_map[sk]:
                                self._delay_queue.append((ak, max(0, dv - 1)))
                    return (spikeList, spikeResult[1], spikeResult[2])
        else:
            raise Exception("Invalid Target")

    def _cri_inputs(self, inputs):
        """One step's input keys -> {core: [axon index]}, exactly as step() builds them for the CRI target."""
        out = {}
        if getattr(self, "noc_plan", None) is not None:
            for symbol in inputs:
                for core, idx in self.noc_plan["input_map"][symbol]:
                    out.setdefault(core, []).append(idx)
            return out
        for symbol in inputs:
            axonObj = self.connectome.get_neuron_by_key(symbol)
            out.setdefault(axonObj.get_core(), []).append(axonObj.get_coreTypeIdx())
        return out

    def run_continuous(self, inputs, chunk=None):
        """v15: run len(inputs) steps with the cores executing continuously (CMD 7 on every core), the host reading while they
        run.  inputs: one list of axon keys per step, as step() takes them.  Returns (spikes, latency, hbmAcc): spikes[t] =
        the output keys that spiked in step t (what step() returns for that step), latency and hbmAcc one value per chunk.
        chunk: steps per chunk (default: as many as fit in every core's receive FIFO; see hs_bridge network.run_continuous).
        The results equal len(inputs) calls of step(); on simpleSim it is exactly that.  Software-delayed synapses
        (delayed=True without 64-bit synapses) are re-injected by the host between steps, which a continuous run cannot
        do: such a network is refused (64-bit synapses with delay=<steps> are delayed in the hardware and run here)."""
        if self.target != "CRI":
            out = [self.step(list(x), target=self.target) for x in inputs]
            return out, None, None
        if self._delay_map or self._delay_queue:
            raise RuntimeError("run_continuous: this network has software-delayed synapses (delayed=True), which the host "
                               "re-injects between steps; use step(), or 64-bit synapses with delay=<steps> (hardware delays)")
        res = self.CRI.run_continuous([self._cri_inputs(list(x)) for x in inputs], chunk)
        if self.simDump or res is None: return None
        spikes, lat, hbm = res
        per = [[] for _ in inputs]
        for sp in spikes: per[sp[0]].append(sp)
        return [self._spike_keys(p) for p in per], lat, hbm

    def run_cont(self, inputs):
        """
        Runs a continuous simulation.

        Parameters
        ----------
        inputs : list of list
            A list of lists of inputs for the simulation.

        Returns
        -------
        tuple
            A tuple containing the spike list, a boolean indicating whether a break occurred, and the execution counter.

        Raises
        ------
        Exception
            If the simulation dump flag is False and an error occurs during the conversion of neuron indices to user keys.

        Examples
        --------
        >>> network = CRI_network(axons, connections, config, outputs)
        >>> network.run_cont([['input1', 'input2'], ['input3', 'input4']])
        """
        # formated_inputs = [self.symbol2index[symbol][0] for symbol in inputs] #convert symbols to internal indicies
        formated_inputs = []
        for curInputs in inputs:
            formated_inputs.append(
                [
                    self.connectome.get_neuron_by_key(symbol).get_coreTypeIdx()
                    for symbol in curInputs
                ]
            )  # convert symbols to internal indicies

        result = self.CRI.run_cont(formated_inputs)
        spikeList = result[0]
        # breakpoint()
        if self.simDump == False:
            spikeList = self._cont_spike_keys(spikeList)
            return (spikeList, result[1], result[2])
        
