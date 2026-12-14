"""
METIS 16-core partition of the small DVS model (no hardware needed: the connectome is built
through simpleSim).  Paths are hard-coded for crisdsc0.

Run: poetry run pytest tests/test_metis_partition.py -v -s
"""
import sys
sys.path.insert(0, '/home/prpandit/hs_api')
sys.path.insert(0, '/home/prpandit/hs_bridge')
sys.path.insert(0, '/home/prpandit/connectome_utils')

import pickle
from collections import Counter

from hs_api.api import CRI_network
from hs_bridge.partitioning_code.hierarchical_partition import partition as netPart

FIXTURE = '/home/prpandit/hs_api/tests/fixtures/DVS_model_small_config_shift=-17.pkl'
N_CORES = 16


def test_metis_partition_16_cores():
    with open(FIXTURE, 'rb') as f:
        cfg = pickle.load(f)  # dict with keys 'axons', 'connections', 'outputs'
    axons, connections, outputs = cfg['axons'], cfg['connections'], cfg['outputs']

    # Build connectome via simpleSim (no hardware needed)
    net = CRI_network(axons=axons, connections=connections, outputs=outputs, target="simpleSim")

    data = net.connectome.get_part_format()
    print(f"Network has {len(data)} neurons")
    assert len(data) == len(axons) + len(connections), "partition input must hold every axon and neuron"

    membership = netPart(data=data, n_clusters=N_CORES)
    counts = Counter(membership.values())
    print(f"Partition done: {len(counts)} cores used")
    print(f"Core distribution: {sorted(counts.items())}")

    # every axon/neuron is placed exactly once, on a valid core
    assert set(membership) == set(range(len(data))), "every entry of the partition input needs a core"
    assert set(counts) <= set(range(N_CORES)), "core ids outside 0-%d: %s" % (N_CORES - 1, sorted(counts))
    # 9,000+ entries over 16 cores: all cores used, and none far above the mean
    # (loose bound so METIS's own imbalance never trips it; catches a collapse onto a few cores)
    assert len(counts) == N_CORES, "only %d of %d cores used: %s" % (len(counts), N_CORES, sorted(counts.items()))
    mean = len(data) / N_CORES
    assert max(counts.values()) <= 1.2 * mean, "unbalanced partition: %s" % sorted(counts.items())
