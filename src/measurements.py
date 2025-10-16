"""
This file contains an implementation of a data loader for
the measurement data used from doi: 10.1109/JCS64661.2025.10880629

The data directory should contain files named in the format:
"Round_<round_idx>_AP_<ap_idx>_RF_<rf_idx>_Sec_<sec_idx>.mat"
where <round_idx>, <ap_idx>, <rf_idx>, and <sec_idx> are integers.
The <round_idx> is the round index, <ap_idx> is the access point index,
<rf_idx> is the RF index, and <sec_idx> is the second index.

Each file must be loadable with scipy.io.loadmat
and must contain a field named 'cirs' with the shape (512, 1000) each.
"""

import numpy as np
from scipy.io import loadmat as scipy_io_loadmat

from os import listdir as os_listdir
from os.path import join as os_path_join
from functools import reduce as functools_reduce
from functools import partial as functools_partial
from itertools import product as itertools_product
from multiprocessing import Pool as multiprocessing_Pool


def load(
    data_dirpath: str,
    round_idx: int
) -> np.ndarray:
    """Load the measurements round from the given data directory.
    Args:
        data_dirpath (str): The path to the directory containing the files.
        round (int): The round index.
    Returns:
        cirs_truth (np.ndarray):
            The channel impulse responses.
            Shape: (num_aps, num_rfs, num_secs, 512, 1000)
    Note:
        - The measurements filenames are expected to be in the format:
            "Round_<round_idx>_AP_<ap_idx>_RF_<rf_idx>_Sec_<sec_idx>.mat"
    """

    # Get the rounds, aps, rfs, secs from the filenames
    aps = set()
    rfs = set()
    secs = {}
    for filename in os_listdir(data_dirpath):
        if not filename.endswith(".mat") and not filename.startswith("Round_"):
            continue
        s = filename[6:-4].split("_")
        if len(s) != 7:
            continue
        if int(s[0]) != round_idx:
            continue
        ap_idx, rf_idx, sec_idx = map(int, (s[2], s[4], s[6]))
        aps.add(ap_idx)
        rfs.add(rf_idx)
        secs[(ap_idx, rf_idx)] = secs.get((ap_idx, rf_idx), set())
        secs[(ap_idx, rf_idx)].add(sec_idx)
    # Inner join of all available seconds
    secs = sorted(functools_reduce(
        set.intersection,
        (s for s in secs.values())
    ))

    # Get num_aps, num_rfs, num_seconds
    num_aps = len(aps)
    num_rfs = len(rfs)
    num_secs = len(secs)

    # Load the measurements
    with multiprocessing_Pool() as pool:
        func = functools_partial(
            load_and_store,
            data_dirpath=data_dirpath,
            round_idx=round_idx
        )
        results = pool.map(
            func,
            itertools_product(aps, rfs, secs)
        )
    cirs = np.empty(
        (num_aps, num_rfs, num_secs, 512, 1000),
        dtype=np.complex128
    )
    for j, k, l, cir in results:
        cirs[j, k, l, :] = cir

    return cirs


def load_and_store(args, data_dirpath, round_idx):
    ap, rf, sec = args
    filepath = os_path_join(
        data_dirpath,
        f"Round_{round_idx}_AP_{ap}_RF_{rf}_Sec_{sec}.mat"
    )
    cir = scipy_io_loadmat(filepath)['cirs']
    assert cir.shape == (512, 1000)
    return ap-1, rf, sec-1, cir
