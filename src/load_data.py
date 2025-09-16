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

from typing import Tuple, Dict
from os import listdir as os_listdir
from os.path import join as os_path_join
from functools import reduce as functools_reduce
from functools import partial as functools_partial
from itertools import product as itertools_product
from multiprocessing import Pool as multiprocessing_Pool


def load_measurements(
    data_dirpath: str,
    load_only_round: int | None = None
    ) -> Tuple[
        np.ndarray,
        Dict[int, int],
        Dict[int, int],
        Dict[int, int],
        Dict[int, int]
        ]:
    """Load the measurements from the given data directory.
    Args:
        data_dirpath (str): The path to the directory containing the files.
    Returns:
        Tuple containing:
            - cirs_truth (np.ndarray): The channel impulse responses.
                Shape: (num_rounds, num_aps, num_rfs, num_secs, 512, 1000)
            - round_idx_map (dict): Mapping from round to array indices.
            - ap_idx_map (dict): Mapping from access point to array indices.
            - rf_idx_map (dict): Mapping from RF to array indices.
            - sec_idx_map (dict): Mapping from second to array indices.
    Note:
        - The measurements filenames are expected to be in the format:
            "Round_<round_idx>_AP_<ap_idx>_RF_<rf_idx>_Sec_<sec_idx>.mat"
        - In case of missing seconds for some rounds, aps, or rfs,
            inner join is performed on the available seconds.
            Example: round 1 has seconds 0, 1, 2, 3,
            round 2 has seconds 1, 2, 3, 4, then
            the available seconds for both rounds will be 1, 2, 3.
        - Example usage of the maps:
            ```python
            round_idx = 1
            ap_idx = 2
            rf_idx = 0
            sec_idx = 3
            array_idx = (
                round_idx_map[round_idx],
                ap_idx_map[ap_idx],
                rf_idx_map[rf_idx],
                sec_idx_map[sec_idx]
            )
            cfr = cfrs[array_idx]
            ```
    """

    # Get the rounds, aps, rfs, secs from the filenames
    rounds = set()
    aps = set()
    rfs = set()
    secs = {}
    for filename in os_listdir(data_dirpath):
        if not filename.endswith(".mat") and not filename.startswith("Round_"):
            continue
        s = filename[6:-4].split("_")
        if len(s) != 7:
            continue
        round_idx, ap_idx, rf_idx, sec_idx = map(
            int,
            (s[0], s[2], s[4], s[6])
        )
        if load_only_round is not None and round_idx != load_only_round:
            continue
        rounds.add(round_idx)
        aps.add(ap_idx)
        rfs.add(rf_idx)
        secs[(round_idx, ap_idx, rf_idx)] = secs.get(
            (round_idx, ap_idx, rf_idx), set())
        secs[(round_idx, ap_idx, rf_idx)].add(sec_idx)
    rounds = sorted(rounds)
    aps = sorted(aps)
    rfs = sorted(rfs)
    # Inner join of all available seconds
    secs = sorted(functools_reduce(
        set.intersection,
        (s for s in secs.values())
    ))

    # Get num_rounds, num_aps, num_rfs, num_seconds
    num_rounds = len(rounds)
    num_aps = len(aps)
    num_rfs = len(rfs)
    num_secs = len(secs)

    # Make indexes maps for rounds, aps, rfs, secs
    round_idx_map = {r: i for i, r in enumerate(rounds)}
    ap_idx_map = {ap: i for i, ap in enumerate(aps)}
    rf_idx_map = {rf: i for i, rf in enumerate(rfs)}
    sec_idx_map = {sec: i for i, sec in enumerate(secs)}

    # Load the measurements
    with multiprocessing_Pool() as pool:
        func = functools_partial(
            load_and_store,
            data_dirpath=data_dirpath,
            round_idx_map=round_idx_map,
            ap_idx_map=ap_idx_map,
            rf_idx_map=rf_idx_map,
            sec_idx_map=sec_idx_map
        )
        results = pool.map(
            func,
            itertools_product(rounds, aps, rfs, secs)
        )
    cirs = np.empty(
        (num_rounds, num_aps, num_rfs, num_secs, 512, 1000),
        dtype=np.complex128
    )
    for i, j, k, l, cir in results:
        cirs[i, j, k, l, :] = cir

    # cirs = np.empty(
    #     (num_rounds, num_aps, num_rfs, num_secs, 512, 1000),
    #     dtype=np.complex128
    # )
    # for r, ap, rf, sec in itertools_product(rounds, aps, rfs, secs):
    #     filename = f"Round_{r}_AP_{ap}_RF_{rf}_Sec_{sec}.mat"
    #     filepath = os_path_join(data_dirpath, filename)
    #     cir = scipy_io_loadmat(filepath)['cirs']
    #     assert cir.shape == (512, 1000)
    #     cirs[
    #         round_idx_map[r],
    #         ap_idx_map[ap],
    #         rf_idx_map[rf],
    #         sec_idx_map[sec],
    #         :
    #     ] = cir

    return cirs, round_idx_map, ap_idx_map, rf_idx_map, sec_idx_map


def load_and_store(
    args,
    data_dirpath, round_idx_map, ap_idx_map, rf_idx_map, sec_idx_map
):
    r, ap, rf, sec = args
    filepath = os_path_join(
        data_dirpath,
        f"Round_{r}_AP_{ap}_RF_{rf}_Sec_{sec}.mat"
    )
    cir = scipy_io_loadmat(filepath)['cirs']
    assert cir.shape == (512, 1000)
    return (
        round_idx_map[r],
        ap_idx_map[ap],
        rf_idx_map[rf],
        sec_idx_map[sec],
        cir
    )
