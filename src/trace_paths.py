# flake8: noqa: E501

# provides trace_paths function

from typing import List

import numpy as np
import sionna.rt as srt


def trace_paths(
    scene: srt.Scene,
    tx_poss: np.ndarray,
    trace_paths_params: dict,
) -> List[srt.Paths]:
    """Trace paths for given transmitter positions in a scene.
    The scene must contain at least one transmitter, named "tx".
    """
    paths = []
    for tx_pos in tx_poss:
        scene._transmitters["tx"].position = tx_pos  # type: ignore[attr-defined]
        paths.append(scene.trace_paths(**trace_paths_params))
    return paths
