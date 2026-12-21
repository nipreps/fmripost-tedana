"""The weights tedana combines echoes with.

Ported from ``tedana/combine.py`` on tedana's main branch
(ME-ICA/tedana@1a95485f396d3e47ce214f99e5c6bf7a3d64bcda, LGPL-2.1), where
:func:`~tedana.combine.make_optcom` can return its weights (``return_weights``) and
tedana writes them (``desc-optcomWeights_statmap.nii.gz``).

TEMPORARY: no release of tedana has them yet (the latest is 26.1.0). Once one does and is
required here, use the file tedana writes, and remove this module.
"""

from __future__ import annotations

import numpy as np


def _t2s_weights(tes, ft2s):
    """Compute T2*-based combination weights, normalized to sum to one across echoes.

    As ``tedana.combine._t2s_weights``, for voxel-wise T2* estimates only.

    Parameters
    ----------
    tes : (1 x E) array_like
        Echo times in seconds.
    ft2s : (Mb x 1) array_like
        Voxel-wise estimates of T2*, in seconds.

    Returns
    -------
    weights : (Mb x E) :obj:`numpy.ndarray`
        Combination weights, which sum to one across echoes in each sample.
    """
    alpha = tes * np.exp(-tes / ft2s)
    alpha_sum = alpha.sum(axis=1, keepdims=True)
    if np.any(alpha_sum == 0):
        raise ZeroDivisionError("Weights sum to zero, can't be normalized")

    return alpha / alpha_sum


def optcom_weights(tes, adaptive_mask, t2s):
    """Compute the weights of tedana's optimal combination.

    These are the weights ``tedana.combine.make_optcom`` returns with
    ``combmode='t2s'`` and ``return_weights=True``, which don't depend on the data.

    Parameters
    ----------
    tes : (E,) array_like
        Echo times in seconds.
    adaptive_mask : (Mb,) :obj:`numpy.ndarray`
        The number of echoes with good signal in each voxel.
    t2s : (Mb,) :obj:`numpy.ndarray`
        Voxel-wise estimates of T2*, in seconds.

    Returns
    -------
    weights : (Mb x E) :obj:`numpy.ndarray`
        The weights used to combine the echoes. In each sample, they sum to one across
        the echoes used for that sample and are zero for the echoes that are not used.
        They are zero in every echo for samples outside the adaptive mask.

    Examples
    --------
    >>> weights = optcom_weights(
    ...     [0.015, 0.039, 0.063],
    ...     np.array([3, 2, 1, 0]),
    ...     np.array([0.03, 0.03, 0.03, 0.03]),
    ... )
    >>> np.round(weights, 3)
    array([[0.332, 0.387, 0.281],
           [0.461, 0.539, 0.   ],
           [0.461, 0.539, 0.   ],
           [0.   , 0.   , 0.   ]])

    """
    echos_to_run = np.unique(adaptive_mask)
    # When there is one good echo, use two
    if 1 in echos_to_run:
        echos_to_run = np.sort(np.unique(np.append(echos_to_run, 2)))

    echos_to_run = echos_to_run[echos_to_run >= 2]

    tes = np.array(tes)[np.newaxis, ...]  # (1 x E) array_like
    weights = np.zeros((adaptive_mask.shape[0], tes.shape[1]))
    for echo_num in echos_to_run:
        if echo_num == 2:
            # Use the first two echoes for cases where there are
            # either one or two good echoes
            voxel_idx = np.where(np.logical_and(adaptive_mask > 0, adaptive_mask <= echo_num))[0]
        else:
            voxel_idx = np.where(adaptive_mask == echo_num)[0]

        weights[voxel_idx, :echo_num] = _t2s_weights(
            tes[:, :echo_num],
            t2s[voxel_idx, np.newaxis],
        )

    return weights
