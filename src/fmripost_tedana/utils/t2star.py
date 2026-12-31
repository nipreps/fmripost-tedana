"""Combine T2* maps across runs (``--combine-t2star``).

Each run's T2* map, fMRIPrep's or one estimated with tedana, is in the run's BOLD
reference. To combine the maps, each is resampled to a shared space
(``--t2star-space``), where the maps are averaged. The combined map is then resampled back
to each run's BOLD reference, and given to tedana instead of the run's own.

The runs are grouped, and their resampling is planned, by :mod:`fmripost.utils.groups`.

.. autofunction:: parse_t2star_space
.. autofunction:: plan_t2star_groups
.. autofunction:: combine_t2star_maps

"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

#: The space the T2* maps are combined in when ``--t2star-space`` is not given
DEFAULT_T2STAR_SPACE = 'anat'

#: What the maps show, in error messages
QUANTITY = 'T2*'

#: Fraction of a voxel's interpolation weight that must come from valid voxels
#: for the voxel to count as valid after resampling
VALID_WEIGHT = 0.5

#: T2* (in seconds) of successful fits, exclusive. Where the fit fails, tedana writes
#: 0.5 s (for an infinite T2*) or at most 0.001 s (for a T2* that is not positive).
#: The limits leave room for rounding errors.
VALID_T2STAR = (0.0011, 0.4999)

#: Entities of a group of runs' outputs, when every run has the same value
GROUP_ENTITIES = ('ses', 'task', 'acq', 'ce', 'rec', 'dir')


def parse_t2star_space(value: str) -> tuple[str, dict]:
    """Parse ``--t2star-space`` into a ``(space, spec)`` pair.

    See :func:`fmripost.utils.groups.parse_shared_space`.

    Examples
    --------
    >>> parse_t2star_space('session')
    ('session', {})
    >>> parse_t2star_space('MNI152NLin6Asym:res-2')
    ('MNI152NLin6Asym', {'res': '2'})

    """
    from fmripost.utils.groups import parse_shared_space

    return parse_shared_space(value, option='--t2star-space', quantity=QUANTITY)


def t2star_references() -> list[tuple[str, dict]]:
    """Return the template the T2* maps are combined in, as a reference to collect.

    The transforms to and from a template T2* space must be collected for each run,
    whether or not the template is an output space. Other T2* spaces need nothing
    beyond what is always collected.
    """
    from fmripost.utils.groups import shared_space_kind

    from fmripost_tedana import config

    if not config.workflow.combine_t2star:
        return []

    space, spec = parse_t2star_space(config.workflow.t2star_space or DEFAULT_T2STAR_SPACE)
    if shared_space_kind(space, spec) != 'template':
        return []

    return [(space, spec)]


def acquisition_key(
    echo_times: Sequence[float],
    zooms: Sequence[float],
    readout_time: float | None = None,
) -> tuple:
    """Return what the acquisitions of runs must share for their T2* to be comparable.

    T2* depends on the voxel size (through the dephasing within each voxel), and its
    estimate on the echo times and the readout.

    Parameters
    ----------
    echo_times
        Echo times, in seconds.
    zooms
        Voxel sizes, in mm.
    readout_time
        Total readout time, in seconds, if it is known.

    Examples
    --------
    >>> acquisition_key([0.015, 0.03], [2.0, 2.0, 2.0001], 0.05)
    ((15.0, 30.0), (2.0, 2.0, 2.0), 50.0)
    >>> acquisition_key([0.015, 0.03], [2.0, 2.0, 2.0])
    ((15.0, 30.0), (2.0, 2.0, 2.0), None)

    """
    return (
        tuple(round(float(echo_time) * 1000, 1) for echo_time in echo_times),
        tuple(round(float(zoom), 2) for zoom in zooms),
        None if readout_time is None else round(float(readout_time) * 1000, 1),
    )


def plan_t2star_groups(runs: Sequence, space: str, spec: dict | None = None) -> list:
    """Group runs whose T2* maps are combined together.

    Runs are combined when they share the T2* space and their acquisitions are alike
    (see :func:`acquisition_key`).
    A run that no other run could be combined with is alone in its group, even if it
    misses what the T2* space needs, as it is not resampled.

    Parameters
    ----------
    runs
        The runs' setups (:class:`~fmripost_tedana.workflows.base.RunSetup`).
    space, spec
        The T2* space (see :func:`parse_t2star_space`).

    Returns
    -------
    list of :class:`~fmripost.utils.groups.RunGroup`

    Raises
    ------
    ValueError
        If any run that could be combined misses what the T2* space needs (the message
        lists every such run), or if the outputs of two groups would have the same name.

    """
    from fmripost.utils.groups import group_name_source, plan_run_groups

    groups = plan_run_groups(
        runs,
        space,
        spec,
        quantity=QUANTITY,
        extra_key=lambda run: run.acquisition,
        skip_lone_runs=True,
    )
    names: dict[str, list] = {}
    for group in groups:
        if len(group.runs) < 2:
            continue

        name_source = group_name_source([run.name_source for run in group.runs], GROUP_ENTITIES)
        names.setdefault(name_source, []).append(group.runs)

    for name_source, same_name in names.items():
        if len(same_name) > 1:
            described = '; '.join(
                ', '.join(Path(run.name_source).name for run in members) for members in same_name
            )
            raise ValueError(
                'Runs with different echo times, voxel sizes or readout times are combined '
                f'separately, but the combined T2* maps of these groups of runs would have '
                f'the same name ({Path(name_source).name}): {described}. Process them in '
                'separate output directories (e.g., with --task-id or --bids-filter-file).'
            )

    return groups


def valid_t2star(t2star: np.ndarray) -> np.ndarray:
    """Return where a T2* map, in seconds, holds the T2* of a successful fit.

    Examples
    --------
    >>> t2star = np.array([0.0, 0.001, 0.03, 0.5, np.nan, 2.0], dtype='float32')
    >>> valid_t2star(t2star).tolist()
    [False, False, True, False, False, False]

    """
    low, high = VALID_T2STAR
    return np.isfinite(t2star) & (t2star > low) & (t2star < high)


def _normalize(maps: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the T2* where the interpolation weight is large enough, NaN elsewhere.

    The T2* maps were multiplied by their valid masks before resampling, so dividing
    by the resampled masks averages only valid voxels.
    """
    valid = weights >= VALID_WEIGHT
    t2star = np.full(maps.shape, np.nan)
    t2star[valid] = maps[valid] / weights[valid]
    return t2star


def combine_t2star_maps(
    t2star_maps: np.ndarray,
    weights: np.ndarray,
    method: str,
    n_volumes: Sequence[int] | None = None,
    min_runs: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Average the T2* maps of several runs.

    Parameters
    ----------
    t2star_maps : (voxels, runs) array
        Each run's T2* map, multiplied by its valid mask before being resampled.
    weights : (voxels, runs) array
        Each run's valid mask, resampled as the T2* map.
    method : ``'mean'`` or ``'weighted-mean'``
        ``mean`` averages T2* over the runs that are valid in each voxel.
        ``weighted-mean`` weights each run by its number of volumes.
    n_volumes
        The number of volumes T2* was fit to in each run. Only used, and needed, by
        ``weighted-mean``.
    min_runs
        Number of runs a voxel must be valid in to be combined. Default: half of the
        runs, rounded up.

    Returns
    -------
    combined : (voxels,) array
        Combined T2*, in seconds; zero where too few runs are valid.
    mask : (voxels,) array of bool
        Voxels valid in at least ``min_runs`` runs.
    metadata : dict
        What the combination did, for the sidecar.

    """
    t2star_maps = np.asarray(t2star_maps, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if t2star_maps.shape != weights.shape or t2star_maps.ndim != 2:
        raise ValueError('t2star_maps and weights must be (voxels, runs) arrays of one shape.')

    n_runs = t2star_maps.shape[1]
    if n_runs < 2:
        raise ValueError('At least two T2* maps are needed to combine them.')

    if min_runs is None:
        min_runs = int(np.ceil(n_runs / 2))

    metadata = {
        'CombinationMethod': method,
        'NumberOfRuns': n_runs,
        'MinimumValidRuns': min_runs,
    }
    if method == 'mean':
        run_weights = np.ones(n_runs)
    elif method == 'weighted-mean':
        if n_volumes is None or len(n_volumes) != n_runs:
            raise ValueError("The 'weighted-mean' method needs the number of volumes of each run.")

        run_weights = np.asarray(n_volumes, dtype=float)
        if not (run_weights > 0).all():
            raise ValueError(f'Every run needs at least one volume: {list(n_volumes)}')

        metadata['RunWeights'] = (run_weights / run_weights.mean()).tolist()
    else:
        raise ValueError(f'Unknown method to combine T2* maps: {method}')

    t2star = _normalize(t2star_maps, weights)
    valid = ~np.isnan(t2star)
    mask = valid.sum(axis=1) >= min_runs
    combined = np.zeros(t2star.shape[0])
    combined[mask] = (np.nan_to_num(t2star[mask]) @ run_weights) / (valid[mask] @ run_weights)
    return combined, mask, metadata


def fill_t2star_map(
    combined: np.ndarray,
    weights: np.ndarray,
    run_t2star: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace a run's T2* with the combined T2*, where it is defined.

    Parameters
    ----------
    combined
        The combined T2* map, multiplied by its mask, resampled to the run's BOLD reference.
    weights
        The combined map's mask, resampled as the map.
    run_t2star
        The run's own T2* map, in seconds.

    Returns
    -------
    t2star
        The combined T2* where it is defined, and the run's own elsewhere.
    used
        Where the combined T2* was used.

    """
    combined_t2star = _normalize(combined, weights)
    used = ~np.isnan(combined_t2star)
    return np.where(used, combined_t2star, run_t2star), used


def t2star_agreement(t2star_maps: np.ndarray, weights: np.ndarray) -> dict:
    """Compare the T2* maps of each pair of runs, in the voxels valid in both.

    Parameters
    ----------
    t2star_maps, weights : (voxels, runs) array
        As in :func:`combine_t2star_maps`.

    Returns
    -------
    dict
        ``correlation``, the spatial correlation of each pair of maps, and
        ``difference``, the median absolute difference of their T2*, in seconds.
        The matrices are (runs, runs), and NaN where fewer than two voxels are valid in
        both runs (or a map is constant, for the correlation).

    """
    t2star = _normalize(t2star_maps, weights)
    n_runs = t2star.shape[1]
    agreement = {
        'correlation': np.full((n_runs, n_runs), np.nan),
        'difference': np.full((n_runs, n_runs), np.nan),
    }
    for i_run in range(n_runs):
        for j_run in range(i_run, n_runs):
            both = ~np.isnan(t2star[:, i_run]) & ~np.isnan(t2star[:, j_run])
            if both.sum() < 2:
                continue

            first, second = t2star[both, i_run], t2star[both, j_run]
            difference = np.median(np.abs(first - second))
            correlation = np.nan
            if first.std() > 0 and second.std() > 0:
                correlation = np.corrcoef(first, second)[0, 1]

            for index in ((i_run, j_run), (j_run, i_run)):
                agreement['difference'][index] = difference
                agreement['correlation'][index] = correlation

    return agreement


def t2star_spread(t2star_maps: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the spread of the runs' T2* in each voxel, and how many runs are valid.

    Parameters
    ----------
    t2star_maps, weights : (voxels, runs) array
        As in :func:`combine_t2star_maps`.

    Returns
    -------
    spread : (voxels,) array
        The standard deviation of the T2* of the valid runs, in seconds; NaN where
        fewer than two runs are valid.
    coverage : (voxels,) array
        The number of runs valid in each voxel.

    """
    t2star = _normalize(t2star_maps, weights)
    coverage = (~np.isnan(t2star)).sum(axis=1)
    spread = np.full(coverage.shape, np.nan)
    several = coverage >= 2
    spread[several] = np.nanstd(t2star[several], axis=1, ddof=1)
    return spread, coverage
