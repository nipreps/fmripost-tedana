"""Combine T2* maps across runs (``--combine-t2star``).

Each run's T2* map, fMRIPrep's or one estimated with tedana, is in the run's BOLD
reference. To combine the maps, each is resampled to a shared space
(``--t2star-space``), where the maps are averaged. The combined map is then resampled back
to each run's BOLD reference, and given to tedana instead of the run's own.

The planning of the shared space follows fMRIPost-rapidtide's ``--combine-delays``.

.. autofunction:: parse_t2star_space
.. autofunction:: plan_t2star_groups
.. autofunction:: combine_t2star_maps

"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path

import numpy as np

#: The space the T2* maps are combined in when ``--t2star-space`` is not given
DEFAULT_T2STAR_SPACE = 'anat'

#: BOLD references shared by several runs, which fMRIPrep writes with
#: ``--bold-coreg-level session`` or ``subject``
SHARED_BOLD_REFERENCES = ('session', 'subject')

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

    The value is written as for ``--output-spaces``, but names exactly one volumetric
    space. Besides templates (with an optional resolution and cohort) and the
    anatomical reference (``T1w``/``anat``), the BOLD references fMRIPrep shares
    across runs (``session`` and ``subject``) are accepted. The BOLD reference of
    a single run (``func``, ``run``, ``boldref``, ...) is not, since each run has its own.

    Examples
    --------
    >>> parse_t2star_space('session')
    ('session', {})
    >>> parse_t2star_space('T1w')
    ('T1w', {})
    >>> parse_t2star_space('MNI152NLin6Asym:res-2')
    ('MNI152NLin6Asym', {'res': '2'})

    """
    from fmripost.utils.planning import FUNC_SPACES
    from niworkflows.utils.spaces import Reference

    value = value.strip()
    name, _, specs = value.partition(':')
    if name in SHARED_BOLD_REFERENCES:
        if specs:
            raise ValueError(
                f'--t2star-space {value}: the {name} BOLD reference takes no specifiers; '
                'the T2* maps are combined at the resolution of the BOLD series.'
            )

        return name, {}

    if name in FUNC_SPACES:
        raise ValueError(
            f'--t2star-space {value}: each run has its own BOLD reference, so T2* maps '
            'cannot be combined in it. Use session, subject, T1w, or a template.'
        )

    try:
        references = Reference.from_string(value)
    except (ValueError, TypeError) as err:
        raise ValueError(f'--t2star-space {value}: {err}') from err

    if len(references) != 1:
        raise ValueError(
            f'--t2star-space {value}: name one space and resolution, not {len(references)}.'
        )

    reference = references[0]
    if reference.dim != 3:
        raise ValueError(f'--t2star-space {value}: only volumetric spaces are supported.')

    return reference.space, dict(reference.spec)


def t2star_space_kind(space: str, spec: dict | None = None) -> str:
    """Classify a T2* space as ``session``, ``subject``, ``anat`` or ``template``.

    Examples
    --------
    >>> t2star_space_kind('session')
    'session'
    >>> t2star_space_kind('T1w')
    'anat'
    >>> t2star_space_kind('MNI152NLin6Asym', {'res': '2'})
    'template'

    """
    from fmripost.utils.planning import space_kind

    if space in SHARED_BOLD_REFERENCES:
        return space

    return space_kind(space, spec)


def t2star_references() -> list[tuple[str, dict]]:
    """Return the template the T2* maps are combined in, as a reference to collect.

    The transforms to and from a template T2* space must be collected for each run,
    whether or not the template is an output space. Other T2* spaces need nothing
    beyond what is always collected.
    """
    from fmripost_tedana import config

    if not config.workflow.combine_t2star:
        return []

    space, spec = parse_t2star_space(config.workflow.t2star_space or DEFAULT_T2STAR_SPACE)
    if t2star_space_kind(space, spec) != 'template':
        return []

    return [(space, spec)]


def t2star_space_entities(space: str, spec: dict | None = None) -> dict:
    """Return the BIDS entities of outputs in a T2* space.

    Examples
    --------
    >>> t2star_space_entities('session')
    {'space': 'session'}
    >>> t2star_space_entities('anat')
    {'space': 'T1w'}
    >>> t2star_space_entities('MNI152NLin6Asym', {'res': '2'})
    {'space': 'MNI152NLin6Asym', 'res': '2'}

    """
    from fmripost.utils.planning import output_entities

    if space in SHARED_BOLD_REFERENCES:
        return {'space': space}

    return output_entities(space, spec)


@dataclasses.dataclass(frozen=True)
class T2StarTransforms:
    """How one run's map is resampled to the T2* space and back."""

    #: Transforms from the run's BOLD reference to the T2* space, in order
    to_space: tuple[str, ...]
    #: Whether to invert each transform of ``to_space``
    to_space_inverse: tuple[bool, ...]
    #: Transforms from the T2* space to the run's BOLD reference, in order
    from_space: tuple[str, ...]
    #: Whether to invert each transform of ``from_space``
    from_space_inverse: tuple[bool, ...]


@dataclasses.dataclass(frozen=True)
class T2StarGroup:
    """Runs whose T2* maps are combined together, and the grid they are combined on.

    A run with no other run to combine with is alone in its group, without a grid.
    """

    #: What the runs share (a BOLD or anatomical reference file, or the subject)
    key: str
    #: The runs, in the order they were given
    runs: tuple
    #: Each run's transforms (see :class:`T2StarTransforms`), in the order of ``runs``
    transforms: tuple[T2StarTransforms, ...] = ()
    #: The grid of the T2* space (see :class:`~.resampling.TargetGrid`)
    grid: object = None
    #: The BOLD reference that sets the resolution of a ``keep_native`` grid
    moving_image: str = ''


def _chain_level(coreg_chain: Sequence[str]) -> str:
    """Return the level fMRIPrep coregistered a run at, from its transform chain.

    Examples
    --------
    >>> _chain_level(('sub-01_from-run_to-session_mode-image_desc-coreg_xfm.txt',
    ...               'sub-01_from-session_to-T1w_mode-image_xfm.txt'))
    'session'
    >>> _chain_level(('sub-01_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt',))
    'run'

    """
    first = Path(coreg_chain[0]).name
    for level in SHARED_BOLD_REFERENCES:
        if f'_to-{level}_' in first:
            return level

    return 'run'


def t2star_transforms(run_inputs, space: str, spec: dict | None = None) -> T2StarTransforms:
    """Return the transforms between a run's BOLD reference and a T2* space.

    The anatomical reference and templates are reached from where the run's
    coregistration ends through a chain of fMRIPrep's anatomical transforms, and
    TemplateFlow's template-to-template transforms when fMRIPrep's alone don't reach
    the template (see :func:`fmripost.utils.planning.find_anat_chain`). The chain back
    is searched on its own, so fMRIPrep's transforms from a template are used where it
    wrote them, rather than inverting nonlinear transforms.

    Raises
    ------
    ValueError
        If fMRIPrep did not write what the T2* space needs for this run, e.g. a
        session BOLD reference when it coregistered the run on its own, or no chain of
        transforms reaches the T2* space.

    """
    from fmripost.utils.collect import template_key
    from fmripost.utils.planning import find_anat_chain

    name = Path(run_inputs.bold_file).name
    chain = tuple(run_inputs.coreg_chain or ())
    if not chain:
        raise ValueError(f'Cannot combine the T2* map of {name}: no coregistration transforms.')

    if not run_inputs.boldrefs.get('run'):
        raise ValueError(f'Cannot combine the T2* map of {name}: no BOLD reference.')

    kind = t2star_space_kind(space, spec)
    if kind in SHARED_BOLD_REFERENCES:
        level = _chain_level(chain)
        if level != kind or not run_inputs.boldrefs.get(kind):
            raise ValueError(
                f'Cannot combine the T2* map of {name} in the {kind} BOLD reference: '
                f'fMRIPrep coregistered the run at the {level} level. '
                f'The {kind} reference exists only with `--bold-coreg-level {kind}`.'
            )

        # Only the run-to-session (or subject) transform
        return T2StarTransforms(
            to_space=chain[:1],
            to_space_inverse=(False,),
            from_space=chain[:1],
            from_space_inverse=(True,),
        )

    # The space the chain reaches, named as fMRIPost's planner names it
    if kind == 'template':
        target = template_key(space, dict(spec or {}))
    else:
        target = 'T1w' if space == 'T1w' else run_inputs.anat_ref

    try:
        if target is None:
            raise ValueError('fMRIPrep wrote no anatomical reference')

        forward, forward_inverse = find_anat_chain(run_inputs, target)
        backward, backward_inverse = _chain_back(run_inputs, target)
    except (ValueError, FileNotFoundError) as err:
        raise ValueError(
            f'Cannot combine the T2* map of {name} in {target or space}: '
            f'missing transform chain ({err}).'
        ) from err

    return T2StarTransforms(
        to_space=(*chain, *forward),
        to_space_inverse=(False,) * len(chain) + tuple(forward_inverse),
        from_space=(*backward, *reversed(chain)),
        from_space_inverse=tuple(backward_inverse) + (True,) * len(chain),
    )


def _chain_back(run_inputs, source: str) -> tuple[tuple[str, ...], tuple[bool, ...]]:
    """Find the transforms from ``source`` to where the run's coregistration ends.

    Inputs without fMRIPrep's anatomical transforms (``anat_xfms``), such as those
    built by hand, use the direct template-to-anatomical transform in ``std2anat``.
    """
    from fmripost.utils.planning import find_anat_chain

    if run_inputs.anat_xfms:
        return find_anat_chain(run_inputs, run_inputs.coreg_target, source=source)

    if source in run_inputs.std2anat:
        return (run_inputs.std2anat[source],), (False,)

    if source in ('anat', 'T1w', 'T2w'):
        return (), ()

    raise ValueError(f'no transform from {source} to the anatomical reference')


def t2star_group_key(run_inputs, space: str, spec: dict | None = None) -> str:
    """Return what a run shares with the runs its T2* map is combined with.

    - ``session``/``subject``: the shared BOLD reference.
    - ``T1w``/``anat``: the anatomical reference, so runs whose sessions have their
      own anatomical reference are combined per session.
    - Templates: the subject, since every run can be resampled to the template.
    """
    kind = t2star_space_kind(space, spec)
    if kind in SHARED_BOLD_REFERENCES:
        return str(run_inputs.boldrefs[kind])

    if kind == 'anat':
        reference = run_inputs.anat.get('t1w_preproc')
        if space == 'anat':
            reference = reference or run_inputs.anat.get('t2w_preproc')

        if not reference:
            raise ValueError(
                f'Cannot combine the T2* map of {Path(run_inputs.bold_file).name} in '
                f'{space}: fMRIPrep wrote no anatomical reference.'
            )

        return str(reference)

    return f'sub-{run_inputs.entities["subject"]}'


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


def t2star_grid(run_inputs, space: str, spec: dict | None = None):
    """Return the grid the T2* maps are combined on.

    The shared BOLD references and the anatomical reference are sampled at the
    resolution of the BOLD series (as fMRIPrep's ``T1w`` outputs), and templates as
    for ``--output-spaces``.
    """
    from fmripost.utils.planning import SpacePlan
    from fmripost.workflows.resampling import TargetGrid, get_target_grid

    kind = t2star_space_kind(space, spec)
    if kind in SHARED_BOLD_REFERENCES:
        return TargetGrid(fixed_image=str(run_inputs.boldrefs[kind]), keep_native=True)

    plan = SpacePlan(space=space, spec=dict(spec or {}), action='generate', kind=kind)
    return get_target_grid(plan, run_inputs)


def _may_be_combined(run, runs: Sequence, space: str) -> bool:
    """Return whether any other run could be combined with a run in the T2* space.

    Runs of other sessions never share a session's BOLD reference. The runs that share an
    anatomical reference are not known when one of them has none, so any may.
    """
    session = run.run_inputs.entities.get('session')
    return any(
        other.acquisition == run.acquisition
        and (space != 'session' or other.run_inputs.entities.get('session') == session)
        for other in runs
        if other.bold_file != run.bold_file
    )


def plan_t2star_groups(runs: Sequence, space: str, spec: dict | None = None) -> list[T2StarGroup]:
    """Group runs whose T2* maps are combined together.

    Runs are combined when they share the T2* space (see :func:`t2star_group_key`) and
    their acquisitions are alike (see :func:`acquisition_key`).
    A run that no other run could be combined with is alone in its group, even if it
    misses what the T2* space needs, as it is not resampled.

    Parameters
    ----------
    runs
        The runs' setups (:class:`~fmripost_tedana.workflows.base.RunSetup`).
    space, spec
        The T2* space (see :func:`parse_t2star_space`).

    Raises
    ------
    ValueError
        If any run that could be combined misses what the T2* space needs (the message
        lists every such run), or if the outputs of two groups would have the same name.

    """
    grouped: dict[tuple, list] = {}
    transforms = {}
    failures = []
    for run in runs:
        try:
            # The transforms first: they check that the T2* space is defined
            transforms[run.bold_file] = t2star_transforms(run.run_inputs, space, spec)
            key = t2star_group_key(run.run_inputs, space, spec)
        except ValueError as err:
            if _may_be_combined(run, runs, space):
                failures.append(str(err))
                continue

            key = str(run.bold_file)

        grouped.setdefault((key, run.acquisition), []).append(run)

    if failures:
        raise ValueError('\n'.join(failures))

    names: dict[str, list] = {}
    groups = []
    for (key, _), members in grouped.items():
        if len(members) < 2:
            groups.append(T2StarGroup(key=key, runs=tuple(members)))
            continue

        first = members[0].run_inputs
        groups.append(
            T2StarGroup(
                key=key,
                runs=tuple(members),
                transforms=tuple(transforms[run.bold_file] for run in members),
                grid=t2star_grid(first, space, spec),
                moving_image=str(first.boldrefs['run']),
            )
        )
        name_source = group_name_source([run.name_source for run in members])
        names.setdefault(name_source, []).append(members)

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


def group_name_source(name_sources: Sequence[str]) -> str:
    """Return a name source for the outputs of a group of runs.

    The entities that all of the runs share are kept, other than the run index.

    Examples
    --------
    >>> group_name_source([
    ...     '/data/sub-01/ses-1/func/sub-01_ses-1_task-rest_run-1_bold.nii.gz',
    ...     '/data/sub-01/ses-1/func/sub-01_ses-1_task-rest_run-2_bold.nii.gz',
    ... ])
    '/data/sub-01/ses-1/func/sub-01_ses-1_task-rest_bold.nii.gz'
    >>> group_name_source([
    ...     '/data/sub-01/ses-1/func/sub-01_ses-1_task-rest_bold.nii.gz',
    ...     '/data/sub-01/ses-2/func/sub-01_ses-2_task-nback_bold.nii.gz',
    ... ])
    '/data/sub-01/func/sub-01_bold.nii.gz'

    """
    runs = [
        dict(part.split('-', 1) for part in Path(name_source).name.split('_') if '-' in part)
        for name_source in name_sources
    ]
    subjects = {run['sub'] for run in runs}
    if len(subjects) != 1:
        raise ValueError(f'Runs of more than one subject: {sorted(subjects)}')

    root = Path(name_sources[0]).parent
    # .../sub-<label>[/ses-<label>]/func
    while root.name and not root.name.startswith('sub-'):
        root = root.parent

    prefix = f'sub-{subjects.pop()}'
    for entity in GROUP_ENTITIES:
        values = {run.get(entity) for run in runs}
        value = values.pop()
        if values or not value:
            continue

        prefix += f'_{entity}-{value}'
        if entity == 'ses':
            root = root / f'ses-{value}'

    return (root / 'func' / f'{prefix}_bold.nii.gz').as_posix()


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


def run_labels(name_sources: Sequence[str]) -> list[str]:
    """Label each run by the entities that differ between the runs.

    Examples
    --------
    >>> run_labels(['sub-01_task-a_run-1_bold.nii.gz', 'sub-01_task-a_run-2_bold.nii.gz'])
    ['run-1', 'run-2']
    >>> run_labels(['sub-01_task-a_run-1_bold.nii.gz', 'sub-01_task-b_bold.nii.gz'])
    ['task-a_run-1', 'task-b']

    """
    runs = []
    for name_source in name_sources:
        name = Path(name_source).name
        runs.append([part for part in name.split('_') if '-' in part])

    shared = set.intersection(*(set(parts) for parts in runs))
    labels = ['_'.join(part for part in parts if part not in shared) for parts in runs]
    if len(set(labels)) < len(labels) or not all(labels):
        return ['_'.join(parts) for parts in runs]

    return labels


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
