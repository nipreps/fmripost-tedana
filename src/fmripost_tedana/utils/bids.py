# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2024 The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""Utilities to handle BIDS inputs."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from bids.layout import BIDSLayout, Config, parse_file_entities
from bids.utils import listify
from niworkflows.utils.spaces import SpatialReferences

from fmripost_tedana.data import load as load_data

#: The entities that identify a BOLD run
RUN_ENTITIES = (
    'subject',
    'session',
    'task',
    'acquisition',
    'ceagent',
    'reconstruction',
    'direction',
    'run',
)


def drop_echo(bold_file: str | Path) -> str:
    """Return ``bold_file`` without its ``echo`` entity.

    fMRIPrep combines the echoes of a multi-echo run into one series, whose
    derivatives carry no ``echo`` entity. This name stands for the combined run.

    Examples
    --------
    >>> drop_echo('sub-01/func/sub-01_task-rest_echo-2_part-mag_bold.nii.gz')
    'sub-01/func/sub-01_task-rest_part-mag_bold.nii.gz'
    >>> drop_echo('sub-01/func/sub-01_task-rest_bold.nii.gz')
    'sub-01/func/sub-01_task-rest_bold.nii.gz'
    """
    path = Path(bold_file)
    return str(path.with_name(re.sub(r'_echo-[a-zA-Z0-9]+(?=_)', '', path.name)))


def first_echoes(bold_files: Iterable[str]) -> list[str]:
    """Keep one raw BOLD file per run: the first echo of each multi-echo run.

    fMRIPrep processes the echoes of a run together, and takes the first echo
    for its BOLD reference and non-steady-state detection.

    Examples
    --------
    >>> first_echoes([
    ...     'sub-01_task-me_echo-2_bold.nii.gz',
    ...     'sub-01_task-me_echo-1_bold.nii.gz',
    ...     'sub-01_task-rest_bold.nii.gz',
    ... ])
    ['sub-01_task-me_echo-1_bold.nii.gz', 'sub-01_task-rest_bold.nii.gz']
    """
    first: dict[str, tuple[int, str]] = {}
    for bold_file in bold_files:
        run = drop_echo(bold_file)
        echo = int(parse_file_entities(str(bold_file)).get('echo') or 0)
        if run not in first or echo < first[run][0]:
            first[run] = (echo, bold_file)

    return [bold_file for _, bold_file in first.values()]


def run_entities(bold_file: str | Path, filters: dict | None = None) -> dict:
    """Return the entities that identify the run of ``bold_file``.

    Every entity of :data:`RUN_ENTITIES` is returned. Those absent from the file
    name are ``None``, which PyBIDS queries read as "absent", so that queries for
    the run's derivatives do not match runs that differ only by having one of them
    (e.g., ``task-rest_acq-mb`` for ``task-rest``).
    Other entities of the file name (e.g., ``space`` or ``desc``) are left out,
    so they do not leak into queries for other kinds of derivatives.

    ``filters`` only supply the subject, when it cannot be parsed from the path:
    the file name identifies the run.

    Examples
    --------
    >>> entities = run_entities(
    ...     'sub-01/ses-1/func/sub-01_ses-1_task-rest_run-2_space-MNI152NLin6Asym_'
    ...     'res-2_desc-preproc_bold.nii.gz'
    ... )
    >>> {key: value for key, value in entities.items() if value is not None}
    {'subject': '01', 'session': '1', 'task': 'rest', 'run': 2}
    >>> [key for key, value in entities.items() if value is None]
    ['acquisition', 'ceagent', 'reconstruction', 'direction']

    The file name wins over ``filters``:

    >>> entities = run_entities(
    ...     'sub-01_task-rest_acq-mb_bold.nii.gz',
    ...     {'subject': '01', 'acquisition': 'other', 'run': 1},
    ... )
    >>> {key: value for key, value in entities.items() if value is not None}
    {'subject': '01', 'task': 'rest', 'acquisition': 'mb'}

    """
    from bids.layout import parse_file_entities

    parsed = parse_file_entities(str(bold_file))
    entities = {key: parsed.get(key) for key in RUN_ENTITIES}
    if entities['subject'] is None:
        # PyBIDS only parses the subject after a path separator (sub-<label>/...)
        entities['subject'] = (filters or {}).get('subject')

    if entities['subject'] is None:
        raise ValueError(f'Cannot determine the subject of {bold_file}')

    return entities


def extract_entities(file_list: str | list[str]) -> dict:
    """Return a dictionary of common entities given a list of files.

    Parameters
    ----------
    file_list : str | list[str]
        File path or list of file paths.

    Returns
    -------
    entities : dict
        Dictionary of entities.

    Examples
    --------
    >>> extract_entities("sub-01/anat/sub-01_T1w.nii.gz")
    {'subject': '01', 'suffix': 'T1w', 'datatype': 'anat', 'extension': '.nii.gz'}
    >>> extract_entities(["sub-01/anat/sub-01_T1w.nii.gz"] * 2)
    {'subject': '01', 'suffix': 'T1w', 'datatype': 'anat', 'extension': '.nii.gz'}
    >>> extract_entities(["sub-01/anat/sub-01_run-1_T1w.nii.gz",
    ...                   "sub-01/anat/sub-01_run-2_T1w.nii.gz"])
    {'subject': '01', 'run': [1, 2], 'suffix': 'T1w', 'datatype': 'anat', 'extension': '.nii.gz'}

    """
    from collections import defaultdict

    from bids.layout import parse_file_entities

    entities = defaultdict(list)
    for e, v in [
        ev_pair for f in listify(file_list) for ev_pair in parse_file_entities(f).items()
    ]:
        entities[e].append(v)

    def _unique(inlist):
        inlist = sorted(set(inlist))
        if len(inlist) == 1:
            return inlist[0]
        return inlist

    return {k: _unique(v) for k, v in entities.items()}


def collect_derivatives(
    raw_dataset: Path | BIDSLayout | None,
    derivatives_dataset: Path | BIDSLayout | None,
    entities: dict | None,
    fieldmap_id: str | None,
    spec: dict | None = None,
    patterns: list[str] | None = None,
    allow_multiple: bool = False,
    spaces: SpatialReferences | None = None,
) -> dict:
    """Gather existing derivatives and compose a cache.

    TODO: Ingress 'spaces' and search for BOLD+mask in the spaces *or* xfms.

    Parameters
    ----------
    raw_dataset : Path | BIDSLayout | None
        Path to the raw dataset or a BIDSLayout instance.
    derivatives_dataset : Path | BIDSLayout
        Path to the derivatives dataset or a BIDSLayout instance.
    entities : dict
        Dictionary of entities to use for filtering.
    fieldmap_id : str | None
        Fieldmap ID to use for filtering. If None, the run's transform to any
        field map is collected (fMRIPrep writes at most one per run).
    spec : dict | None
        Specification dictionary.
    patterns : list[str] | None
        List of patterns to use for filtering.
    allow_multiple : bool
        Allow multiple files to be returned for a given query.
    spaces : SpatialReferences | None
        Spatial references to select for.

    Returns
    -------
    derivs_cache : dict
        Dictionary with keys corresponding to the derivatives and values
        corresponding to the file paths.
    """
    if not entities:
        entities = {}

    _spec = None
    if spec is None or patterns is None:
        _spec = json.loads(load_data.readable('io_spec.json').read_text())

        if spec is None:
            spec = _spec['queries']

        if patterns is None:
            patterns = _spec['default_path_patterns']

        _spec.pop('queries')

        # Newer PyBIDS releases define some of our custom entities (e.g., segmentation)
        # in their built-in configs, and registering an entity twice fails while indexing.
        builtin_entities = {
            name
            for config_name in ('bids', 'derivatives')
            for name in Config.load(config_name).entities
        }
        _spec['entities'] = [
            entity for entity in _spec['entities'] if entity['name'] not in builtin_entities
        ]

    config = ['bids', 'derivatives']
    if _spec:
        config = ['bids', 'derivatives', _spec]

    # Search for derivatives data
    derivs_cache = defaultdict(list, {})
    if derivatives_dataset is not None:
        layout = derivatives_dataset
        if isinstance(layout, Path):
            layout = BIDSLayout(
                layout,
                config=config,
                validate=False,
            )

        for k, q in spec['derivatives'].items():
            if k.startswith('anat'):
                # Allow anatomical derivatives at session level or subject level,
                # but only from the run's subject
                query = {
                    'subject': entities.get('subject'),
                    'session': [entities.get('session'), None],
                    **q,
                }
            else:
                # Combine entities with query. Query values override file entities.
                query = {**entities, **q}

            item = layout.get(return_type='filename', **query)
            if not item:
                derivs_cache[k] = None
            elif not allow_multiple and len(item) > 1 and k.startswith('anat'):
                # Anatomical derivatives are allowed to have multiple files (e.g., T1w and T2w)
                # but we just grab the first one
                derivs_cache[k] = item[0]
            elif not allow_multiple and len(item) > 1:
                raise ValueError(f'Multiple files found for {k}: {item}')
            else:
                derivs_cache[k] = item[0] if len(item) == 1 else item

        for k, q in spec['transforms'].items():
            if k.startswith('anat'):
                # Allow anatomical derivatives at session level or subject level,
                # but only from the run's subject
                query = {
                    'subject': entities.get('subject'),
                    'session': [entities.get('session'), None],
                    **q,
                }
            else:
                # Combine entities with query. Query values override file entities.
                query = {**entities, **q}

            if k == 'boldref2fmap' and fieldmap_id is not None:
                query['to'] = fieldmap_id

            item = layout.get(return_type='filename', **query)
            if k == 'boldref2fmap' and fieldmap_id is None:
                # Without the field map's ID, the query also matches coregistration
                # transforms that have no desc entity (e.g., from-boldref_to-T1w), and
                # transforms to the reference of a session or subject
                not_fmaps = {
                    *listify(spec['transforms']['boldref2anat']['to']),
                    'boldref',
                    'run',
                    'session',
                    'subject',
                }
                item = [f for f in item if parse_file_entities(f).get('to') not in not_fmaps]

            if not item:
                derivs_cache[k] = None
            elif not allow_multiple and len(item) > 1 and k.startswith('anat'):
                # Anatomical derivatives are allowed to have multiple files (e.g., T1w and T2w)
                # but we just grab the first one
                derivs_cache[k] = item[0]
            elif not allow_multiple and len(item) > 1:
                raise ValueError(f'Multiple files found for {k}: {item}')
            else:
                derivs_cache[k] = item[0] if len(item) == 1 else item

    # Search for requested output spaces
    if spaces is not None and derivatives_dataset is not None:
        # Put the output-space files/transforms in lists, one item per requested space
        # (None where not found), so they can be parallelized with template_iterator_wf.
        # A space is available if this or another derivatives dataset has the BOLD data
        # and mask in it, or a transform to it (see check_output_spaces).
        bold_outputspaces, bold_mask_outputspaces, anat2outputspaces_xfm = [], [], []
        for space in spaces.references:
            # First try to find processed BOLD+mask files in the requested space
            bold_query = {**entities, **spec['derivatives']['bold_mni152nlin6asym']}
            bold_query['space'] = space.space
            bold_query = {**bold_query, **space.spec}
            bold_item = layout.get(return_type='filename', **bold_query)
            bold_outputspaces.append(bold_item[0] if bold_item else None)

            mask_query = {**entities, **spec['derivatives']['bold_mask_mni152nlin6asym']}
            mask_query['space'] = space.space
            mask_query = {**mask_query, **space.spec}
            mask_item = layout.get(return_type='filename', **mask_query)
            bold_mask_outputspaces.append(mask_item[0] if mask_item else None)

            # Without the BOLD data and mask in this space, look for a transform to it,
            # with which the BOLD data could be resampled
            xfm_item = None
            if not (bold_item and mask_item):
                anat2space_query = {
                    'subject': entities.get('subject'),
                    'session': [entities.get('session'), None],
                    **spec['transforms']['anat2mni152nlin6asym'],
                }
                anat2space_query['to'] = space.space
                xfm_item = layout.get(return_type='filename', **anat2space_query)

            anat2outputspaces_xfm.append(xfm_item[0] if xfm_item else None)

        derivs_cache['bold_outputspaces'] = bold_outputspaces
        derivs_cache['bold_mask_outputspaces'] = bold_mask_outputspaces
        derivs_cache['anat2outputspaces_xfm'] = anat2outputspaces_xfm

    # Search for raw BOLD data
    if not derivs_cache and raw_dataset is not None:
        if isinstance(raw_dataset, Path):
            raw_layout = BIDSLayout(raw_dataset, config=['bids'], validate=False)
        else:
            raw_layout = raw_dataset

        for k, q in spec['raw'].items():
            # Combine entities with query. Query values override file entities.
            query = {**entities, **q}
            item = raw_layout.get(return_type='filename', **query)
            if not item:
                derivs_cache[k] = None
            elif not allow_multiple and len({drop_echo(f) for f in item}) > 1:
                # The echoes of one multi-echo run are collected together
                raise ValueError(f'Multiple files found for {k}: {item}')
            else:
                derivs_cache[k] = item[0] if len(item) == 1 else item

    return derivs_cache


def collect_echoes(
    derivatives_dataset: Path | BIDSLayout,
    entities: dict,
    spec: dict | None = None,
) -> list[str]:
    """Collect the preprocessed BOLD series of each echo, in the native BOLD space.

    fMRIPrep writes these with ``--me-output-echos``.

    Parameters
    ----------
    derivatives_dataset : Path | BIDSLayout
        Path to an fMRIPrep derivatives dataset or a BIDSLayout of it.
    entities : dict
        Entities to filter the files with, e.g., those of one run (see :func:`run_entities`)
        or a subject's BIDS filters. ``"*"`` stands for any value.
    spec : dict | None
        Query of the echoes. The ``bold_echos`` query of ``io_spec.json`` by default.

    Returns
    -------
    list[str]
        The files, sorted by run and echo number.

    Examples
    --------
    >>> from fmripost_tedana.utils.docs import _write_skeleton
    >>> from tempfile import mkdtemp
    >>> root = _write_skeleton(mkdtemp())
    >>> for echo_file in collect_echoes(root, {'subject': '01'}):
    ...     print(Path(echo_file).name)
    sub-01_task-rest_echo-1_desc-preproc_bold.nii.gz
    sub-01_task-rest_echo-2_desc-preproc_bold.nii.gz
    sub-01_task-rest_echo-3_desc-preproc_bold.nii.gz
    """
    from bids.layout import Query

    if spec is None:
        spec = json.loads(load_data.readable('io_spec.json').read_text())['queries']['echoes'][
            'bold_echos'
        ]

    layout = derivatives_dataset
    if not isinstance(layout, BIDSLayout):
        layout = BIDSLayout(layout, config=['bids', 'derivatives'], validate=False)

    query = {**entities, **spec}
    query = {key: Query.ANY if value == '*' else value for key, value in query.items()}
    files = layout.get(return_type='filename', **query)

    def _sort_key(fname):
        return drop_echo(fname), int(parse_file_entities(fname)['echo'])

    return sorted(files, key=_sort_key)


def get_echo_times(echo_files: list[str], layouts: Iterable[BIDSLayout] = ()) -> list[float]:
    """Read the echo time of each file, in seconds, from its JSON sidecar.

    The sidecar next to each file is read first. When it has no ``EchoTime``,
    the metadata of the file in each of ``layouts`` is tried in turn.

    Examples
    --------
    >>> from fmripost_tedana.utils.docs import _write_skeleton
    >>> from tempfile import mkdtemp
    >>> root = _write_skeleton(mkdtemp())
    >>> get_echo_times(collect_echoes(root, {'subject': '01'}))
    [0.015, 0.03, 0.045]
    """
    echo_times = []
    for echo_file in echo_files:
        echo_time = None
        sidecar = Path(re.sub(r'\.nii(\.gz)?$', '.json', str(echo_file)))
        if sidecar.is_file():
            echo_time = json.loads(sidecar.read_text()).get('EchoTime')

        for layout in layouts:
            if echo_time is not None:
                break

            try:
                echo_time = layout.get_metadata(str(echo_file)).get('EchoTime')
            except (KeyError, ValueError):
                continue

        if echo_time is None:
            raise ValueError(f'Echo time of {echo_file} not found in its metadata.')

        echo_times.append(float(echo_time))

    return echo_times


def check_output_spaces(derivs_cache: dict, spaces: SpatialReferences) -> None:
    """Check that the BOLD data, or transforms to resample it, exist in each output space.

    Parameters
    ----------
    derivs_cache : dict
        Derivatives collected for one run by :func:`collect_derivatives`,
        merged across derivatives datasets.
    spaces : SpatialReferences
        Requested output spaces.

    Raises
    ------
    ValueError
        If some requested space has neither the BOLD data and mask
        nor an anatomical transform to it.

    Examples
    --------
    >>> from niworkflows.utils.spaces import Reference, SpatialReferences
    >>> spaces = SpatialReferences(
    ...     [Reference('MNI152NLin6Asym', {'res': '2'}), Reference('MNI152NLin2009cAsym')],
    ... )
    >>> check_output_spaces(
    ...     {
    ...         'bold_outputspaces': ['bold.nii.gz', None],
    ...         'bold_mask_outputspaces': ['mask.nii.gz', None],
    ...         'anat2outputspaces_xfm': [None, 'xfm.h5'],
    ...     },
    ...     spaces,
    ... )
    >>> check_output_spaces(
    ...     {
    ...         'bold_outputspaces': ['bold.nii.gz', None],
    ...         'bold_mask_outputspaces': ['mask.nii.gz', None],
    ...         'anat2outputspaces_xfm': [None, None],
    ...     },
    ...     spaces,
    ... )
    Traceback (most recent call last):
    ...
    ValueError: Neither BOLD data nor transforms were found for output spaces: MNI152NLin2009cAsym.
    """
    n_spaces = len(spaces.references)
    bold = derivs_cache.get('bold_outputspaces') or [None] * n_spaces
    masks = derivs_cache.get('bold_mask_outputspaces') or [None] * n_spaces
    xfms = derivs_cache.get('anat2outputspaces_xfm') or [None] * n_spaces

    missing = [
        str(ref)
        for ref, bold_file, mask_file, xfm in zip(
            spaces.references,
            bold,
            masks,
            xfms,
            strict=True,
        )
        if not ((bold_file and mask_file) or xfm)
    ]
    if missing:
        raise ValueError(
            f'Neither BOLD data nor transforms were found for output spaces: {", ".join(missing)}.'
        )


def collect_anatomical(
    derivatives_dataset: Path | BIDSLayout,
    entities: dict,
    std_spaces: Iterable[str] = (),
    anat_suffix: str | None = None,
) -> dict:
    """Collect the anatomical derivatives that tedana's outputs are resampled with.

    The anatomical reference may have been computed in another session than the run's
    (e.g., by fMRIPrep, from the T1w image of the first session), and may have a ``run``
    entity. The run's session and the subject level are searched first, then the other
    sessions of the run's subject, in alphabetical order.
    The brain mask and the transforms are taken from the session of the anatomical
    reference, so they all describe the same image.

    Parameters
    ----------
    derivatives_dataset : Path | BIDSLayout
        Path to an fMRIPrep derivatives dataset or a BIDSLayout of it.
    entities : dict
        Entities of the run (see :func:`run_entities`).
    std_spaces : list[str]
        Standard spaces, e.g., ``MNI152NLin2009cAsym`` or ``MNIInfant:cohort-1``.
    anat_suffix : str | None
        Suffix of the anatomical reference (``T1w`` or ``T2w``), i.e., the target of
        fMRIPrep's coregistration transform. Either, if None.

    Returns
    -------
    dict
        ``anat_preproc`` and ``anat_mask``, the anatomical reference and its brain mask,
        ``anat2outputspaces_xfm``, the transform to each of ``std_spaces``
        (``None`` where none was found), and, for the carpet plots, ``anat_dseg``, the
        anatomical segmentation, and ``mni2009c2anat_xfm``, the transform from
        MNI152NLin2009cAsym to the anatomical space.

    Examples
    --------
    >>> from fmripost_tedana.utils.docs import _write_skeleton
    >>> from tempfile import mkdtemp
    >>> root = _write_skeleton(mkdtemp())
    >>> anat = collect_anatomical(
    ...     root,
    ...     {'subject': '01', 'session': None},
    ...     ['MNI152NLin2009cAsym', 'MNI152NLin2009cSym'],
    ...     anat_suffix='T1w',
    ... )
    >>> Path(anat['anat_preproc']).name
    'sub-01_desc-preproc_T1w.nii.gz'
    >>> [Path(xfm).name if xfm else xfm for xfm in anat['anat2outputspaces_xfm']]
    ['sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5', None]
    >>> t2w = collect_anatomical(root, {'subject': '01', 'session': None}, anat_suffix='T2w')
    >>> t2w['anat_preproc'] is None
    True
    """
    spec = json.loads(load_data.readable('io_spec.json').read_text())['queries']
    layout = derivatives_dataset
    if not isinstance(layout, BIDSLayout):
        layout = BIDSLayout(layout, config=['bids', 'derivatives'], validate=False)

    session_queries = [{'session': [entities.get('session'), None]}, {}]

    def _get(query):
        query = {key: value for key, value in query.items() if key != 'run'}
        query['subject'] = entities.get('subject')
        for sessions in session_queries:
            found = sorted(layout.get(return_type='filename', **query, **sessions))
            if found:
                return found[0]

        return None

    preproc_query = dict(spec['derivatives']['anat_preproc'])
    xfm_query = dict(spec['transforms']['anat2mni152nlin6asym'])
    if anat_suffix:
        preproc_query['suffix'] = anat_suffix
        xfm_query['from'] = anat_suffix

    anat = {'anat_preproc': _get(preproc_query)}
    if anat['anat_preproc']:
        # The other derivatives of the same anatomical reference
        session_queries = [
            {'session': parse_file_entities(anat['anat_preproc']).get('session')},
        ]

    anat['anat_mask'] = _get(spec['derivatives']['anat_mask'])
    anat['anat_dseg'] = _get(spec['derivatives']['anat_dseg'])
    anat['mni2009c2anat_xfm'] = _get(
        {**xfm_query, 'from': 'MNI152NLin2009cAsym', 'to': xfm_query['from']},
    )
    # smriprep names the spaces of templates with cohorts, e.g., MNIInfant+1
    anat['anat2outputspaces_xfm'] = [
        _get({**xfm_query, 'to': space.replace(':cohort-', '+')}) for space in std_spaces
    ]
    return anat


def collect_target_bold(
    derivatives_dataset: Path | BIDSLayout,
    entities: dict,
    space: str,
    res: str | None = None,
) -> dict | None:
    """Collect fMRIPrep's preprocessed BOLD series of a run in a target space, and its mask.

    These are the optimally combined echoes, resampled by fMRIPrep, which fMRIPost-tedana
    denoises with tedana's ICA components.

    Parameters
    ----------
    derivatives_dataset : Path | BIDSLayout
        Path to the fMRIPrep derivatives dataset of the echoes or a BIDSLayout of it.
    entities : dict
        Entities of the run (see :func:`run_entities`).
    space : str
        The ``space`` entity (e.g., ``T1w`` or ``MNI152NLin2009cAsym``).
    res : str | None
        The ``res`` entity, or None for none.

    Returns
    -------
    dict | None
        ``bold`` and ``mask`` files, or None if either is not found (or not unique).

    Examples
    --------
    >>> from fmripost_tedana.utils.docs import _write_skeleton
    >>> from tempfile import mkdtemp
    >>> root = _write_skeleton(mkdtemp())
    >>> entities = run_entities('sub-01/func/sub-01_task-rest_bold.nii.gz')
    >>> found = collect_target_bold(root, entities, 'MNI152NLin6Asym', '2')
    >>> {key: Path(value).name for key, value in found.items()}  # doctest: +NORMALIZE_WHITESPACE
    {'bold': 'sub-01_task-rest_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz',
     'mask': 'sub-01_task-rest_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz'}
    >>> collect_target_bold(root, entities, 'MNI152NLin6Asym', '1') is None
    True
    """
    layout = derivatives_dataset
    if not isinstance(layout, BIDSLayout):
        layout = BIDSLayout(layout, config=['bids', 'derivatives'], validate=False)

    query = {
        **entities,
        'datatype': 'func',
        'echo': None,
        'part': ['mag', None],
        'space': space,
        'res': res,
        'extension': ['.nii.gz', '.nii'],
    }
    bold = layout.get(return_type='filename', desc='preproc', suffix='bold', **query)
    mask = layout.get(return_type='filename', desc='brain', suffix='mask', **query)
    if len(bold) != 1 or len(mask) != 1:
        return None

    return {'bold': bold[0], 'mask': mask[0]}


def dataset_root(dataset: Path | str | BIDSLayout) -> Path:
    """Return the root folder of a dataset given as a path or a BIDSLayout.

    A path's own ``root`` attribute is the root of the file system, not the dataset's.

    Examples
    --------
    >>> dataset_root('/data/derivatives')
    PosixPath('/data/derivatives')
    """
    if isinstance(dataset, BIDSLayout):
        return Path(dataset.root)

    return Path(dataset)


def collect_raw_echoes(raw_dataset: Path | BIDSLayout, entities: dict) -> list[str]:
    """Collect the raw BOLD series of each echo of a run, in echo order.

    Examples
    --------
    >>> import json
    >>> from tempfile import mkdtemp
    >>> root = Path(mkdtemp())
    >>> _ = (root / 'dataset_description.json').write_text(
    ...     json.dumps({'Name': 'raw', 'BIDSVersion': '1.10.0'}),
    ... )
    >>> (root / 'sub-01' / 'func').mkdir(parents=True)
    >>> for echo in (2, 1, 3):
    ...     (root / 'sub-01' / 'func' / f'sub-01_task-rest_echo-{echo}_bold.nii.gz').touch()
    >>> entities = run_entities('sub-01/func/sub-01_task-rest_echo-1_bold.nii.gz')
    >>> for echo_file in collect_raw_echoes(root, entities):
    ...     print(Path(echo_file).name)
    sub-01_task-rest_echo-1_bold.nii.gz
    sub-01_task-rest_echo-2_bold.nii.gz
    sub-01_task-rest_echo-3_bold.nii.gz
    """
    spec = json.loads(load_data.readable('io_spec.json').read_text())['queries']['raw']
    return collect_echoes(raw_dataset, entities, spec={**spec['bold_raw'], 'echo': '*'})


def collect_fieldmap(
    derivatives_dataset: Path | BIDSLayout,
    entities: dict,
    fieldmap_id: str,
) -> dict:
    """Collect the B-spline coefficients of a field map that fMRIPrep estimated.

    fMRIPrep writes them in the ``fmap`` folder of the session, or of the subject,
    as ``*_fmapid-<fieldmap_id>_desc-coeff[<n>]_fieldmap.nii.gz``.

    Parameters
    ----------
    derivatives_dataset : Path | BIDSLayout
        Path to the fMRIPrep derivatives dataset or a BIDSLayout of it.
    entities : dict
        Entities of the run (see :func:`run_entities`).
    fieldmap_id : str
        The field map's ID, the ``to`` entity of fMRIPrep's transform from the BOLD
        reference to the field map.

    Returns
    -------
    dict
        ``coeffs``, the coefficient files (empty if none are found), and ``pepolar``,
        whether the field map was estimated from EPI images with opposite phase encoding
        (from the sources in its sidecars).

    Examples
    --------
    >>> import json
    >>> from tempfile import mkdtemp
    >>> root = Path(mkdtemp())
    >>> fmap_dir = root / 'sub-01' / 'fmap'
    >>> fmap_dir.mkdir(parents=True)
    >>> (fmap_dir / 'sub-01_fmapid-auto00000_desc-coeff_fieldmap.nii.gz').touch()
    >>> _ = (fmap_dir / 'sub-01_fmapid-auto00000_desc-preproc_fieldmap.json').write_text(
    ...     json.dumps({'RawSources': ['sub-01/fmap/sub-01_dir-AP_epi.nii.gz']}),
    ... )
    >>> found = collect_fieldmap(root, {'subject': '01', 'session': None}, 'auto00000')
    >>> [Path(coeff).name for coeff in found['coeffs']], found['pepolar']
    (['sub-01_fmapid-auto00000_desc-coeff_fieldmap.nii.gz'], True)
    >>> collect_fieldmap(root, {'subject': '01'}, 'auto00001')
    {'coeffs': [], 'pepolar': False}
    """
    root = dataset_root(derivatives_dataset)
    subject_dir = root / f'sub-{entities["subject"]}'
    fmap_dirs = [subject_dir / 'fmap']
    if entities.get('session'):
        fmap_dirs.insert(0, subject_dir / f'ses-{entities["session"]}' / 'fmap')

    coeff_pattern = re.compile(
        rf'_fmapid-{re.escape(fieldmap_id)}_desc-coeff[0-9]*_fieldmap\.nii(\.gz)?$',
    )
    for fmap_dir in fmap_dirs:
        files = sorted(fmap_dir.glob(f'*_fmapid-{fieldmap_id}_*'))
        coeffs = [str(f) for f in files if coeff_pattern.search(f.name)]
        if coeffs:
            break
    else:
        return {'coeffs': [], 'pepolar': False}

    sources = []
    for sidecar in (f for f in files if f.suffix == '.json'):
        metadata = json.loads(sidecar.read_text())
        sources += listify(metadata.get('RawSources', [])) + listify(metadata.get('Sources', []))

    pepolar = any(re.search(r'_epi\.nii(\.gz)?$', str(source)) for source in sources)
    return {'coeffs': coeffs, 'pepolar': pepolar}


def fmriprep_run_provenance(
    derivatives_dataset: Path | BIDSLayout,
    entities: dict,
    hmc_xfm: str | None = None,
) -> dict:
    """Read how fMRIPrep preprocessed a run, from the sidecars of its derivatives.

    Parameters
    ----------
    derivatives_dataset : Path | BIDSLayout
        Path to the fMRIPrep derivatives dataset or a BIDSLayout of it.
    entities : dict
        Entities of the run (see :func:`run_entities`).
    hmc_xfm : str | None
        fMRIPrep's head-motion transforms of the run.

    Returns
    -------
    dict
        ``slice_timing_corrected`` and ``start_time``, from the sidecar of any of
        fMRIPrep's preprocessed BOLD series of the run (None if none is found),
        and ``fieldmaps``, the field maps that these sidecars, or that of the
        head-motion transforms, list among their sources.

    Examples
    --------
    >>> import json
    >>> from fmripost_tedana.utils.docs import _write_skeleton
    >>> from tempfile import mkdtemp
    >>> root = _write_skeleton(mkdtemp())
    >>> entities = run_entities('sub-01/func/sub-01_task-rest_bold.nii.gz')
    >>> fmriprep_run_provenance(root, entities)
    {'slice_timing_corrected': None, 'start_time': None, 'fieldmaps': []}
    >>> sidecar = root / 'sub-01' / 'func' / 'sub-01_task-rest_space-T1w_desc-preproc_bold.json'
    >>> _ = sidecar.write_text(json.dumps({
    ...     'SliceTimingCorrected': True,
    ...     'StartTime': 0.75,
    ...     'Sources': ['bids::sub-01/fmap/sub-01_fmapid-auto00000_desc-preproc_fieldmap.nii.gz'],
    ... }))
    >>> fmriprep_run_provenance(root, entities)  # doctest: +NORMALIZE_WHITESPACE
    {'slice_timing_corrected': True, 'start_time': 0.75,
     'fieldmaps': ['bids::sub-01/fmap/sub-01_fmapid-auto00000_desc-preproc_fieldmap.nii.gz']}
    """
    layout = derivatives_dataset
    if not isinstance(layout, BIDSLayout):
        layout = BIDSLayout(layout, config=['bids', 'derivatives'], validate=False)

    sidecars = layout.get(
        return_type='filename',
        **entities,
        datatype='func',
        echo=None,
        part=['mag', None],
        desc='preproc',
        suffix='bold',
        extension='.json',
    )
    if hmc_xfm:
        sidecars.append(re.sub(r'\.txt$', '.json', str(hmc_xfm)))

    provenance = {'slice_timing_corrected': None, 'start_time': None, 'fieldmaps': []}
    for sidecar in sidecars:
        if not Path(sidecar).is_file():
            continue

        metadata = json.loads(Path(sidecar).read_text())
        if provenance['slice_timing_corrected'] is None and 'SliceTimingCorrected' in metadata:
            provenance['slice_timing_corrected'] = bool(metadata['SliceTimingCorrected'])
            provenance['start_time'] = metadata.get('StartTime')

        for source in listify(metadata.get('Sources', [])):
            if '/fmap/' in source and source not in provenance['fieldmaps']:
                provenance['fieldmaps'].append(source)

    return provenance


def fmriprep_settings(derivatives_root: Path | str, subject: str, section: str, key: str):
    r"""Read one of fMRIPrep's settings from its configuration files.

    Returns the distinct values found in ``sub-<label>/log/*/fmriprep.toml``
    (files that cannot be read are skipped), as a set.

    Examples
    --------
    >>> from tempfile import mkdtemp
    >>> root = Path(mkdtemp())
    >>> log_dir = root / 'sub-01' / 'log' / '20240101-000000_abc'
    >>> log_dir.mkdir(parents=True)
    >>> _ = (log_dir / 'fmriprep.toml').write_text(
    ...     '[workflow]\nfallback_total_readout_time = 0.05\n',
    ... )
    >>> fmriprep_settings(root, '01', 'workflow', 'fallback_total_readout_time')
    {0.05}
    >>> fmriprep_settings(root, '01', 'workflow', 'me_t2s_fit_method')
    {None}
    """
    import tomllib

    values = set()
    for config_file in sorted(Path(derivatives_root).glob(f'sub-{subject}/log/*/fmriprep.toml')):
        try:
            with open(config_file, 'rb') as f:
                fmriprep_config = tomllib.load(f)
        except (OSError, tomllib.TOMLDecodeError):
            continue

        values.add(fmriprep_config.get(section, {}).get(key))

    return values


def fmriprep_combination_warnings(
    derivatives_root: Path | str,
    subject: str,
    *,
    fittype: str,
    combmode: str,
    gscontrol: list[str] | None = None,
) -> list[str]:
    r"""Compare fMRIPrep's T2* fit and echo combination with tedana's.

    fMRIPrep combines the echoes with tedana's ``t2smap``: a T2*-weighted average, with
    T2* fit with its ``--me-t2s-fit-method`` (recorded in its configuration file,
    ``sub-<label>/log/<run>/fmriprep.toml``). When fMRIPrep's preprocessed data in a target
    space are denoised with tedana's ICA components, these should match tedana's settings,
    or the components were estimated from data combined differently.

    Parameters
    ----------
    derivatives_root : Path | str
        Root of the fMRIPrep derivatives dataset.
    subject : str
        Subject label.
    fittype, combmode, gscontrol
        tedana's settings.

    Returns
    -------
    list[str]
        A description of each difference, or of what could not be checked.

    Examples
    --------
    >>> from tempfile import mkdtemp
    >>> root = Path(mkdtemp())
    >>> fmriprep_combination_warnings(root, '01', fittype='curvefit', combmode='t2s')
    ["fMRIPrep's configuration file (sub-01/log/*/fmriprep.toml) was not found, ..."]
    >>> log_dir = root / 'sub-01' / 'log' / '20240101-000000_abc'
    >>> log_dir.mkdir(parents=True)
    >>> _ = (log_dir / 'fmriprep.toml').write_text(
    ...     '[workflow]\nme_t2s_fit_method = "curvefit"\n'
    ... )
    >>> fmriprep_combination_warnings(root, '01', fittype='curvefit', combmode='t2s')
    []
    >>> for warning in fmriprep_combination_warnings(
    ...     root,
    ...     '01',
    ...     fittype='loglin',
    ...     combmode='paid',
    ...     gscontrol=['gsr'],
    ... ):
    ...     print(warning.split(',')[0].split(' (')[0])
    fMRIPrep fit T2* with "curvefit"
    fMRIPrep combined the echoes with a T2*-weighted average
    tedana removed the global signal from the optimally combined data before its ICA
    """
    import tomllib

    config_files = sorted(Path(derivatives_root).glob(f'sub-{subject}/log/*/fmriprep.toml'))
    fit_methods = set()
    for config_file in config_files:
        with open(config_file, 'rb') as f:
            fmriprep_config = tomllib.load(f)

        fit_methods.add(fmriprep_config.get('workflow', {}).get('me_t2s_fit_method'))

    consequence = (
        "so the denoised data in the target spaces, which are fMRIPrep's, may not match "
        'the data that the ICA components were estimated from '
        '(see --force resample)'
    )
    warnings = []
    if not config_files:
        warnings.append(
            f"fMRIPrep's configuration file (sub-{subject}/log/*/fmriprep.toml) was not found, "
            'so whether fMRIPrep fit T2* as tedana did could not be checked'
        )
    elif None in fit_methods or len(fit_methods) > 1:
        warnings.append(
            "fMRIPrep's T2* fit method could not be determined from its configuration files, "
            'so whether fMRIPrep fit T2* as tedana did could not be checked'
        )
    elif fittype not in fit_methods:
        warnings.append(
            f'fMRIPrep fit T2* with "{fit_methods.pop()}", but tedana with "{fittype}" '
            f'(--fittype), {consequence}'
        )

    if combmode != 't2s':
        warnings.append(
            'fMRIPrep combined the echoes with a T2*-weighted average, but tedana with '
            f'"{combmode}" (--combmode), {consequence}'
        )

    if gscontrol and 'gsr' in gscontrol:
        warnings.append(
            'tedana removed the global signal from the optimally combined data before its ICA '
            f'(--gscontrol gsr), but fMRIPrep did not, {consequence}'
        )

    return warnings


def write_bidsignore(deriv_dir):
    bids_ignore = (
        '*.html',
        'logs/',
        'figures/',  # Reports
        '*_xfm.*',  # Unspecified transform files
        '*.surf.gii',  # Unspecified structural outputs
        # Unspecified functional outputs
        '*_boldref.nii.gz',
        '*_bold.func.gii',
        '*_mixing.tsv',
        '*_timeseries.tsv',
        '*_components.nii.gz',
        '*_metrics.tsv',
        '*_metrics.json',
        '*_T2starmap.nii.gz',
        '*_S0map.nii.gz',
    )
    ignore_file = Path(deriv_dir) / '.bidsignore'

    ignore_file.write_text('\n'.join(bids_ignore) + '\n')


def write_derivative_description(input_dir, output_dir, dataset_links=None):
    """Write dataset_description.json file for derivatives.

    Parameters
    ----------
    input_dir : :obj:`str`
        Path to the primary input dataset being ingested.
        This may be a raw BIDS dataset (in the case of raw+derivatives workflows)
        or a preprocessing derivatives dataset (in the case of derivatives-only workflows).
    output_dir : :obj:`str`
        Path to the output xcp-d dataset.
    dataset_links : :obj:`dict`, optional
        Dictionary of dataset links to include in the dataset description.
    """
    import json
    import os

    from packaging.version import Version

    from fmripost_tedana import __version__

    DOWNLOAD_URL = f'https://github.com/nipreps/fmripost_tedana/archive/{__version__}.tar.gz'

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    orig_dset_description = os.path.join(input_dir, 'dataset_description.json')
    if not os.path.isfile(orig_dset_description):
        raise FileNotFoundError(f'Dataset description does not exist: {orig_dset_description}')

    with open(orig_dset_description) as fobj:
        desc = json.load(fobj)

    # Update dataset description
    desc['Name'] = 'fMRIPost-tedana: multi-echo denoising outputs'
    desc['BIDSVersion'] = '1.9.0dev'
    desc['DatasetType'] = 'derivative'
    desc['HowToAcknowledge'] = 'Include the generated boilerplate in the methods section.'

    # Start with GeneratedBy from the primary input dataset's dataset_description.json
    desc['GeneratedBy'] = desc.get('GeneratedBy', [])

    # Add GeneratedBy from derivatives' dataset_description.jsons
    dataset_links = dict(dataset_links or {})
    for name, link in dataset_links.items():
        if name not in ('templateflow', 'input'):
            dataset_desc = Path(link) / 'dataset_description.json'
            if dataset_desc.is_file():
                with open(dataset_desc) as fobj:
                    dataset_desc_dict = json.load(fobj)

                if 'GeneratedBy' in dataset_desc_dict:
                    desc['GeneratedBy'].insert(0, dataset_desc_dict['GeneratedBy'][0])

    # Add GeneratedBy from fMRIPost-tedana
    desc['GeneratedBy'].insert(
        0,
        {
            'Name': 'fMRIPost-tedana',
            'Version': __version__,
            'CodeURL': DOWNLOAD_URL,
        },
    )

    # Keys that can only be set by environment
    if 'FMRIPOST_TEDANA_DOCKER_TAG' in os.environ:
        desc['GeneratedBy'][0]['Container'] = {
            'Type': 'docker',
            'Tag': f'nipreps/fmripost_tedana:{os.environ["FMRIPOST_TEDANA_DOCKER_TAG"]}',
        }

    if 'FMRIPOST_TEDANA_SINGULARITY_URL' in os.environ:
        desc['GeneratedBy'][0]['Container'] = {
            'Type': 'singularity',
            'URI': os.getenv('FMRIPOST_TEDANA_SINGULARITY_URL'),
        }

    # Replace local templateflow path with URL
    dataset_links = dataset_links.copy()
    dataset_links['templateflow'] = 'https://github.com/templateflow/templateflow'

    # Add DatasetLinks
    desc['DatasetLinks'] = desc.get('DatasetLinks', {})
    for k, v in dataset_links.items():
        if k in desc['DatasetLinks'].keys() and str(desc['DatasetLinks'][k]) != str(v):
            print(f'"{k}" is already a dataset link. Overwriting.')

        desc['DatasetLinks'][k] = str(v)

    out_desc = Path(output_dir / 'dataset_description.json')
    if out_desc.is_file():
        old_desc = json.loads(out_desc.read_text())
        old_version = old_desc['GeneratedBy'][0]['Version']
        if Version(__version__).public != Version(old_version).public:
            print(f'Previous output generated by version {old_version} found.')
    else:
        out_desc.write_text(json.dumps(desc, indent=4))


def validate_input_dir(exec_env, bids_dir, participant_label, need_T1w=True):
    # Ignore issues and warnings that should not influence FMRIPREP
    import subprocess
    import sys
    import tempfile

    validator_config_dict = {
        'ignore': [
            'EVENTS_COLUMN_ONSET',
            'EVENTS_COLUMN_DURATION',
            'TSV_EQUAL_ROWS',
            'TSV_EMPTY_CELL',
            'TSV_IMPROPER_NA',
            'VOLUME_COUNT_MISMATCH',
            'BVAL_MULTIPLE_ROWS',
            'BVEC_NUMBER_ROWS',
            'DWI_MISSING_BVAL',
            'INCONSISTENT_SUBJECTS',
            'INCONSISTENT_PARAMETERS',
            'BVEC_ROW_LENGTH',
            'B_FILE',
            'PARTICIPANT_ID_COLUMN',
            'PARTICIPANT_ID_MISMATCH',
            'TASK_NAME_MUST_DEFINE',
            'PHENOTYPE_SUBJECTS_MISSING',
            'STIMULUS_FILE_MISSING',
            'DWI_MISSING_BVEC',
            'EVENTS_TSV_MISSING',
            'TSV_IMPROPER_NA',
            'ACQTIME_FMT',
            'Participants age 89 or higher',
            'DATASET_DESCRIPTION_JSON_MISSING',
            'FILENAME_COLUMN',
            'WRONG_NEW_LINE',
            'MISSING_TSV_COLUMN_CHANNELS',
            'MISSING_TSV_COLUMN_IEEG_CHANNELS',
            'MISSING_TSV_COLUMN_IEEG_ELECTRODES',
            'UNUSED_STIMULUS',
            'CHANNELS_COLUMN_SFREQ',
            'CHANNELS_COLUMN_LOWCUT',
            'CHANNELS_COLUMN_HIGHCUT',
            'CHANNELS_COLUMN_NOTCH',
            'CUSTOM_COLUMN_WITHOUT_DESCRIPTION',
            'ACQTIME_FMT',
            'SUSPICIOUSLY_LONG_EVENT_DESIGN',
            'SUSPICIOUSLY_SHORT_EVENT_DESIGN',
            'MALFORMED_BVEC',
            'MALFORMED_BVAL',
            'MISSING_TSV_COLUMN_EEG_ELECTRODES',
            'MISSING_SESSION',
        ],
        'error': ['NO_T1W'] if need_T1w else [],
        'ignoredFiles': ['/dataset_description.json', '/participants.tsv'],
    }
    # Limit validation only to data from requested participants
    if participant_label:
        all_subs = {s.name[4:] for s in bids_dir.glob('sub-*')}
        selected_subs = {s[4:] if s.startswith('sub-') else s for s in participant_label}
        bad_labels = selected_subs.difference(all_subs)
        if bad_labels:
            error_msg = (
                'Data for requested participant(s) label(s) not found. Could '
                'not find data for participant(s): %s. Please verify the requested '
                'participant labels.'
            )
            if exec_env == 'docker':
                error_msg += (
                    ' This error can be caused by the input data not being '
                    'accessible inside the docker container. Please make sure all '
                    'volumes are mounted properly (see https://docs.docker.com/'
                    'engine/reference/commandline/run/#mount-volume--v---read-only)'
                )
            if exec_env == 'singularity':
                error_msg += (
                    ' This error can be caused by the input data not being '
                    'accessible inside the singularity container. Please make sure '
                    'all paths are mapped properly (see https://www.sylabs.io/'
                    'guides/3.0/user-guide/bind_paths_and_mounts.html)'
                )
            raise RuntimeError(error_msg % ','.join(bad_labels))

        ignored_subs = all_subs.difference(selected_subs)
        if ignored_subs:
            for sub in ignored_subs:
                validator_config_dict['ignoredFiles'].append(f'/sub-{sub}/**')
    with tempfile.NamedTemporaryFile(mode='w+', suffix='.json') as temp:
        temp.write(json.dumps(validator_config_dict))
        temp.flush()
        try:
            subprocess.check_call(['bids-validator', str(bids_dir), '-c', temp.name])  # noqa: S607
        except FileNotFoundError:
            print('bids-validator does not appear to be installed', file=sys.stderr)
