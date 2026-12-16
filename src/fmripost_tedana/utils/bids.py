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
"""Utilities to handle BIDS inputs.

The fMRIPrep derivatives of a run are collected with the modules shared by the fMRIPost
pipelines (:mod:`~fmripost_tedana.utils.collect`). This module collects what only
fMRIPost-tedana needs: the preprocessed BOLD series of each echo of a multi-echo run
(:func:`collect_echoes`), with the tedana-specific spec ``data/tedana.yml``, and their
echo times (:func:`get_echo_times`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from pathlib import Path

from bids.layout import BIDSLayout, parse_file_entities
from bids.utils import listify

from fmripost_tedana.data import load as load_data
from fmripost_tedana.utils.collect import RUN_ENTITIES, drop_echo


@cache
def _tedana_spec() -> dict:
    from nipost.bids import load_spec

    return load_spec(load_data('tedana.yml'))


def collect_echoes(
    fmriprep_dirs: Sequence[str | Path],
    entities: Mapping,
) -> list[str]:
    """Collect fMRIPrep's preprocessed BOLD series of each echo, in the BOLD reference.

    fMRIPrep writes these with ``--me-output-echos``. They are taken from the first of
    ``fmriprep_dirs`` that has any.

    Parameters
    ----------
    fmriprep_dirs
        fMRIPrep derivatives datasets, searched in order.
    entities
        Entities to filter the files with: those of one run (see
        :func:`~fmripost_tedana.utils.collect.run_entities`) or a subject's BIDS filters.
        Only the entities that identify a run are applied.

    Returns
    -------
    list[str]
        The files, sorted by run and echo number.

    Examples
    --------
    >>> from fmripost_tedana.utils.docs import _write_skeleton
    >>> from tempfile import mkdtemp
    >>> root = _write_skeleton(mkdtemp())
    >>> for echo_file in collect_echoes([root], {'subject': '01'}):
    ...     print(Path(echo_file).name)
    sub-01_task-rest_echo-1_desc-preproc_bold.nii.gz
    sub-01_task-rest_echo-2_desc-preproc_bold.nii.gz
    sub-01_task-rest_echo-3_desc-preproc_bold.nii.gz
    """
    from bids.layout import Query
    from nipost.bids import collect_derivatives

    entities = {key: value for key, value in entities.items() if key in RUN_ENTITIES}
    for fmriprep_dir in fmriprep_dirs:
        found = collect_derivatives(
            Path(fmriprep_dir),
            spec=_tedana_spec(),
            entities=entities,
            params={'echo': Query.ANY},
        )['echoes'].get('bold', [])
        if found:
            return sorted(found, key=_echo_sort_key)

    return []


def _echo_sort_key(fname: str) -> tuple[str, int]:
    return drop_echo(fname), int(parse_file_entities(str(fname))['echo'])


def get_echo_times(echo_files: Iterable[str], layouts: Iterable[BIDSLayout] = ()) -> list[float]:
    """Read the echo time of each file, in seconds, from its JSON sidecar.

    The sidecar next to each file is read first. When it has no ``EchoTime``,
    the metadata of the file in each of ``layouts`` is tried in turn.

    Examples
    --------
    >>> from fmripost_tedana.utils.docs import _write_skeleton
    >>> from tempfile import mkdtemp
    >>> root = _write_skeleton(mkdtemp())
    >>> get_echo_times(collect_echoes([root], {'subject': '01'}))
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


def fmriprep_combination_warnings(
    fmriprep_configs: Mapping[str, Mapping],
    *,
    fittype: str | None,
    combmode: str,
    gscontrol: list[str] | None = None,
) -> list[str]:
    """Compare fMRIPrep's T2* fit and echo combination with tedana's.

    fMRIPrep combines the echoes with tedana's ``t2smap``: a T2*-weighted average, with
    T2* fit with its ``--me-t2s-fit-method`` (recorded in ``fmriprep.toml``). When
    fMRIPrep's preprocessed data in an output space are denoised with tedana's ICA
    components, these should match tedana's settings, or the components were estimated
    from data combined differently.

    Parameters
    ----------
    fmriprep_configs
        fMRIPrep's configurations that processed the run (see
        :func:`~fmripost_tedana.utils.fmriprep_records.find_fmriprep_configs`).
    fittype, combmode, gscontrol
        tedana's settings. ``fittype`` is ``None`` when tedana used fMRIPrep's T2* map,
        so that it combined the echoes as fMRIPrep did.

    Returns
    -------
    list[str]
        A description of each difference, or of what could not be checked.

    Examples
    --------
    >>> fmriprep_combination_warnings({}, fittype='curvefit', combmode='t2s')  # doctest: +ELLIPSIS
    ['No fMRIPrep configuration file (fmriprep.toml) of the run was found, ...']
    >>> configs = {'a': {'workflow': {'me_t2s_fit_method': 'curvefit'}}}
    >>> fmriprep_combination_warnings(configs, fittype='curvefit', combmode='t2s')
    []
    >>> for warning in fmriprep_combination_warnings(
    ...     configs,
    ...     fittype='loglin',
    ...     combmode='paid',
    ...     gscontrol=['gsr'],
    ... ):
    ...     print(warning.split(',')[0].split(' (')[0])
    fMRIPrep fit T2* with "curvefit"
    fMRIPrep combined the echoes with a T2*-weighted average
    tedana removed the global signal from the optimally combined data before its ICA
    """
    from fmripost_tedana.utils.planning import agreed_setting

    consequence = (
        "so the denoised data in that space, which are fMRIPrep's, may not match "
        'the data that the ICA components were estimated from '
        '(see --force resample)'
    )
    unchecked = 'so whether fMRIPrep fit T2* as tedana did could not be checked'
    warnings = []
    fit_method = None
    if fmriprep_configs:
        try:
            fit_method = agreed_setting(fmriprep_configs, 'workflow', 'me_t2s_fit_method')
        except ValueError:
            fit_method = None

    if fittype is None:
        pass
    elif not fmriprep_configs:
        warnings.append(
            f'No fMRIPrep configuration file (fmriprep.toml) of the run was found, {unchecked}'
        )
    elif fit_method is None:
        warnings.append(
            "fMRIPrep's T2* fit method could not be determined from its configuration "
            f'files, {unchecked}'
        )
    elif fit_method != fittype:
        warnings.append(
            f'fMRIPrep fit T2* with "{fit_method}", but tedana with "{fittype}" '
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


def fmriprep_t2star_mismatches(
    fmriprep_configs: Mapping[str, Mapping],
    *,
    fittype: str,
    masktype: list[str],
    interpolate_failing_voxels: bool,
    dummy_scans: int | None = None,
    confounds_columns: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Compare fMRIPrep's T2* estimation with the T2* settings of fMRIPost-tedana.

    fMRIPrep estimates T2* with tedana's ``t2smap``, with its ``--me-t2s-fit-method``,
    tedana's default adaptive mask (``dropout``), no interpolation of the voxels where
    the fit fails, and its dummy scans excluded. Its T2* map is used, instead of being
    re-estimated, only when fMRIPost-tedana's settings are the same.

    Parameters
    ----------
    fmriprep_configs
        fMRIPrep's configurations that processed the run.
    fittype, masktype, interpolate_failing_voxels
        fMRIPost-tedana's settings.
    dummy_scans
        fMRIPost-tedana's ``--dummy-scans``, if it was set.
    confounds_columns
        Columns of the run's fMRIPrep confounds, to find fMRIPrep's dummy scans.

    Returns
    -------
    mismatches : list of str
        The settings that differ from fMRIPrep's.
    unchecked : list of str
        The settings that could not be compared with fMRIPrep's.

    Examples
    --------
    >>> configs = {'a': {'workflow': {'me_t2s_fit_method': 'curvefit'}}}
    >>> fmriprep_t2star_mismatches(
    ...     configs, fittype='curvefit', masktype=['dropout'], interpolate_failing_voxels=False
    ... )
    ([], [])
    >>> mismatches, _ = fmriprep_t2star_mismatches(
    ...     configs,
    ...     fittype='loglin',
    ...     masktype=['dropout', 'decay'],
    ...     interpolate_failing_voxels=False,
    ... )
    >>> [mismatch.split(' (')[0] for mismatch in mismatches]
    ['--fittype loglin', '--masktype dropout decay']
    >>> fmriprep_t2star_mismatches(
    ...     {}, fittype='curvefit', masktype=['dropout'], interpolate_failing_voxels=False
    ... )
    ([], ["fMRIPrep's T2* fit method (no fmriprep.toml of the run was found)"])

    """
    from fmripost_tedana.utils.planning import agreed_setting, resolve_dummy_scans

    mismatches, unchecked = [], []
    fit_method = None
    if fmriprep_configs:
        try:
            fit_method = agreed_setting(fmriprep_configs, 'workflow', 'me_t2s_fit_method')
        except ValueError:
            fit_method = None

    if fit_method is None:
        reason = (
            'no fmriprep.toml of the run was found'
            if not fmriprep_configs
            else 'it is not recorded in fmriprep.toml'
        )
        unchecked.append(f"fMRIPrep's T2* fit method ({reason})")
    elif fit_method != fittype:
        mismatches.append(f'--fittype {fittype} (fMRIPrep: {fit_method})')

    if list(masktype) != ['dropout']:
        mismatches.append(f'--masktype {" ".join(masktype)} (fMRIPrep: dropout)')

    if interpolate_failing_voxels and fittype == 'curvefit':
        mismatches.append(
            '--interpolate-failing-voxels (fMRIPrep does not interpolate T2* where the fit fails)'
        )

    if dummy_scans is not None:
        try:
            fmriprep_dummy = resolve_dummy_scans(
                fmriprep_configs=fmriprep_configs,
                confounds_columns=confounds_columns,
            ).count
        except ValueError:
            unchecked.append("fMRIPrep's number of dummy scans")
        else:
            if fmriprep_dummy != dummy_scans:
                mismatches.append(f'--dummy-scans {dummy_scans} (fMRIPrep: {fmriprep_dummy})')

    return mismatches, unchecked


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


# Issues that should not stop a run. These are the codes of the legacy validator's
# ignore list that the BIDS validator still reports.
VALIDATOR_IGNORE = (
    'BVAL_MULTIPLE_ROWS',
    'BVEC_NUMBER_ROWS',
    'BVEC_ROW_LENGTH',
    'B_FILE',
    'DWI_MISSING_BVAL',
    'DWI_MISSING_BVEC',
    'EVENTS_TSV_MISSING',
    'MALFORMED_BVAL',
    'MALFORMED_BVEC',
    'MISSING_SESSION',
    'PARTICIPANT_ID_MISMATCH',
    'PHENOTYPE_SUBJECTS_MISSING',
    'STIMULUS_FILE_MISSING',
    'SUSPICIOUSLY_LONG_EVENT_DESIGN',
    'SUSPICIOUSLY_SHORT_EVENT_DESIGN',
    'TSV_EQUAL_ROWS',
    'UNUSED_STIMULUS',
    'VOLUME_COUNT_MISMATCH',
    'WRONG_NEW_LINE',
)


def validate_input_dir(exec_env, bids_dir, participant_label):
    """Check the raw BIDS dataset with the BIDS validator (``bids-validator-deno``).

    Only the data of the selected participants are checked. The validator cannot leave
    files out, so it checks a view of the dataset (a temporary directory of symbolic
    links) without the other participants. Issues that should not stop a run are
    ignored (see :data:`VALIDATOR_IGNORE`).

    Parameters
    ----------
    exec_env : :obj:`str`
        The execution environment (e.g., ``'docker'``), for the error messages.
    bids_dir : :obj:`str` or :obj:`os.PathLike`
        The raw BIDS dataset.
    participant_label : :obj:`list` of :obj:`str` or None
        The participants to check, with or without the ``sub-`` prefix. All of them if
        empty or None.

    Raises
    ------
    RuntimeError
        If a selected participant has no data.
    subprocess.CalledProcessError
        If the validator finds errors.
    """
    import subprocess
    import sys
    import tempfile

    bids_dir = Path(bids_dir).absolute()
    ignore = [{'code': code} for code in VALIDATOR_IGNORE]
    ignore += [{'location': '/dataset_description.json'}, {'location': '/participants.tsv'}]

    left_out = set()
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

            raise RuntimeError(error_msg % ','.join(sorted(bad_labels)))

        left_out = all_subs.difference(selected_subs)

    with tempfile.TemporaryDirectory() as tmpdir:
        dataset = bids_dir
        if left_out:
            dataset = Path(tmpdir) / bids_dir.name
            dataset.mkdir()
            for entry in bids_dir.iterdir():
                if entry.name.startswith('sub-') and entry.name[4:] in left_out:
                    continue

                (dataset / entry.name).symlink_to(entry)

            # Top-level sidecars may only apply to the data of participants left out
            ignore += [
                {'code': 'SIDECAR_WITHOUT_DATAFILE', 'location': f'/{sidecar.name}'}
                for sidecar in bids_dir.glob('*.json')
            ]

        config_file = Path(tmpdir) / 'validator_config.json'
        config_file.write_text(json.dumps({'ignore': ignore}))
        try:
            subprocess.check_call(  # noqa: S603
                ['bids-validator-deno', str(dataset), '--config', str(config_file)],  # noqa: S607
            )
        except FileNotFoundError:
            print('bids-validator-deno does not appear to be installed', file=sys.stderr)


def check_pipeline_version(pipeline_name, cvers, data_desc):
    """Compare the current version with the one that wrote earlier output.

    Adapted from fMRIPrep's ``fmriprep.utils.bids.check_pipeline_version``.

    Parameters
    ----------
    pipeline_name : :obj:`str`
        Name of the pipeline, as written in ``GeneratedBy``.
    cvers : :obj:`str`
        Current pipeline version.
    data_desc : :obj:`str` or :obj:`os.PathLike`
        Path to the earlier output's ``dataset_description.json``.

    Returns
    -------
    message : :obj:`str` or :obj:`None`
        A warning if the public versions differ, otherwise ``None``.
        The earlier version is read from the ``GeneratedBy`` entry named
        ``pipeline_name``, or else from the deprecated ``PipelineDescription``.
    """
    from packaging.version import Version

    data_desc = Path(data_desc)
    if not data_desc.exists():
        return None

    desc = json.loads(data_desc.read_text())
    generators = {
        generator['Name']: generator.get('Version', '0+unknown')
        for generator in desc.get('GeneratedBy', [])
    }
    dvers = generators.get(pipeline_name)
    if dvers is None:
        # Very old style
        dvers = desc.get('PipelineDescription', {}).get('Version', '0+unknown')

    if Version(cvers).public != Version(dvers).public:
        return f'Previous output generated by version {dvers} found.'

    return None
