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
"""Tests for fmripost_tedana.workflows."""

import json
import os
import re

import pytest

from fmripost_tedana import config
from fmripost_tedana.utils.docs import mock_config
from fmripost_tedana.workflows.base import (
    collect_bold_files,
    init_fmripost_tedana_wf,
    init_single_run_wf,
)


def _reset_layout():
    config.execution.bids_database_dir = None
    config.execution._layout = None
    config.execution.init()


def test_init_fmripost_tedana_wf_derivatives_only():
    """Build the whole workflow from an fMRIPrep derivatives dataset."""
    with mock_config():
        workflow = init_fmripost_tedana_wf()

        assert workflow.get_node('sub_01_wf') is not None
        assert workflow.get_node('sub_01_wf.ds_report_summary') is not None


def test_init_fmripost_tedana_wf_raw_multi_echo(tmp_path):
    """Build the workflow from a raw multi-echo dataset and its fMRIPrep derivatives.

    Each multi-echo run is processed once, as fMRIPrep's combined series,
    so the run's workflow and outputs are named without the echo entity.
    """
    raw_dir = tmp_path / 'raw'
    func_dir = raw_dir / 'sub-01' / 'func'
    func_dir.mkdir(parents=True)
    (raw_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'raw', 'BIDSVersion': '1.10.0'}),
    )
    for echo in (1, 2, 3):
        (func_dir / f'sub-01_task-rest_echo-{echo}_bold.nii.gz').touch()
        (func_dir / f'sub-01_task-rest_echo-{echo}_bold.json').write_text(
            json.dumps({'RepetitionTime': 2.0, 'EchoTime': 0.015 * echo}),
        )

    with mock_config():
        config.execution.derivatives = {'fmriprep': config.execution.bids_dir}
        config.execution.bids_dir = raw_dir
        _reset_layout()

        bold_files = collect_bold_files('01')['bold']
        assert bold_files == [str(func_dir / 'sub-01_task-rest_echo-1_bold.nii.gz')]

        run_wf = init_single_run_wf(bold_files[0])
        assert 'echo' not in run_wf.name

        workflow = init_fmripost_tedana_wf()
        assert workflow.get_node('sub_01_wf') is not None


def _raw_without_preprocessed_echoes(tmp_path, *, fieldmap=True, hmc=True):
    """Use the skeleton's derivatives without its preprocessed echoes, and a raw dataset.

    The derivatives keep fMRIPrep's head-motion transforms and, with ``fieldmap``,
    its transform to a PEPOLAR field map and the field map's coefficients.
    """
    import nibabel as nb
    import numpy as np

    derivatives = config.execution.bids_dir
    func_dir = derivatives / 'sub-01' / 'func'
    for echo_file in func_dir.glob('*_echo-*'):
        echo_file.unlink()

    if hmc:
        (func_dir / 'sub-01_task-rest_from-orig_to-boldref_mode-image_desc-hmc_xfm.txt').touch()

    # fMRIPrep corrected the run for slice timing, to the middle of the slice times
    (func_dir / 'sub-01_task-rest_space-T1w_desc-preproc_bold.json').write_text(
        json.dumps({'RepetitionTime': 2.0, 'SliceTimingCorrected': True, 'StartTime': 0.75}),
    )
    if fieldmap:
        (
            func_dir / 'sub-01_task-rest_from-boldref_to-auto00000_mode-image_desc-fmap_xfm.txt'
        ).touch()
        fmap_dir = derivatives / 'sub-01' / 'fmap'
        fmap_dir.mkdir()
        (fmap_dir / 'sub-01_fmapid-auto00000_desc-coeff_fieldmap.nii.gz').touch()
        (fmap_dir / 'sub-01_fmapid-auto00000_desc-preproc_fieldmap.json').write_text(
            json.dumps({'RawSources': ['bids:raw:sub-01/fmap/sub-01_dir-AP_epi.nii.gz']}),
        )

    raw_dir = tmp_path / 'raw'
    raw_func = raw_dir / 'sub-01' / 'func'
    raw_func.mkdir(parents=True)
    (raw_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'raw', 'BIDSVersion': '1.10.0'}),
    )
    bold = nb.Nifti1Image(np.zeros((2, 2, 4, 10), dtype=np.int16), np.diag([2, 2, 2, 1]))
    bold.header.set_xyzt_units('mm', 'sec')
    bold.header['pixdim'][4] = 2.0
    for echo in (1, 2, 3):
        bold.to_filename(raw_func / f'sub-01_task-rest_echo-{echo}_bold.nii.gz')
        (raw_func / f'sub-01_task-rest_echo-{echo}_bold.json').write_text(
            json.dumps(
                {
                    'RepetitionTime': 2.0,
                    'EchoTime': round(0.015 * echo, 3),
                    'SliceTiming': [0.0, 0.5, 1.0, 1.5],
                    'PhaseEncodingDirection': 'j-',
                    'TotalReadoutTime': 0.05,
                },
            ),
        )

    config.execution.derivatives = {'fmriprep': derivatives}
    config.execution.bids_dir = raw_dir
    _reset_layout()
    return raw_func


def test_init_single_run_wf_raw_echoes(tmp_path):
    """Without fMRIPrep's echoes, the raw echoes are preprocessed with its transforms."""
    with mock_config():
        raw_func = _raw_without_preprocessed_echoes(tmp_path)
        run_wf = init_single_run_wf(collect_bold_files('01')['bold'][0])

        echo_wf = run_wf.get_node('echo_preproc_wf')
        inputs = echo_wf.get_node('inputnode').inputs
        assert inputs.echo_files == [
            str(raw_func / f'sub-01_task-rest_echo-{echo}_bold.nii.gz') for echo in (1, 2, 3)
        ]
        assert os.path.basename(inputs.hmc_xfm) == (
            'sub-01_task-rest_from-orig_to-boldref_mode-image_desc-hmc_xfm.txt'
        )
        assert os.path.basename(inputs.bold_ref) == 'sub-01_task-rest_desc-brain_mask.nii.gz'
        assert [os.path.basename(coeff) for coeff in inputs.fmap_coeff] == [
            'sub-01_fmapid-auto00000_desc-coeff_fieldmap.nii.gz',
        ]
        for echo in (1, 2, 3):
            assert echo_wf.get_node(f'stc_echo{echo}').inputs.tzero == 0.75
            assert echo_wf.get_node(f'resample_echo{echo}') is not None

        # The field map is PEPOLAR, so the Jacobian is applied, as in fMRIPrep
        assert echo_wf.get_node('boldref_fmap') is not None
        assert echo_wf.get_node('boldref_grad') is not None

        # tedana denoises the preprocessed echoes
        edges = run_wf._graph.edges(data=True)
        assert any(
            u is echo_wf
            and v.name == 'tedana_wf'
            and ('outputnode.echo_files', 'inputnode.echo_files') in data['connect']
            for u, v, data in edges
        )
        assert '`3dTshift`' in run_wf.__desc__
        assert 'with Jacobian modulation' in run_wf.__desc__
        # The slice timing matches fMRIPrep's
        assert run_wf.get_node('tedana_wf.inputnode').inputs.warnings == []


def test_init_single_run_wf_raw_echoes_ignore(tmp_path, monkeypatch):
    """--ignore slicetiming fmap-jacobian skips slice timing and the Jacobian."""
    with mock_config():
        _raw_without_preprocessed_echoes(tmp_path)
        monkeypatch.setattr(config.workflow, 'ignore', ['slicetiming', 'fmap-jacobian'])
        run_wf = init_single_run_wf(collect_bold_files('01')['bold'][0])

        echo_wf = run_wf.get_node('echo_preproc_wf')
        assert echo_wf.get_node('stc_echo1') is None
        assert echo_wf.get_node('boldref_fmap') is not None
        assert echo_wf.get_node('boldref_grad') is None
        assert 'without Jacobian modulation' in run_wf.__desc__
        # fMRIPrep corrected the run for slice timing
        (warning,) = run_wf.get_node('tedana_wf.inputnode').inputs.warnings
        assert warning.startswith('fMRIPrep did correct the run for slice timing')


def test_init_single_run_wf_raw_echoes_no_fieldmap(tmp_path, monkeypatch):
    """Without a field map, the echoes are not corrected for distortions."""
    with mock_config():
        # A transform to the reference of the session is not one to a field map
        derivatives_func = config.execution.bids_dir / 'sub-01' / 'func'
        (derivatives_func / 'sub-01_task-rest_from-boldref_to-session_mode-image_xfm.txt').touch()
        _raw_without_preprocessed_echoes(tmp_path, fieldmap=False)
        monkeypatch.setattr(config.workflow, 'force', ['fmap-jacobian'])
        monkeypatch.setattr(config.workflow, 'slice_time_ref', 0.0)
        run_wf = init_single_run_wf(collect_bold_files('01')['bold'][0])

        echo_wf = run_wf.get_node('echo_preproc_wf')
        assert echo_wf.get_node('boldref_fmap') is None
        assert echo_wf.get_node('boldref_grad') is None
        assert echo_wf.get_node('stc_echo1').inputs.tzero == 0.0
        (warning,) = run_wf.get_node('tedana_wf.inputnode').inputs.warnings
        assert 'corrected the run for slice timing to 0.75s' in warning


def test_init_single_run_wf_raw_echoes_shapes(tmp_path):
    """Raw echoes of different shapes are refused, as fMRIPrep refuses them."""
    import nibabel as nb
    import numpy as np

    with mock_config():
        raw_func = _raw_without_preprocessed_echoes(tmp_path)
        nb.Nifti1Image(np.zeros((2, 2, 4, 9), dtype=np.int16), np.eye(4)).to_filename(
            raw_func / 'sub-01_task-rest_echo-3_bold.nii.gz',
        )
        with pytest.raises(ValueError, match='different shapes'):
            init_single_run_wf(collect_bold_files('01')['bold'][0])


def test_init_single_run_wf_raw_echoes_no_transforms(tmp_path):
    """The raw echoes cannot be preprocessed without fMRIPrep's head-motion transforms."""
    with mock_config():
        _raw_without_preprocessed_echoes(tmp_path, hmc=False)
        with pytest.raises(ValueError, match='head-motion transforms'):
            init_single_run_wf(collect_bold_files('01')['bold'][0])


def test_init_single_run_wf_tedana_inputs():
    """The run's echoes, echo times and mask are passed to tedana, in echo order."""
    with mock_config():
        bold_files = collect_bold_files('01')['bold']
        assert [os.path.basename(f) for f in bold_files] == [
            'sub-01_task-rest_echo-1_desc-preproc_bold.nii.gz',
        ]

        run_wf = init_single_run_wf(bold_files[0])
        assert run_wf.name == 'single_run_task_rest_wf'

        inputnode = run_wf.get_node('tedana_wf.inputnode')
        assert [os.path.basename(f) for f in inputnode.inputs.echo_files] == [
            f'sub-01_task-rest_echo-{echo}_desc-preproc_bold.nii.gz' for echo in (1, 2, 3)
        ]
        assert os.path.basename(inputnode.inputs.bold_mask) == (
            'sub-01_task-rest_desc-brain_mask.nii.gz'
        )

        tedana = run_wf.get_node('tedana_wf.tedana')
        assert tedana.inputs.echo_times == [0.015, 0.03, 0.045]
        assert tedana.inputs.dummy_scans == 0

        # tedana's figures, and fMRIPrep's carpet plots of its series, with the anatomical
        # segmentation (there is no transform from MNI152NLin2009cAsym)
        assert run_wf.get_node('tedana_wf.components_rpt') is not None
        assert run_wf.get_node('tedana_wf.kappa_rho_rpt') is not None
        carpetplot_wf = run_wf.get_node('carpetplot_wf')
        inputs = carpetplot_wf.get_node('inputnode').inputs
        assert os.path.basename(inputs.anat_dseg) == 'sub-01_dseg.nii.gz'
        assert os.path.basename(inputs.confounds_file) == (
            'sub-01_task-rest_desc-confounds_timeseries.tsv'
        )
        for series in ('optcom', 'nonaggrDenoised'):
            ds_carpetplot = carpetplot_wf.get_node(f'ds_report_{series}_carpetplot')
            assert ds_carpetplot.inputs.desc == f'{series}Carpetplot'

        # Outputs are named after the combined run in the native BOLD space
        ds_denoised = run_wf.get_node('tedana_wf.ds_nonaggrDenoised')
        assert ds_denoised.inputs.desc == 'nonaggrDenoised'
        assert [os.path.basename(f) for f in ds_denoised.inputs.source_file] == [
            'sub-01_task-rest_bold.nii.gz',
        ]


def test_init_single_run_wf_single_echo():
    """A run without preprocessed echoes cannot be denoised with tedana."""
    import pytest

    with mock_config():
        func_dir = config.execution.bids_dir / 'sub-01' / 'func'
        for echo in (2, 3):
            for ext in ('.nii.gz', '.json'):
                (func_dir / f'sub-01_task-rest_echo-{echo}_desc-preproc_bold{ext}').unlink()

        _reset_layout()
        bold_file = collect_bold_files('01')['bold'][0]
        with pytest.raises(ValueError, match='--me-output-echos'):
            init_single_run_wf(bold_file)


def test_collect_bold_files_raw_skips_single_echo(tmp_path):
    """In raw+derivatives mode, only multi-echo runs are denoised."""
    raw_dir = tmp_path / 'raw'
    func_dir = raw_dir / 'sub-01' / 'func'
    func_dir.mkdir(parents=True)
    (raw_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'raw', 'BIDSVersion': '1.10.0'}),
    )
    for echo in (1, 2):
        (func_dir / f'sub-01_task-rest_echo-{echo}_bold.nii.gz').touch()

    (func_dir / 'sub-01_task-other_bold.nii.gz').touch()

    with mock_config():
        config.execution.derivatives = {'fmriprep': config.execution.bids_dir}
        config.execution.bids_dir = raw_dir
        _reset_layout()

        assert collect_bold_files('01')['bold'] == [
            str(func_dir / 'sub-01_task-rest_echo-1_bold.nii.gz'),
        ]


def _set_output_spaces(spaces, monkeypatch):
    """Request output spaces, without fetching the templates from TemplateFlow."""
    import smriprep.workflows.outputs

    monkeypatch.setattr(
        smriprep.workflows.outputs,
        'fetch_template_files',
        lambda *args, **kwargs: None,
    )
    config.execution.output_spaces = spaces
    config.init_spaces()


def test_init_single_run_wf_output_spaces(monkeypatch):
    """fMRIPrep's data in the target spaces are denoised, and other spaces resampled."""
    with mock_config():
        _set_output_spaces('T1w MNI152NLin2009cAsym:res-2 MNI152NLin6Asym:res-2', monkeypatch)
        bold_file = collect_bold_files('01')['bold'][0]
        run_wf = init_single_run_wf(bold_file)

        # The native BOLD space was not requested, but tedana's tables are written
        # The native denoised series is not written, but it is computed for the carpet plots
        assert run_wf.get_node('tedana_wf.ds_nonaggrDenoised') is None
        assert run_wf.get_node('tedana_wf.denoise_nonaggr') is not None
        assert run_wf.get_node('tedana_wf.ds_metrics') is not None

        # fMRIPrep's series in the T1w and MNI152NLin6Asym spaces are denoised
        assert run_wf.get_node('tedana_anat_wf') is None
        for target, space, res, xfms in (
            ('anat', 'space-T1w', None, ['coreg']),
            ('MNI152NLin6Asym2', 'space-MNI152NLin6Asym_res-2', '2', ['MNI152NLin6Asym', 'coreg']),
        ):
            denoise = run_wf.get_node(f'denoise_nonaggr_{target}')
            assert os.path.basename(denoise.inputs.bold_file) == (
                f'sub-01_task-rest_{space}_desc-preproc_bold.nii.gz'
            )
            assert os.path.basename(denoise.inputs.mask_file) == (
                f'sub-01_task-rest_{space}_desc-brain_mask.nii.gz'
            )
            assert denoise.inputs.skip_vols == 0
            ds_denoised = run_wf.get_node(f'ds_nonaggrDenoised_{target}')
            assert ds_denoised.inputs.space == space.split('_')[0].removeprefix('space-')
            assert (ds_denoised.inputs.res if res else None) == res
            resample = run_wf.get_node(f'resample_t2star_{target}')
            assert resample.inputs.interpolation == 'Linear'
            assert [
                re.search(r'(MNI152NLin6Asym|coreg)', os.path.basename(xfm)).group(1)
                for xfm in resample.inputs.transforms
            ] == xfms
            assert run_wf.get_node(f'ds_bold_mask_{target}').inputs.in_file == [
                denoise.inputs.mask_file
            ]
            assert run_wf.get_node(f'ds_optcom_{target}') is None

        # fMRIPrep's settings could not be checked against tedana's
        warnings = run_wf.get_node('tedana_wf.inputnode').inputs.warnings
        assert len(warnings) == 1
        assert 'fmriprep.toml' in warnings[0]

        # MNI152NLin2009cAsym is not in fMRIPrep's derivatives, so it is resampled,
        # and it is the only space that the template iterator iterates over
        iterator = run_wf.get_node('template_iterator_wf.inputnode')
        assert iterator.inputs.template == ['MNI152NLin2009cAsym']
        spacesource = run_wf.get_node('template_iterator_wf.spacesource')
        assert [space for space, _ in spacesource.iterables[1]] == ['MNI152NLin2009cAsym']
        assert [os.path.basename(f) for f in iterator.inputs.anat2std_xfm] == [
            'sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5',
        ]
        assert run_wf.get_node('tedana_std_wf') is not None
        assert run_wf.get_node('ds_optcom_std') is not None
        assert run_wf.get_node('denoise_nonaggr_std') is not None
        assert run_wf.get_node('ds_nonaggrDenoised_std') is not None
        assert "*fMRIPrep*'s preprocessed BOLD series was denoised" in run_wf.__postdesc__
        assert 'In MNI152NLin2009cAsym, *tedana*' in run_wf.__postdesc__
        # The interpolation of the maps, and of the series where it is resampled
        assert 'with linear interpolation (*ANTs*)' in run_wf.__postdesc__
        assert 'cubic B-spline interpolation' in run_wf.__postdesc__


def test_init_single_run_wf_force_resample(monkeypatch):
    """With --force resample, tedana's optimally combined data are resampled everywhere."""
    with mock_config():
        _set_output_spaces('T1w MNI152NLin6Asym:res-2', monkeypatch)
        monkeypatch.setattr(config.workflow, 'force', ['resample'])
        # A method given twice is used once
        monkeypatch.setattr(config.workflow, 'denoise_method', ['aggr', 'orthaggr', 'aggr'])
        run_wf = init_single_run_wf(collect_bold_files('01')['bold'][0])

        anat_wf = run_wf.get_node('tedana_anat_wf')
        inputnode = anat_wf.get_node('inputnode')
        assert (
            os.path.basename(inputnode.inputs.target_ref_file) == 'sub-01_desc-preproc_T1w.nii.gz'
        )
        assert os.path.basename(inputnode.inputs.boldref2anat_xfm) == (
            'sub-01_task-rest_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt'
        )
        assert inputnode.inputs.resolution == 'native'
        for output in ('optcom', 'aggrDenoised', 'orthaggrDenoised', 't2star', 's0', 'bold_mask'):
            assert run_wf.get_node(f'ds_{output}_anat').inputs.space == 'T1w'
            assert run_wf.get_node(f'ds_{output}_std') is not None

        assert run_wf.get_node('ds_nonaggrDenoised_anat') is None
        assert run_wf.get_node('denoise_aggr_MNI152NLin6Asym2') is None
        iterator = run_wf.get_node('template_iterator_wf.inputnode')
        assert iterator.inputs.template == ['MNI152NLin6Asym']
        assert not run_wf.get_node('tedana_wf.inputnode').inputs.warnings


def test_init_single_run_wf_native_space_only(monkeypatch):
    """Without --output-spaces, tedana's outputs are only written in the native space."""
    with mock_config():
        _set_output_spaces(None, monkeypatch)
        run_wf = init_single_run_wf(collect_bold_files('01')['bold'][0])

        assert run_wf.get_node('tedana_wf.ds_nonaggrDenoised') is not None
        assert run_wf.get_node('tedana_anat_wf') is None
        assert run_wf.get_node('tedana_std_wf') is None


def test_init_single_run_wf_missing_transform(monkeypatch):
    """A standard space without a transform from the anatomical space cannot be written."""
    import pytest

    with mock_config():
        _set_output_spaces('func MNI152NLin2009cSym:res-2', monkeypatch)
        bold_file = collect_bold_files('01')['bold'][0]
        with pytest.raises(ValueError, match='anatomical-to-MNI152NLin2009cSym transform'):
            init_single_run_wf(bold_file)


def test_init_single_run_wf_anat_space_mismatch(monkeypatch):
    """The anatomical space is the one fMRIPrep coregistered the BOLD data to."""
    import pytest

    with mock_config():
        _set_output_spaces('T2w', monkeypatch)
        bold_file = collect_bold_files('01')['bold'][0]
        with pytest.raises(ValueError, match='coregistered the BOLD data to the T1w image'):
            init_single_run_wf(bold_file)


def _write_anat(root, session, *, xfm=True, run='1'):
    """Write an fMRIPrep-like anatomical reference, its mask and a cohort transform."""
    import nibabel as nb
    import numpy as np

    root.mkdir(parents=True, exist_ok=True)
    (root / 'dataset_description.json').write_text(
        json.dumps({'Name': 'anat', 'BIDSVersion': '1.10.0', 'DatasetType': 'derivative'}),
    )
    anat_dir = root / 'sub-01' / f'ses-{session}' / 'anat'
    anat_dir.mkdir(parents=True)
    prefix = f'sub-01_ses-{session}_run-{run}'
    img = nb.Nifti1Image(np.zeros((2, 2, 2), dtype=np.uint8), np.eye(4))
    img.to_filename(anat_dir / f'{prefix}_desc-preproc_T1w.nii.gz')
    img.to_filename(anat_dir / f'{prefix}_desc-brain_mask.nii.gz')
    if xfm:
        (anat_dir / f'{prefix}_from-T1w_to-MNIInfant+1_mode-image_xfm.h5').touch()

    return anat_dir


def test_collect_anatomical_one_session_and_dataset(tmp_path, monkeypatch):
    """The reference, mask and transforms come from one session of one dataset."""
    from niworkflows.utils.spaces import Reference, SpatialReferences

    from fmripost_tedana.workflows.base import _collect_anatomical

    # The first dataset has no transform to the template, so the second one is used
    incomplete = tmp_path / 'incomplete'
    _write_anat(incomplete, '02', xfm=False)
    complete = tmp_path / 'complete'
    anat_dir = _write_anat(complete, '02')
    _write_anat(complete, '03')

    spaces = SpatialReferences([Reference('MNIInfant', {'cohort': 1})])
    spaces.checkpoint()
    monkeypatch.setattr(config.workflow, 'spaces', spaces)
    anat = _collect_anatomical(
        {'boldref2anat': 'sub-01_ses-01_from-boldref_to-T1w_mode-image_xfm.txt'},
        {'native': False, 'anat': True, 'std': ['MNIInfant:cohort-1']},
        {'subject': '01', 'session': '01'},
        [incomplete, complete],
    )

    assert anat == {
        'anat_preproc': str(anat_dir / 'sub-01_ses-02_run-1_desc-preproc_T1w.nii.gz'),
        'anat_mask': str(anat_dir / 'sub-01_ses-02_run-1_desc-brain_mask.nii.gz'),
        'anat_dseg': None,
        'mni2009c2anat_xfm': None,
        'anat2outputspaces_xfm': [
            str(anat_dir / 'sub-01_ses-02_run-1_from-T1w_to-MNIInfant+1_mode-image_xfm.h5'),
        ],
    }
