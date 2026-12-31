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

import nibabel as nb
import numpy as np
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


def _edges(workflow, source, target):
    """The connections from the node or workflow ``source`` to ``target``."""
    return [
        connection
        for u, v, data in workflow._graph.edges(data=True)
        if u.name == source and v.name == target
        for connection in data['connect']
    ]


def test_init_fmripost_tedana_wf_derivatives_only():
    """Build the whole workflow from an fMRIPrep derivatives dataset."""
    with mock_config():
        workflow = init_fmripost_tedana_wf()

        assert workflow.get_node('sub_01_wf') is not None
        assert workflow.get_node('sub_01_wf.ds_report_summary') is not None


def test_init_fmripost_tedana_wf_raw_multi_echo(tmp_path):
    """Build the workflow from a raw multi-echo dataset and its fMRIPrep derivatives.

    Each multi-echo run is processed once, so the run's workflow and outputs are named
    without the echo entity. fMRIPrep's preprocessed echoes are used when they exist.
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

        bold_files = collect_bold_files('01')
        assert bold_files == [str(func_dir / 'sub-01_task-rest_echo-1_bold.nii.gz')]

        run_wf = init_single_run_wf(bold_files[0])
        assert 'echo' not in run_wf.name
        assert run_wf.get_node('raw_echoes_wf') is None
        inputnode = run_wf.get_node('tedana_wf.inputnode')
        assert [os.path.basename(f) for f in inputnode.inputs.echo_files] == [
            f'sub-01_task-rest_echo-{echo}_desc-preproc_bold.nii.gz' for echo in (1, 2, 3)
        ]

        workflow = init_fmripost_tedana_wf()
        assert workflow.get_node('sub_01_wf') is not None


def _raw_without_preprocessed_echoes(tmp_path, *, fieldmap=False, hmc=True, keep_echoes=False):
    """Use the skeleton's derivatives, without its preprocessed echoes, and a raw dataset.

    The derivatives keep fMRIPrep's BOLD reference and brain mask, and gain its
    head-motion transforms and, with ``fieldmap``, its transform to a PEPOLAR fieldmap
    and the fieldmap's coefficients.
    """
    import nibabel as nb
    import numpy as np

    derivatives = config.execution.bids_dir
    func_dir = derivatives / 'sub-01' / 'func'
    if not keep_echoes:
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
    """Without fMRIPrep's echoes, the raw echoes are generated in the BOLD reference."""
    with mock_config():
        raw_func = _raw_without_preprocessed_echoes(tmp_path)
        run_wf = init_single_run_wf(collect_bold_files('01')[0])

        echoes_wf = run_wf.get_node('raw_echoes_wf')
        for echo in (1, 2, 3):
            minimal_wf = echoes_wf.get_node(f'bold_minimal_echo{echo}_wf')
            assert minimal_wf.get_node('validate_bold').inputs.in_file == str(
                raw_func / f'sub-01_task-rest_echo-{echo}_bold.nii.gz'
            )
            assert echoes_wf.get_node(f'bold_func_echo{echo}_wf') is not None

        # tedana denoises the generated echoes
        assert ('outputnode.echo_files', 'inputnode.echo_files') in _edges(
            run_wf,
            'raw_echoes_wf',
            'tedana_wf',
        )
        assert '3 echoes were generated from the raw data' in run_wf.__desc__
        # fMRIPrep recorded its slice-timing correction
        assert run_wf.get_node('tedana_wf.inputnode').inputs.warnings == []


def test_init_single_run_wf_raw_echoes_ignore(tmp_path, monkeypatch):
    """--ignore slicetiming fmap-jacobian skips slice timing and the Jacobian."""
    with mock_config():
        _raw_without_preprocessed_echoes(tmp_path, fieldmap=True)
        monkeypatch.setattr(config.workflow, 'ignore', ['slicetiming', 'fmap-jacobian'])
        run_wf = init_single_run_wf(collect_bold_files('01')[0])

        echoes_wf = run_wf.get_node('raw_echoes_wf')
        assert echoes_wf.get_node('bold_minimal_echo1_wf.stc') is None
        warnings = run_wf.get_node('tedana_wf.inputnode').inputs.warnings
        assert len(warnings) == 2
        assert warnings[0].startswith('the raw echoes were not slice-timing corrected')
        assert 'fmap-jacobian' in warnings[1]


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
            init_single_run_wf(collect_bold_files('01')[0])


def test_init_single_run_wf_raw_echoes_no_transforms(tmp_path):
    """The raw echoes cannot be generated without fMRIPrep's head-motion transforms."""
    with mock_config():
        _raw_without_preprocessed_echoes(tmp_path, hmc=False)
        with pytest.raises(ValueError, match='missing head-motion transforms'):
            init_single_run_wf(collect_bold_files('01')[0])


def test_init_single_run_wf_external_regressors():
    """A tree that uses external regressors gets them from fMRIPrep's confounds."""
    from pathlib import Path

    from tedana.utils import get_resource_path

    from fmripost_tedana import config

    tree = Path(
        get_resource_path(),
        'decision_trees',
        'demo_external_regressors_single_model.json',
    )
    with mock_config():
        run_wf = init_single_run_wf(collect_bold_files('01')[0])
        assert run_wf.get_node('tedana_wf.combine_regressors') is None

        config.workflow.tree = str(tree)
        try:
            run_wf = init_single_run_wf(collect_bold_files('01')[0])
        finally:
            config.workflow.tree = 'tedana_orig'

        # Every column of fMRIPrep's confounds, by default (the tree selects them)
        combine = run_wf.get_node('tedana_wf.combine_regressors')
        assert [os.path.basename(f) for f in combine.inputs.regressors_files] == [
            'sub-01_task-rest_desc-confounds_timeseries.tsv',
        ]
        assert combine.inputs.columns == [None]
        assert 'external regressors (confounds)' in run_wf.get_node('tedana_wf').__desc__


def _add_fmriprep_t2star():
    """Add fMRIPrep's T2* map, in the BOLD reference, to the mock dataset."""
    from pathlib import Path

    from fmripost_tedana import config

    func_dir = Path(config.execution.bids_dir) / 'sub-01' / 'func'
    mask = func_dir / 'sub-01_task-rest_desc-brain_mask.nii.gz'
    t2star = func_dir / 'sub-01_task-rest_space-boldref_T2starmap.nii.gz'
    t2star.write_bytes(mask.read_bytes())
    return t2star


def test_init_single_run_wf_fmriprep_t2star():
    """fMRIPrep's T2* map is used by default, and then tedana writes no S0 map."""
    with mock_config():
        t2star = _add_fmriprep_t2star()
        run_wf = init_single_run_wf(collect_bold_files('01')[0])
        tedana_wf = run_wf.get_node('tedana_wf')
        assert tedana_wf.get_node('tedana').inputs.t2smap == str(t2star)
        assert tedana_wf.get_node('ds_t2star') is not None
        assert tedana_wf.get_node('ds_s0') is None
        assert 'T2* was not re-estimated' in tedana_wf.__desc__
        # The mock dataset has no fmriprep.toml, so the fit method could not be compared
        (warning,) = tedana_wf.get_node('inputnode').inputs.warnings
        assert "fMRIPrep's T2* fit method" in warning
        space_wf = run_wf.get_node('outputs_space_T1w_wf')
        if space_wf is not None:
            assert space_wf.get_node('ds_s0') is None


@pytest.mark.parametrize(
    ('setting', 'value'),
    [
        ('force', ['t2star']),
        ('masktype', ['dropout', 'decay']),
        ('dummy_scans', 3),
    ],
)
def test_init_single_run_wf_reestimated_t2star(setting, value):
    """T2* is re-estimated with --force t2star, or settings that differ from fMRIPrep's."""
    from fmripost_tedana import config

    with mock_config():
        _add_fmriprep_t2star()
        saved = getattr(config.workflow, setting)
        setattr(config.workflow, setting, value)
        try:
            run_wf = init_single_run_wf(collect_bold_files('01')[0])
        finally:
            setattr(config.workflow, setting, saved)

        tedana_wf = run_wf.get_node('tedana_wf')
        assert not tedana_wf.get_node('tedana').inputs.t2smap
        assert tedana_wf.get_node('ds_s0') is not None
        assert 'T2* and S0 were estimated' in tedana_wf.__desc__


@pytest.mark.parametrize('skip_vols', [0, 2])
def test_init_single_run_wf_mixing(tmp_path, monkeypatch, skip_vols):
    """A mixing matrix from another dataset is checked against the run's volumes.

    fMRIPost-AROMA's has rows of zeros for the non-steady-state volumes.
    """
    import json

    from fmripost_tedana import config

    aroma = tmp_path / 'aroma'
    func_dir = aroma / 'sub-01' / 'func'
    func_dir.mkdir(parents=True)
    (aroma / 'dataset_description.json').write_text(
        json.dumps({'Name': 'aroma', 'BIDSVersion': '1.10.0', 'DatasetType': 'derivative'}),
    )
    mixing = func_dir / (
        'sub-01_task-rest_model-AROMA_space-MNI152NLin6Asym_res-2_param-mixing_timeseries.tsv'
    )
    inputs_file = tmp_path / 'inputs.yml'
    inputs_file.write_text(
        'mixing: {dataset: aroma, query: {model: AROMA, param: mixing, suffix: timeseries}}\n'
        'description: Components from fMRIPost-AROMA.\n'
    )
    with mock_config():
        config.workflow.tedana_inputs = inputs_file
        config.execution.input_datasets = {'aroma': aroma}
        monkeypatch.setattr(config.workflow, 'dummy_scans', skip_vols)
        # The mock run has 10 volumes
        n_kept = 10 - skip_vols
        padding = '0.0\t0.0\n'
        rows = '0.1\t0.2\n'
        try:
            mixing.write_text('1\t2\n' + padding * skip_vols + rows * (n_kept - 1))
            with pytest.raises(ValueError, match=f'has {n_kept - 1} rows'):
                init_single_run_wf(collect_bold_files('01')[0])

            # As many rows as volumes, but another number of non-steady-state volumes
            mixing.write_text('1\t2\n' + padding * (skip_vols + 1) + rows * (n_kept - 1))
            with pytest.raises(ValueError, match=f'after its {skip_vols + 1} initial rows'):
                init_single_run_wf(collect_bold_files('01')[0])

            # Without the padding
            mixing.write_text('1\t2\n' + rows * n_kept)
            init_single_run_wf(collect_bold_files('01')[0])

            mixing.write_text('1\t2\n' + padding * skip_vols + rows * n_kept)
            run_wf = init_single_run_wf(collect_bold_files('01')[0])
        finally:
            config.workflow.tedana_inputs = None
            config.execution.input_datasets = {}

        tedana_wf = run_wf.get_node('tedana_wf')
        assert tedana_wf.get_node('tedana').inputs.dummy_scans == skip_vols
        drop_padding = tedana_wf.get_node('drop_padding')
        assert drop_padding.inputs.mixing_file == str(mixing)
        assert _edges(tedana_wf, 'drop_padding', 'tedana') == [('out_file', 'mixing_file')]
        # tedana gets a row per volume it keeps
        dropped = drop_padding.run().outputs.out_file
        with open(dropped) as fobj:
            assert fobj.read() == '1\t2\n' + rows * n_kept

        assert 'were not decomposed' in tedana_wf.__desc__
        assert 'Components from fMRIPost-AROMA.' in tedana_wf.__desc__


def test_init_carpetplot_wf_template(tmp_path, monkeypatch):
    """With the template's parcellation, the workflow's inputs can be listed.

    nipype lists the inputs of every node when ``workflow.inputs`` is accessed, which
    fails if a node has an input named like a method of its inputs (e.g., ``items``).
    """
    from fmripost_tedana.workflows.tedana import init_carpetplot_wf

    atlas = tmp_path / 'atlas.nii.gz'
    atlas.touch()
    monkeypatch.setattr('templateflow.api.get', lambda *args, **kwargs: atlas)
    coreg_xfm = 'from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt'
    std2anat_xfm = 'from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5'
    with mock_config():
        carpetplot_wf = init_carpetplot_wf(
            bold_file='sub-01_task-rest_bold.nii.gz',
            series=('optcom',),
            metadata={'RepetitionTime': 2.0},
            skip_vols=0,
            segmentation='template',
            coreg_xfms=[coreg_xfm],
            mem_gb=1,
        )
        carpetplot_wf.inputs.inputnode.std2anat_xfm = std2anat_xfm

    assert carpetplot_wf.get_node('inputnode').inputs.std2anat_xfm == std2anat_xfm
    # ANTs applies them to the points of the BOLD reference in this order
    merge_xfms = carpetplot_wf.get_node('merge_xfms')
    merge_xfms.base_dir = tmp_path
    merge_xfms.inputs.std2anat_xfm = std2anat_xfm
    assert merge_xfms.run().outputs.out == [coreg_xfm, std2anat_xfm]


def test_init_single_run_wf_tedana_inputs():
    """The run's echoes, echo times and mask are passed to tedana, in echo order."""
    with mock_config():
        bold_files = collect_bold_files('01')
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
        carpetplot_wf = run_wf.get_node('carpetplot_wf')
        inputs = carpetplot_wf.get_node('inputnode').inputs
        assert os.path.basename(inputs.anat_dseg) == 'sub-01_dseg.nii.gz'
        resample = carpetplot_wf.get_node('resample_segmentation')
        assert [os.path.basename(xfm) for xfm in resample.inputs.transforms] == [
            'sub-01_task-rest_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt',
        ]
        assert resample.inputs.invert_transform_flags == [True]

        # By default, no denoised series is written, as in fMRIPost-AROMA
        assert run_wf.get_node('tedana_wf.ds_nonaggrDenoised') is None
        assert carpetplot_wf.get_node('ds_report_nonaggrDenoised_carpetplot') is None
        assert carpetplot_wf.get_node('ds_report_optcom_carpetplot') is not None
        assert 'No denoised series was written' in run_wf.get_node('tedana_wf').__desc__

        # Outputs are named after the combined run, in the BOLD reference
        ds_metrics = run_wf.get_node('tedana_wf.ds_metrics')
        assert [os.path.basename(f) for f in ds_metrics.inputs.source_file] == [
            'sub-01_task-rest_bold.nii.gz',
        ]


def test_init_single_run_wf_tedort(monkeypatch):
    """--tedort alone requests the orthaggr denoised series."""
    with mock_config():
        monkeypatch.setattr(config.workflow, 'tedort', True)
        run_wf = init_single_run_wf(collect_bold_files('01')[0])
        assert run_wf.get_node('tedana_wf.ds_orthaggrDenoised') is not None
        assert run_wf.get_node('tedana_wf.ds_nonaggrDenoised') is None


def test_init_single_run_wf_single_echo():
    """A run without preprocessed echoes cannot be denoised with tedana."""
    with mock_config():
        func_dir = config.execution.bids_dir / 'sub-01' / 'func'
        for echo in (2, 3):
            for ext in ('.nii.gz', '.json'):
                (func_dir / f'sub-01_task-rest_echo-{echo}_desc-preproc_bold{ext}').unlink()

        _reset_layout()
        bold_file = collect_bold_files('01')[0]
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

        assert collect_bold_files('01') == [str(func_dir / 'sub-01_task-rest_echo-1_bold.nii.gz')]


@pytest.fixture
def templates(tmp_path, monkeypatch):
    """Template images, without fetching them from TemplateFlow."""
    import nibabel as nb
    import numpy as np
    import smriprep.interfaces.templateflow as smriprep_tf

    img = nb.Nifti1Image(np.ones((3, 3, 3), dtype=np.uint8), np.eye(4))
    files = {'t1w': tmp_path / 'tpl_T1w.nii.gz', 'mask': tmp_path / 'tpl_mask.nii.gz'}
    for fname in files.values():
        img.to_filename(fname)

    monkeypatch.setattr(smriprep_tf, 'fetch_template_files', lambda *args, **kwargs: files)
    return files


def _set_output_spaces(spaces):
    config.execution.output_spaces = spaces
    config.init_spaces()


def test_init_single_run_wf_output_spaces(templates, monkeypatch):
    """fMRIPrep's series are denoised where they exist; tedana's are resampled elsewhere."""
    with mock_config():
        _set_output_spaces('T1w MNI152NLin2009cAsym:res-2 MNI152NLin6Asym:res-2')
        monkeypatch.setattr(config.workflow, 'denoise_method', ['nonaggr'])
        run_wf = init_single_run_wf(collect_bold_files('01')[0])

        # The BOLD reference was not requested: tedana's tables are written, and its
        # denoised series is computed for the carpet plots only
        assert run_wf.get_node('tedana_wf.ds_nonaggrDenoised') is None
        assert run_wf.get_node('tedana_wf.denoise_nonaggr') is not None
        assert run_wf.get_node('tedana_wf.ds_metrics') is not None

        # fMRIPrep's series in the T1w and MNI152NLin6Asym spaces are denoised, and
        # tedana's T2* map is resampled to the grid of each, from the BOLD reference
        for slug, space, res, n_xfms in (
            ('T1w', 'space-T1w', None, 1),
            ('MNI152NLin6Asym_res_2', 'space-MNI152NLin6Asym_res-2', '2', 2),
        ):
            space_wf = run_wf.get_node(f'outputs_{slug}_wf')
            inputs = space_wf.get_node('inputnode').inputs
            assert os.path.basename(inputs.bold) == (
                f'sub-01_task-rest_{space}_desc-preproc_bold.nii.gz'
            )
            assert os.path.basename(inputs.bold_mask) == (
                f'sub-01_task-rest_{space}_desc-brain_mask.nii.gz'
            )
            assert space_wf.get_node('denoise_nonaggr').inputs.skip_vols == 0
            ds_denoised = space_wf.get_node('ds_nonaggrDenoised')
            assert ds_denoised.inputs.space == space.split('_')[0].removeprefix('space-')
            assert (ds_denoised.inputs.res if res else None) == res
            assert space_wf.get_node('ds_bold_mask') is not None
            assert space_wf.get_node('ds_optcom') is None
            resample = run_wf.get_node(f't2star_to_spaces_wf.resample_{slug}_wf.resample')
            assert resample.inputs.order == 1
            assert len(resample.inputs.transforms) == n_xfms
            assert (f'outputnode.{slug}', 'inputnode.t2star') in _edges(
                run_wf,
                't2star_to_spaces_wf',
                f'outputs_{slug}_wf',
            )

        # MNI152NLin2009cAsym is not in fMRIPrep's derivatives, so tedana's series
        # is resampled to it, with the coregistration and normalization transforms
        series_wf = run_wf.get_node('optcom_to_spaces_wf')
        resample = series_wf.get_node('resample_optcom_wf.resample_MNI152NLin2009cAsym_res_2_wf')
        nipost = resample.get_node('resample')
        assert nipost.inputs.order == 3
        assert [os.path.basename(xfm) for xfm in nipost.inputs.transforms] == [
            'sub-01_task-rest_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt',
            'sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5',
        ]
        # Only the generated space is resampled
        assert series_wf.get_node('resample_optcom_wf.resample_T1w_wf') is None
        assert series_wf.get_node('resample_mask_wf.resample_MNI152NLin2009cAsym_res_2_wf')
        space_wf = run_wf.get_node('outputs_MNI152NLin2009cAsym_res_2_wf')
        assert _edges(run_wf, 'optcom_to_spaces_wf', 'outputs_MNI152NLin2009cAsym_res_2_wf') == [
            ('outputnode.MNI152NLin2009cAsym_res_2', 'inputnode.bold'),
            ('outputnode.MNI152NLin2009cAsym_res_2_mask', 'inputnode.bold_mask'),
        ]
        assert space_wf.get_node('ds_optcom') is not None
        assert space_wf.get_node('ds_bold_mask').inputs.space == 'MNI152NLin2009cAsym'

        # fMRIPrep's settings could not be checked against tedana's
        warnings = run_wf.get_node('tedana_wf.inputnode').inputs.warnings
        assert len(warnings) == 1
        assert 'fmriprep.toml' in warnings[0]
        assert "In T1w and MNI152NLin6Asym:res-2, *fMRIPrep*'s" in run_wf.__postdesc__
        assert 'In MNI152NLin2009cAsym:res-2, *tedana*' in run_wf.__postdesc__


def test_init_single_run_wf_error_on_warnings(monkeypatch):
    """With --error-on-warnings, fMRIPrep's unchecked echo combination is an error."""
    with mock_config():
        _set_output_spaces('T1w')
        monkeypatch.setattr(config.workflow, 'denoise_method', ['nonaggr'])
        monkeypatch.setattr(config.workflow, 'err_on_warn', True)
        with pytest.raises(RuntimeError, match='fmriprep.toml'):
            init_single_run_wf(collect_bold_files('01')[0])

        # Without denoised series, fMRIPrep's series are not denoised: nothing to check
        monkeypatch.setattr(config.workflow, 'denoise_method', None)
        run_wf = init_single_run_wf(collect_bold_files('01')[0])
        assert run_wf.get_node('outputs_T1w_wf.ds_s0') is not None


@pytest.fixture
def rebuild_from_raw_echoes(monkeypatch):
    """Rebuild generated volumes from the raw echoes, which is turned off by default."""
    from fmripost_tedana.workflows import outputs

    monkeypatch.setattr(outputs, 'REBUILD_FROM_RAW_ECHOES', True)


def test_init_single_run_wf_resamples_optcom(tmp_path, templates, monkeypatch):
    """tedana's combined series is resampled from the BOLD reference, as fMRIPrep's is."""
    with mock_config():
        _raw_without_preprocessed_echoes(tmp_path, keep_echoes=True)
        _set_output_spaces('T1w MNI152NLin6Asym:res-2')
        monkeypatch.setattr(config.workflow, 'force', ['resample'])
        run_wf = init_single_run_wf(collect_bold_files('01')[0])

    # The raw echoes are resampled to the BOLD reference only, for tedana
    assert run_wf.get_node('raw_echoes_wf') is not None
    assert run_wf.get_node('echoes_minimal_wf') is None
    assert _edges(run_wf, 'raw_echoes_wf', 'optcom_to_spaces_wf') == []
    assert _edges(run_wf, 'tedana_wf', 'optcom_to_spaces_wf') == [
        ('outputnode.optcom', 'inputnode.optcom'),
    ]
    series_wf = run_wf.get_node('optcom_to_spaces_wf')
    assert series_wf.get_node('echo_weights') is None
    for slug in ('T1w', 'MNI152NLin6Asym_res_2'):
        resample_wf = series_wf.get_node(f'resample_optcom_wf.resample_{slug}_wf')
        assert resample_wf.get_node('resample').inputs.order == 3
        assert series_wf.get_node(f'bold_{slug}_echo1_wf') is None
        assert series_wf.get_node(f'combine_echoes_{slug}') is None

    assert 'as *fMRIPrep* resamples multi-echo series' in run_wf.__postdesc__
    assert 'interpolated twice' in run_wf.__postdesc__
    assert 'rebuilt from the raw echoes' not in run_wf.__postdesc__


@pytest.mark.usefixtures('rebuild_from_raw_echoes')
def test_init_single_run_wf_force_resample(tmp_path, templates, monkeypatch):
    """With --force resample, every output comes from tedana's, from the raw echoes."""
    with mock_config():
        _raw_without_preprocessed_echoes(tmp_path, keep_echoes=True)
        _set_output_spaces('T1w MNI152NLin6Asym:res-2')
        monkeypatch.setattr(config.workflow, 'force', ['resample'])
        # A method given twice is used once
        monkeypatch.setattr(config.workflow, 'denoise_method', ['aggr', 'orthaggr', 'aggr'])
        run_wf = init_single_run_wf(collect_bold_files('01')[0])

        assert run_wf.get_node('raw_echoes_wf') is not None
        assert 'as requested with `--force resample`' in run_wf.__desc__
        anat_wf = run_wf.get_node('outputs_T1w_wf')
        # The output spaces are rebuilt from the raw echoes tedana denoised, as
        # prepared for it, and combined with tedana's weights
        series_wf = run_wf.get_node('optcom_to_spaces_wf')
        assert run_wf.get_node('echoes_minimal_wf') is None
        assert ('outputnode.bold_minimal', 'inputnode.bold_minimal') in _edges(
            run_wf,
            'raw_echoes_wf',
            'optcom_to_spaces_wf',
        )
        assert series_wf.get_node('resample_optcom_wf') is None
        for slug in ('T1w', 'MNI152NLin6Asym_res_2'):
            for echo in (1, 2, 3):
                assert series_wf.get_node(f'bold_{slug}_echo{echo}_wf') is not None

            assert series_wf.get_node(f'combine_echoes_{slug}').inputs.weight_volumes == [0, 1, 2]

        # The anatomical grid at the resolution of the BOLD reference, as fMRIPrep
        gen_ref = series_wf.get_node('resample_weights_wf.resample_T1w_wf.gen_ref')
        assert os.path.basename(gen_ref.inputs.fixed_image) == 'sub-01_desc-preproc_T1w.nii.gz'
        assert gen_ref.inputs.keep_native
        assert 'rebuilt from the raw echoes' in run_wf.__postdesc__
        assert 'interpolated twice' not in run_wf.__postdesc__
        for output in ('optcom', 'aggrDenoised', 'orthaggrDenoised', 't2star', 's0', 'bold_mask'):
            assert anat_wf.get_node(f'ds_{output}').inputs.space == 'T1w'
            assert run_wf.get_node(f'outputs_MNI152NLin6Asym_res_2_wf.ds_{output}') is not None

        assert anat_wf.get_node('ds_nonaggrDenoised') is None
        # No fMRIPrep series is denoised, so its echo combination needs no check
        assert not run_wf.get_node('tedana_wf.inputnode').inputs.warnings


@pytest.mark.usefixtures('rebuild_from_raw_echoes')
@pytest.mark.parametrize('gscontrol', [None, ['gsr']])
def test_init_single_run_wf_rebuild_from_raw_echoes(tmp_path, templates, monkeypatch, gscontrol):
    """tedana denoises fMRIPrep's echoes; a space fMRIPrep didn't write is rebuilt from raw."""
    with mock_config():
        _raw_without_preprocessed_echoes(tmp_path, keep_echoes=True)
        _set_output_spaces('T1w MNI152NLin2009cAsym:res-2')
        monkeypatch.setattr(config.workflow, 'gscontrol', gscontrol)
        run_wf = init_single_run_wf(collect_bold_files('01')[0])

    # tedana takes fMRIPrep's echoes
    assert run_wf.get_node('raw_echoes_wf') is None
    series_wf = run_wf.get_node('optcom_to_spaces_wf')
    if gscontrol:
        # A rebuilt series would not have tedana's global signal regression
        assert run_wf.get_node('echoes_minimal_wf') is None
        assert series_wf.get_node('resample_optcom_wf') is not None
        assert 'interpolated twice' in run_wf.__postdesc__
        return

    # The raw echoes are only prepared, and resampled to the space fMRIPrep didn't write
    minimal_wf = run_wf.get_node('echoes_minimal_wf')
    for echo in (1, 2, 3):
        assert minimal_wf.get_node(f'bold_minimal_echo{echo}_wf') is not None
        echo_wf = series_wf.get_node(f'bold_MNI152NLin2009cAsym_res_2_echo{echo}_wf')
        assert echo_wf is not None

    assert series_wf.get_node('bold_T1w_echo1_wf') is None
    assert series_wf.get_node('resample_optcom_wf') is None
    assert _edges(run_wf, 'tedana_wf', 'optcom_to_spaces_wf') == [
        ('outputnode.t2star', 'inputnode.t2star'),
        ('outputnode.adaptive_mask', 'inputnode.adaptive_mask'),
    ]
    assert series_wf.get_node('echo_weights').inputs.echo_times == [0.015, 0.03, 0.045]
    resample = series_wf.get_node('resample_weights_wf.resample_MNI152NLin2009cAsym_res_2_wf')
    assert resample.get_node('resample').inputs.order == 1
    assert _edges(series_wf, 'combine_echoes_MNI152NLin2009cAsym_res_2', 'outputnode') == [
        ('out_file', 'MNI152NLin2009cAsym_res_2'),
    ]
    assert 'rebuilt from the raw echoes' in run_wf.__postdesc__


@pytest.mark.usefixtures('rebuild_from_raw_echoes')
def test_init_single_run_wf_rebuild_without_raw_echoes(templates):
    """Without the raw echoes, a space cannot be rebuilt: tedana's series is resampled."""
    with mock_config():
        _set_output_spaces('MNI152NLin2009cAsym:res-2')
        run_wf = init_single_run_wf(collect_bold_files('01')[0])

    assert run_wf.get_node('echoes_minimal_wf') is None
    series_wf = run_wf.get_node('optcom_to_spaces_wf')
    assert series_wf.get_node('resample_optcom_wf') is not None
    assert series_wf.get_node('echo_weights') is None
    assert 'interpolated twice' in run_wf.__postdesc__


@pytest.mark.usefixtures('rebuild_from_raw_echoes')
def test_init_single_run_wf_rebuild_drops_dummy_scans(tmp_path, templates, monkeypatch):
    """A series rebuilt from the raw echoes has the volumes of tedana's own series."""
    with mock_config():
        _raw_without_preprocessed_echoes(tmp_path, keep_echoes=True)
        _set_output_spaces('MNI152NLin2009cAsym:res-2')
        monkeypatch.setattr(config.workflow, 'dummy_scans', 2)
        monkeypatch.setattr(config.workflow, 'denoise_method', ['nonaggr'])
        run_wf = init_single_run_wf(collect_bold_files('01')[0])

    slug = 'MNI152NLin2009cAsym_res_2'
    series_wf = run_wf.get_node('optcom_to_spaces_wf')
    assert series_wf.get_node(f'drop_nss_{slug}').inputs.skip_vols == 2
    assert _edges(series_wf, f'drop_nss_{slug}', 'outputnode') == [('out_file', slug)]
    # They are not removed again before denoising
    assert run_wf.get_node(f'outputs_{slug}_wf.denoise_nonaggr').inputs.skip_vols == 0


def test_drop_volumes(tmp_path, monkeypatch):
    from fmripost_tedana.workflows.outputs import _drop_volumes

    data = np.arange(2 * 2 * 2 * 5, dtype='float32').reshape((2, 2, 2, 5))
    in_file = tmp_path / 'bold.nii.gz'
    img = nb.Nifti1Image(data, np.eye(4))
    img.header.set_zooms((1, 1, 1, 2.0))
    img.to_filename(in_file)
    (tmp_path / 'out').mkdir()
    monkeypatch.chdir(tmp_path / 'out')
    out_img = nb.load(_drop_volumes(str(in_file), 2))
    assert np.array_equal(out_img.get_fdata(), data[..., 2:])
    assert out_img.header.get_zooms()[3] == 2.0


@pytest.mark.parametrize(
    ('suffix', 'extension'),
    [('bold', 'nii.gz'), ('T2starmap', 'nii.gz'), ('mixing', 'tsv'), ('metrics', 'tsv')],
)
def test_output_names_keep_run_entities(suffix, extension):
    """Runs that differ in one entity have different output names."""
    from bids.layout.writing import build_path

    from fmripost_tedana.interfaces.bids import DerivativesDataSink

    entities = {
        'subject': '01',
        'task': 'rest',
        'acquisition': 'a',
        'ceagent': 'b',
        'reconstruction': 'c',
        'direction': 'AP',
        'run': 1,
        'part': 'mag',
        'chunk': 2,
        'suffix': suffix,
        'extension': extension,
    }
    assert build_path(entities, DerivativesDataSink._file_patterns) == (
        'sub-01/func/sub-01_task-rest_acq-a_ce-b_rec-c_dir-AP_run-1_part-mag_chunk-2'
        f'_{suffix}.{extension}'
    )


def test_init_single_run_wf_force_resample_derivatives_only(monkeypatch):
    """--force resample needs the raw echoes."""
    with mock_config():
        monkeypatch.setattr(config.workflow, 'force', ['resample'])
        with pytest.raises(ValueError, match='the raw dataset is needed'):
            init_single_run_wf(collect_bold_files('01')[0])


def test_init_single_run_wf_native_space_only():
    """Without --output-spaces, tedana's outputs are only written in the BOLD reference."""
    with mock_config():
        _set_output_spaces(None)
        run_wf = init_single_run_wf(collect_bold_files('01')[0])

        assert run_wf.get_node('tedana_wf.ds_t2star') is not None
        assert not [name for name in run_wf.list_node_names() if name.startswith('outputs_')]


def test_init_single_run_wf_missing_transform():
    """A template space without a transform from the anatomical space cannot be written."""
    with mock_config():
        _set_output_spaces('func MNI152NLin2009cSym:res-2')
        bold_file = collect_bold_files('01')[0]
        with pytest.raises(ValueError, match='transform chain from T1w to MNI152NLin2009cSym'):
            init_single_run_wf(bold_file)


def test_init_single_run_wf_cifti_needs_surfaces(monkeypatch):
    """CIFTI outputs need fMRIPrep's surfaces, to sample tedana's maps (and series)."""
    with mock_config():
        monkeypatch.setattr(config.workflow, 'cifti_output', '91k')
        with pytest.raises(ValueError, match='Cannot generate these output spaces'):
            init_single_run_wf(collect_bold_files('01')[0])


@pytest.fixture
def surface_plans(templates, monkeypatch, tmp_path):
    """Plan fsnative and CIFTI (fsLR, 91k) output spaces, with fake surface workflows.

    The mock run has no surfaces, so ``plan_run`` adds the generated surface plans to
    its plan: fsnative (if requested), an internal fsLR den-32k surface, and the CIFTI
    file made from it and an internal MNI152NLin6Asym volume. The surface and CIFTI
    workflows are stand-ins that record their arguments.
    """
    import dataclasses

    import nibabel as nb
    import numpy as np
    from fmripost.utils import planning
    from fmripost.utils.planning import RunPlan, SpacePlan
    from fmripost.workflows import surfaces
    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    calls = {'surface': [], 'cifti': []}
    plan_run = planning.plan_run
    # The planner only generates surfaces with the subject's own
    midthickness = {}
    for hemi in 'LR':
        midthickness[hemi] = str(tmp_path / f'hemi-{hemi}_midthickness.surf.gii')
        coordinates = nb.gifti.GiftiDataArray(np.zeros((12, 3), dtype='float32'))
        nb.GiftiImage(darrays=[coordinates]).to_filename(midthickness[hemi])
    mni6 = ('MNI152NLin6Asym', {'res': '2'})

    def _plan_run(run_inputs, spaces, *, cifti_density=None, **kwargs):
        run_inputs.surfaces['midthickness'] = midthickness
        # The real planner sees the volumes only
        volumes = [(space, spec) for space, spec in spaces if space != 'fsnative']
        run_plan = plan_run(run_inputs, [*volumes, mni6], **kwargs)
        plans = list(run_plan.spaces)
        [anat] = [plan for plan in plans if plan.kind == 'anat'] or [None]
        if anat is None:
            anat = plan_run(run_inputs, [('T1w', {})], **kwargs).outputs[0]
            plans.append(dataclasses.replace(anat, internal=True))

        [std] = [plan for plan in plans if plan.key == 'MNI152NLin6Asym:res-2']
        plans = [
            dataclasses.replace(std, internal=True, target_image=str(templates['t1w']))
            if plan is std and mni6 not in spaces
            else plan
            for plan in plans
        ]
        if ('fsnative', {}) in spaces:
            plans.append(
                SpacePlan('fsnative', {}, 'generate', 'surface', depends_on=(anat.key,)),
            )

        if cifti_density:
            fslr = SpacePlan(
                'fsLR',
                {'den': '32k'},
                'generate',
                'surface',
                internal=True,
                depends_on=(anat.key,),
            )
            cifti = SpacePlan(
                'fsLR',
                {'den': cifti_density},
                'generate',
                'cifti',
                depends_on=(fslr.key, std.key),
                template_files={
                    'dparc': {'L': 'L.dlabel.nii', 'R': 'R.dlabel.nii'},
                    'dseg': 'dseg.nii.gz',
                },
            )
            plans += [fslr, cifti]

        return RunPlan(spaces=tuple(plans), processing_key=run_plan.processing_key)

    def _fake_wf(kind, fields):
        def _init(**kwargs):
            calls[kind].append(kwargs)
            workflow = Workflow(name=kwargs.get('name') or f'fake_{kind}_{len(calls[kind])}_wf')
            workflow.__desc__ = f'Fake {kind} sampling. '
            inputnode = pe.Node(
                niu.IdentityInterface(fields=['bold_anat', 'bold_std']),
                name='inputnode',
            )
            outputnode = pe.Node(niu.IdentityInterface(fields=fields), name='outputnode')
            workflow.connect([(inputnode, outputnode, [('bold_anat', fields[0])])])
            return workflow

        return _init

    monkeypatch.setattr(planning, 'plan_run', _plan_run)
    monkeypatch.setattr(surfaces, 'init_bold_surface_wf', _fake_wf('surface', ['bold_gifti']))
    monkeypatch.setattr(
        surfaces,
        'init_bold_cifti_wf',
        _fake_wf('cifti', ['bold_cifti', 'cifti_metadata']),
    )
    return calls


def test_init_single_run_wf_surfaces(surface_plans, monkeypatch):
    """tedana's series is sampled onto surfaces and CIFTI grayordinates, and denoised there."""
    with mock_config():
        _set_output_spaces('T1w fsnative')
        monkeypatch.setattr(config.workflow, 'cifti_output', '91k')
        monkeypatch.setattr(config.workflow, 'denoise_method', ['nonaggr'])
        # tedana's series is sampled once, and each of its two maps once
        run_wf = init_single_run_wf(collect_bold_files('01')[0])

    assert len(surface_plans['surface']) == 3
    assert len(surface_plans['cifti']) == 3
    series_wf = run_wf.get_node('optcom_to_spaces_wf')
    # The volumes the surfaces and the CIFTI file are sampled from
    for slug in ('T1w', 'MNI152NLin6Asym_res_2'):
        assert series_wf.get_node(f'resample_optcom_wf.resample_{slug}_wf') is not None

    # Only the requested volume gets a brain mask
    assert series_wf.get_node('resample_mask_wf.resample_MNI152NLin6Asym_res_2_wf') is None
    assert run_wf.get_node('outputs_MNI152NLin6Asym_res_2_wf') is None
    assert run_wf.get_node('outputs_fsLR_den_32k_wf') is None

    surface_wf = run_wf.get_node('outputs_fsnative_wf')
    assert _edges(run_wf, 'optcom_to_spaces_wf', 'outputs_fsnative_wf') == [
        ('outputnode.fsnative', 'inputnode.bold'),
    ]
    for output in ('optcom', 'nonaggrDenoised', 't2star', 's0'):
        sink = surface_wf.get_node(f'ds_{output}')
        assert sink.inputs.hemi == ['L', 'R']
        assert sink.inputs.space == 'fsnative'

    assert surface_wf.get_node('ds_bold_mask') is None
    assert surface_wf.get_node('denoise_nonaggr').iterfield == ['bold_file']

    cifti_wf = run_wf.get_node('outputs_fsLR_den_91k_wf')
    assert _edges(run_wf, 'optcom_to_spaces_wf', 'outputs_fsLR_den_91k_wf') == [
        ('outputnode.fsLR_den_91k', 'inputnode.bold'),
        ('outputnode.fsLR_den_91k_metadata', 'inputnode.metadata'),
    ]
    assert ('outputnode.fsLR_den_91k_metadata', 'inputnode.t2star_metadata') in _edges(
        run_wf,
        't2star_to_spaces_wf',
        'outputs_fsLR_den_91k_wf',
    )
    ds_optcom = cifti_wf.get_node('ds_optcom')
    assert ds_optcom.inputs.space == 'fsLR'
    assert ds_optcom.inputs.density == '91k'
    for output in ('optcom', 'nonaggrDenoised', 't2star', 's0'):
        assert cifti_wf.get_node(f'metadata_{output}') is not None

    assert surface_plans['cifti'][0]['repetition_time'] == 2.0
    assert 'In fsnative and fsLR (den-91k), *tedana*' in run_wf.__postdesc__
    assert 'sampled onto the surfaces' in run_wf.__postdesc__


def test_init_single_run_wf_collected_cifti(surface_plans, monkeypatch):
    """fMRIPrep's CIFTI dense time series is denoised, with its non-steady-state volumes cut."""
    from nipost.bids._layout import get_layout

    with mock_config():
        _set_output_spaces('func')
        monkeypatch.setattr(config.workflow, 'cifti_output', '91k')
        monkeypatch.setattr(config.workflow, 'denoise_method', ['nonaggr'])
        monkeypatch.setattr(config.workflow, 'dummy_scans', 2)
        func_dir = config.execution.bids_dir / 'sub-01' / 'func'
        cifti = func_dir / 'sub-01_task-rest_space-fsLR_den-91k_bold.dtseries.nii'
        cifti.touch()
        # nipost indexes each dataset once
        get_layout.cache_clear()
        run_wf = init_single_run_wf(collect_bold_files('01')[0])

    # tedana's series is not sampled; its maps are
    assert run_wf.get_node('optcom_to_spaces_wf') is None
    assert len(surface_plans['cifti']) == 2
    cifti_wf = run_wf.get_node('outputs_fsLR_den_91k_wf')
    assert cifti_wf.get_node('inputnode').inputs.bold == str(cifti)
    assert cifti_wf.get_node('denoise_nonaggr').inputs.skip_vols == 2
    assert cifti_wf.get_node('ds_optcom') is None
    assert cifti_wf.get_node('metadata_nonaggrDenoised') is None
    ds_denoised = cifti_wf.get_node('ds_nonaggrDenoised')
    assert ds_denoised.inputs.space == 'fsLR'
    assert ds_denoised.inputs.density == '91k'
    assert ds_denoised.inputs.compress is not True
    assert "In fsLR (den-91k), *fMRIPrep*'s preprocessed BOLD series" in run_wf.__postdesc__


@pytest.mark.parametrize('ignore', [[], ['goodvoxels']])
def test_ignore_goodvoxels(monkeypatch, ignore):
    """--ignore goodvoxels reaches the plan of the output spaces."""
    from fmripost.utils import planning

    plan_run = planning.plan_run
    ignored = []

    def _plan_run(*args, **kwargs):
        ignored.append(kwargs['ignore_goodvoxels'])
        return plan_run(*args, **kwargs)

    monkeypatch.setattr(planning, 'plan_run', _plan_run)
    with mock_config():
        monkeypatch.setattr(config.workflow, 'ignore', ignore)
        init_single_run_wf(collect_bold_files('01')[0])

    assert ignored == [bool(ignore)]


@pytest.mark.parametrize('force_resample', [False, True])
def test_ignore_goodvoxels_collected(monkeypatch, force_resample):
    """--ignore goodvoxels warns that it can't change the series fMRIPrep wrote."""
    from types import SimpleNamespace

    from fmripost.utils import planning
    from fmripost.utils.planning import RunPlan, SpacePlan

    from fmripost_tedana.workflows.outputs import plan_outputs

    plans = (
        SpacePlan('func', {}, 'generate', 'func'),
        SpacePlan('T1w', {}, 'generate', 'anat'),
        SpacePlan('fsnative', {}, 'generate', 'surface', depends_on=('T1w',)),
        SpacePlan('fsLR', {'den': '91k'}, 'generate', 'cifti'),
    )
    run_plan = RunPlan(spaces=plans, processing_key='func')
    monkeypatch.setattr(planning, 'plan_run', lambda *args, **kwargs: run_plan)
    warnings = []
    monkeypatch.setattr(config.loggers.workflow, 'warning', warnings.append)
    run_inputs = SimpleNamespace(
        preproc={
            'T1w': {'bold': 'T1w_bold.nii.gz', 'mask': 'T1w_mask.nii.gz'},
            'fsnative': {'bold': {'L': 'L.func.gii', 'R': 'R.func.gii'}},
        },
        cifti='bold.dtseries.nii',
    )
    plan_outputs(run_inputs, [], force_resample=force_resample, ignore_goodvoxels=True)
    if force_resample:
        assert not warnings
    else:
        [warning] = warnings
        assert '--ignore goodvoxels has no effect' in warning
        assert '(fsnative, fsLR:den-91k)' in warning
