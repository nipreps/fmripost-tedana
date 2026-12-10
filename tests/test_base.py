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

        # Outputs are named after the combined run in the native BOLD space
        ds_denoised = run_wf.get_node('tedana_wf.ds_denoised')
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
