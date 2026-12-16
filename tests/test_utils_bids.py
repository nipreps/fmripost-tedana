"""Tests for fmripost_tedana.utils.bids."""

import json

import pytest

from fmripost_tedana.utils.bids import (
    check_pipeline_version,
    collect_echoes,
    fmriprep_combination_warnings,
    get_echo_times,
    write_derivative_description,
)


def _make_fmriprep_derivatives(root, files=()):
    """Write a minimal fMRIPrep-like derivatives dataset with empty files."""
    root.mkdir(parents=True)
    (root / 'dataset_description.json').write_text(
        json.dumps(
            {
                'Name': 'fMRIPrep',
                'BIDSVersion': '1.9.0',
                'DatasetType': 'derivative',
                'GeneratedBy': [{'Name': 'fMRIPrep'}],
            }
        )
    )
    for fname in files:
        path = root / fname
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    return root


def _echoes(prefix, n_echoes):
    return [f'sub-01/func/{prefix}_echo-{echo}_desc-preproc_bold.nii.gz' for echo in n_echoes]


def test_collect_echoes_numeric_order(tmp_path):
    """Echoes are sorted by run and echo number, not lexically."""
    echoes = _echoes('sub-01_task-rest', range(1, 12))
    root = _make_fmriprep_derivatives(
        tmp_path / 'fmriprep',
        [
            *echoes,
            *_echoes('sub-01_task-rest_run-2', (1, 2)),
            # Not in the BOLD reference, or not preprocessed echoes
            'sub-01/func/sub-01_task-rest_echo-1_space-T1w_desc-preproc_bold.nii.gz',
            'sub-01/func/sub-01_task-rest_desc-preproc_bold.nii.gz',
        ],
    )
    found = collect_echoes([root], {'subject': '01', 'task': 'rest', 'run': None})
    assert found == [str(root / echo) for echo in echoes]

    found = collect_echoes([root], {'subject': '01'})
    assert len(found) == 13
    assert found[-2:] == [str(root / echo) for echo in _echoes('sub-01_task-rest_run-2', (1, 2))]


def test_collect_echoes_first_dataset(tmp_path):
    """The echoes come from the first dataset that has any."""
    empty = _make_fmriprep_derivatives(tmp_path / 'anat_only', ['sub-01/anat/sub-01_dseg.nii.gz'])
    first = _make_fmriprep_derivatives(tmp_path / 'first', _echoes('sub-01_task-rest', (1, 2)))
    second = _make_fmriprep_derivatives(tmp_path / 'second', _echoes('sub-01_task-rest', (1, 2)))
    found = collect_echoes([empty, first, second], {'subject': '01'})
    assert found == [str(first / echo) for echo in _echoes('sub-01_task-rest', (1, 2))]
    assert collect_echoes([empty], {'subject': '01'}) == []


def test_get_echo_times_from_layout(tmp_path):
    """Without an echo time in the sidecar, the layouts' metadata are read."""

    class Layout:
        def get_metadata(self, fname):
            if fname.endswith('echo-2_bold.nii.gz'):
                return {'EchoTime': 0.03}

            raise KeyError(fname)

    echo_1 = tmp_path / 'sub-01_task-rest_echo-1_bold.nii.gz'
    echo_2 = tmp_path / 'sub-01_task-rest_echo-2_bold.nii.gz'
    echo_1.with_name('sub-01_task-rest_echo-1_bold.json').write_text('{"EchoTime": 0.015}')
    assert get_echo_times([echo_1, echo_2], layouts=[Layout()]) == [0.015, 0.03]
    with pytest.raises(ValueError, match='Echo time'):
        get_echo_times([echo_2])


def test_fmriprep_combination_warnings_disagreement():
    """fMRIPrep runs that disagree on the fit leave it undetermined."""
    configs = {
        'a': {'workflow': {'me_t2s_fit_method': 'curvefit'}},
        'b': {'workflow': {'me_t2s_fit_method': 'loglin'}},
    }
    (warning,) = fmriprep_combination_warnings(configs, fittype='loglin', combmode='t2s')
    assert warning.startswith("fMRIPrep's T2* fit method could not be determined")


def test_fmriprep_combination_warnings_unrecorded_fit():
    """A configuration without the fit method leaves it undetermined."""
    configs = {'a': {'workflow': {}}}
    (warning,) = fmriprep_combination_warnings(configs, fittype='curvefit', combmode='t2s')
    assert warning.startswith("fMRIPrep's T2* fit method could not be determined")


def test_write_derivative_description_dataset_links(tmp_path):
    """GeneratedBy entries of linked derivatives are carried over."""
    deriv_dir = _make_fmriprep_derivatives(tmp_path / 'fmriprep')
    (deriv_dir / 'dataset_description.json').write_text(
        json.dumps(
            {
                'Name': 'fMRIPrep',
                'BIDSVersion': '1.10.0',
                'DatasetType': 'derivative',
                'GeneratedBy': [{'Name': 'fMRIPrep', 'Version': '25.0.0'}],
            },
        ),
    )
    raw_dir = tmp_path / 'raw'
    raw_dir.mkdir()
    (raw_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'raw', 'BIDSVersion': '1.10.0'}),
    )
    out_dir = tmp_path / 'out'
    out_dir.mkdir()

    write_derivative_description(
        raw_dir,
        out_dir,
        dataset_links={'raw': str(raw_dir), 'fmriprep': str(deriv_dir)},
    )

    desc = json.loads((out_dir / 'dataset_description.json').read_text())
    names = [entry['Name'] for entry in desc['GeneratedBy']]
    assert names == ['fMRIPost-tedana', 'fMRIPrep']


@pytest.mark.parametrize(
    ('desc', 'cvers', 'expected'),
    [
        ({'GeneratedBy': [{'Name': 'fMRIPost-tedana', 'Version': '1.0.0'}]}, '1.0.0', None),
        # Local version labels are ignored
        (
            {'GeneratedBy': [{'Name': 'fMRIPost-tedana', 'Version': '1.0.0'}]},
            '1.0.0+gabc1234',
            None,
        ),
        (
            {'GeneratedBy': [{'Name': 'fMRIPost-tedana', 'Version': '1.0.0'}]},
            '2.0.0',
            'Previous output generated by version 1.0.0 found.',
        ),
        # Other pipelines' entries are not compared
        (
            {
                'GeneratedBy': [
                    {'Name': 'fMRIPrep', 'Version': '25.0.0'},
                    {'Name': 'fMRIPost-tedana', 'Version': '2.0.0'},
                ]
            },
            '2.0.0',
            None,
        ),
        (
            {'PipelineDescription': {'Version': '1.1.1rc5'}},
            '2.0.0',
            'Previous output generated by version 1.1.1rc5 found.',
        ),
        ({}, '2.0.0', 'Previous output generated by version 0+unknown found.'),
    ],
)
def test_check_pipeline_version(tmp_path, desc, cvers, expected):
    """The earlier version comes from GeneratedBy, else PipelineDescription."""
    desc_file = tmp_path / 'dataset_description.json'
    desc_file.write_text(json.dumps(desc))

    assert check_pipeline_version('fMRIPost-tedana', cvers, desc_file) == expected


def test_check_pipeline_version_no_output(tmp_path):
    """No earlier output means no warning."""
    assert check_pipeline_version('fMRIPost-tedana', '1.0.0', tmp_path / 'missing.json') is None
