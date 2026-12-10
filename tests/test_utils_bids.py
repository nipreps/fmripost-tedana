"""Tests for fmripost_template.utils.bids."""

import json

import pytest

from fmripost_template.utils.bids import (
    check_output_spaces,
    collect_derivatives,
    write_derivative_description,
)
from fmripost_template.utils.utils import update_dict


def _make_fmriprep_derivatives(root):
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
    files = [
        'sub-01/anat/sub-01_dseg.nii.gz',
        'sub-01/func/sub-01_task-rest_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz',
        'sub-01/func/sub-01_task-rest_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz',
        'sub-01/func/sub-01_task-rest_desc-confounds_timeseries.tsv',
        'sub-01/func/sub-01_task-rest_from-orig_to-boldref_mode-image_desc-hmc_xfm.txt',
    ]
    for fname in files:
        path = root / fname
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    return root


def test_collect_derivatives_from_path(tmp_path):
    """Build the layout from a path, using the io_spec config.

    The io_spec entities are registered alongside PyBIDS's built-in configs,
    so any entity they share (e.g., segmentation in PyBIDS >= 0.22) must not
    be registered twice.
    """
    deriv_dir = _make_fmriprep_derivatives(tmp_path / 'fmriprep')

    derivs = collect_derivatives(
        raw_dataset=None,
        derivatives_dataset=deriv_dir,
        entities={'subject': '01', 'task': 'rest'},
        fieldmap_id=None,
    )

    func_dir = deriv_dir / 'sub-01' / 'func'
    assert derivs['bold_mni152nlin6asym'] == str(
        func_dir / 'sub-01_task-rest_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz'
    )
    assert derivs['bold_mask_mni152nlin6asym'] == str(
        func_dir / 'sub-01_task-rest_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz'
    )
    assert derivs['bold_confounds'] == str(
        func_dir / 'sub-01_task-rest_desc-confounds_timeseries.tsv'
    )
    assert derivs['bold_hmc'] == str(
        func_dir / 'sub-01_task-rest_from-orig_to-boldref_mode-image_desc-hmc_xfm.txt'
    )
    assert derivs['anat_dseg'] == str(deriv_dir / 'sub-01' / 'anat' / 'sub-01_dseg.nii.gz')
    assert derivs['bold_mask_native'] is None


def _touch(root, files):
    for fname in files:
        path = root / fname
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def _spaces():
    from niworkflows.utils.spaces import Reference, SpatialReferences

    return SpatialReferences([Reference('MNI152NLin6Asym', {'res': '2'})])


@pytest.mark.parametrize(
    'fmap_xfm',
    [
        # fMRIPrep < 25
        'sub-01_task-rest_from-boldref_to-auto00000_mode-image_xfm.txt',
        # Current fMRIPrep
        'sub-01_task-rest_from-run_to-auto00000_mode-image_desc-fmap_xfm.txt',
    ],
)
@pytest.mark.parametrize(
    'coreg_xfm',
    [
        'sub-01_task-rest_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt',
        # Coregistration transforms without a desc entity
        'sub-01_task-rest_from-boldref_to-T1w_mode-image_xfm.txt',
        'sub-01_task-rest_from-run_to-T1w_mode-image_xfm.txt',
    ],
)
def test_collect_derivatives_fmap_xfm(tmp_path, fmap_xfm, coreg_xfm):
    """Find the run's field-map transform without knowing the field map's ID."""
    deriv_dir = _make_fmriprep_derivatives(tmp_path / 'fmriprep')
    func_dir = deriv_dir / 'sub-01' / 'func'
    _touch(func_dir, [fmap_xfm, coreg_xfm])

    derivs = collect_derivatives(
        raw_dataset=None,
        derivatives_dataset=deriv_dir,
        entities={'subject': '01', 'task': 'rest'},
        fieldmap_id=None,
    )

    assert derivs['boldref2fmap'] == str(func_dir / fmap_xfm)


def test_collect_derivatives_spaces_without_transforms(tmp_path):
    """BOLD data in the output space need no anatomical transforms."""
    deriv_dir = _make_fmriprep_derivatives(tmp_path / 'fmriprep')

    derivs = collect_derivatives(
        raw_dataset=None,
        derivatives_dataset=deriv_dir,
        entities={'subject': '01', 'task': 'rest'},
        fieldmap_id=None,
        spaces=_spaces(),
    )

    assert derivs['bold_outputspaces'] == [derivs['bold_mni152nlin6asym']]
    assert derivs['anat2outputspaces_xfm'] == [None]
    check_output_spaces(derivs, _spaces())


def test_check_output_spaces_across_datasets(tmp_path):
    """Transforms may come from another derivatives dataset than the BOLD data."""
    func_dir = tmp_path / 'fmriprep'
    anat_dir = tmp_path / 'smriprep'
    for root in (func_dir, anat_dir):
        root.mkdir(parents=True, exist_ok=True)
        (root / 'dataset_description.json').write_text(
            json.dumps({'Name': root.name, 'BIDSVersion': '1.10.0', 'DatasetType': 'derivative'}),
        )

    _touch(func_dir, ['sub-01/func/sub-01_task-rest_desc-confounds_timeseries.tsv'])
    _touch(anat_dir, ['sub-01/anat/sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5'])

    kwargs = {
        'raw_dataset': None,
        'entities': {'subject': '01', 'task': 'rest'},
        'fieldmap_id': None,
        'spaces': _spaces(),
    }
    func_derivs = collect_derivatives(derivatives_dataset=func_dir, **kwargs)
    with pytest.raises(ValueError, match='Neither BOLD data nor transforms'):
        check_output_spaces(func_derivs, _spaces())

    derivs = update_dict(func_derivs, collect_derivatives(derivatives_dataset=anat_dir, **kwargs))
    assert derivs['anat2outputspaces_xfm'] == [
        str(anat_dir / 'sub-01' / 'anat' / 'sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5')
    ]
    check_output_spaces(derivs, _spaces())


def test_check_output_spaces_split_routes(tmp_path):
    """Each space may be reached by its own route, from its own dataset.

    fMRIPrep has the BOLD data in one space, and sMRIPrep has the transform to another.
    """
    from niworkflows.utils.spaces import Reference, SpatialReferences

    spaces = SpatialReferences(
        [Reference('MNI152NLin6Asym', {'res': '2'}), Reference('MNI152NLin2009cAsym')],
    )
    func_dir = _make_fmriprep_derivatives(tmp_path / 'fmriprep')
    anat_dir = tmp_path / 'smriprep'
    anat_dir.mkdir()
    (anat_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'smriprep', 'BIDSVersion': '1.10.0', 'DatasetType': 'derivative'}),
    )
    xfm = anat_dir / 'sub-01' / 'anat' / 'sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5'
    _touch(anat_dir, [xfm.relative_to(anat_dir)])

    kwargs = {
        'raw_dataset': None,
        'entities': {'subject': '01', 'task': 'rest'},
        'fieldmap_id': None,
        'spaces': spaces,
    }
    func_derivs = collect_derivatives(derivatives_dataset=func_dir, **kwargs)
    with pytest.raises(ValueError, match='output spaces: MNI152NLin2009cAsym'):
        check_output_spaces(func_derivs, spaces)

    derivs = update_dict(func_derivs, collect_derivatives(derivatives_dataset=anat_dir, **kwargs))
    bold = func_dir / 'sub-01' / 'func'
    assert derivs['bold_outputspaces'] == [
        str(bold / 'sub-01_task-rest_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz'),
        None,
    ]
    assert derivs['anat2outputspaces_xfm'] == [None, str(xfm)]
    check_output_spaces(derivs, spaces)


def test_collect_derivatives_raw_multi_echo(tmp_path):
    """The echoes of one raw multi-echo run are collected together."""
    raw_dir = tmp_path / 'raw'
    raw_dir.mkdir()
    (raw_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'raw', 'BIDSVersion': '1.10.0'}),
    )
    echoes = [f'sub-01/func/sub-01_task-rest_echo-{i}_bold.nii.gz' for i in (1, 2, 3)]
    _touch(raw_dir, [*echoes, 'sub-01/func/sub-01_task-other_bold.nii.gz'])

    derivs = collect_derivatives(
        raw_dataset=raw_dir,
        derivatives_dataset=None,
        entities={'subject': '01', 'task': 'rest'},
        fieldmap_id=None,
    )
    assert derivs['bold_raw'] == [str(raw_dir / echo) for echo in echoes]

    with pytest.raises(ValueError, match='Multiple files found'):
        collect_derivatives(
            raw_dataset=raw_dir,
            derivatives_dataset=None,
            entities={'subject': '01'},
            fieldmap_id=None,
        )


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
    assert names == ['fMRIPost-template', 'fMRIPrep']
