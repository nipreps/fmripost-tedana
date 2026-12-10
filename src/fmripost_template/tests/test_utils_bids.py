"""Tests for fmripost_template.utils.bids."""

import json

from fmripost_template.utils.bids import collect_derivatives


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
