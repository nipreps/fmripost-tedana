"""Tests for fmripost_tedana.utils.t2star (``--combine-t2star``)."""

import dataclasses

import numpy as np
import pytest
from fmripost.utils.collect import RunInputs

from fmripost_tedana.utils.t2star import (
    acquisition_key,
    combine_t2star_maps,
    fill_t2star_map,
    group_name_source,
    parse_t2star_space,
    plan_t2star_groups,
    run_labels,
    t2star_agreement,
    t2star_group_key,
    t2star_spread,
    t2star_transforms,
)


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        ('session', ('session', {})),
        ('subject', ('subject', {})),
        ('anat', ('anat', {})),
        ('MNI152NLin6Asym:res-2', ('MNI152NLin6Asym', {'res': '2'})),
        ('MNI152NLin2009cAsym', ('MNI152NLin2009cAsym', {})),
    ],
)
def test_parse_t2star_space(value, expected):
    assert parse_t2star_space(value) == expected


@pytest.mark.parametrize(
    'value',
    [
        'func',
        'run',
        'boldref',
        'session:res-2',
        'NotATemplate',
        'fsaverage',
        'MNI152NLin6Asym:res-1:res-2',
    ],
)
def test_parse_t2star_space_invalid(value):
    with pytest.raises(ValueError, match='--t2star-space'):
        parse_t2star_space(value)


MAPS = np.array(
    [
        [0.02, 0.04, 0.03],
        [0.00, 0.05, 0.03],  # invalid in the first run
        [0.05, 0.00, 0.00],  # valid in one run only
    ]
)
WEIGHTS = (MAPS > 0).astype(float)


def test_combine_mean():
    combined, mask, metadata = combine_t2star_maps(MAPS, WEIGHTS, 'mean')
    np.testing.assert_allclose(combined, [0.03, 0.04, 0.0])
    assert mask.tolist() == [True, True, False]
    assert metadata == {'CombinationMethod': 'mean', 'NumberOfRuns': 3, 'MinimumValidRuns': 2}


def test_combine_weighted_mean():
    """Each run counts as much as its number of volumes, among the valid runs."""
    combined, mask, metadata = combine_t2star_maps(
        MAPS,
        WEIGHTS,
        'weighted-mean',
        n_volumes=[100, 300, 200],
    )
    np.testing.assert_allclose(combined, [0.2 / 6, 0.042, 0.0])
    assert mask.tolist() == [True, True, False]
    np.testing.assert_allclose(metadata['RunWeights'], [0.5, 1.5, 1.0])


def test_combine_partial_weights():
    """Resampled maps were multiplied by their masks: dividing undoes the edge blending."""
    combined, mask, _ = combine_t2star_maps([[0.5 * 0.04, 0.02]], [[0.5, 1.0]], 'mean')
    np.testing.assert_allclose(combined, [0.03])
    assert mask.all()

    # Less than half of the weight from valid voxels: the run does not count
    combined, _, _ = combine_t2star_maps([[0.4 * 0.04, 0.02]], [[0.4, 1.0]], 'mean')
    np.testing.assert_allclose(combined, [0.02])


@pytest.mark.parametrize(
    ('shape', 'weights_shape', 'method', 'n_volumes', 'match'),
    [
        ((3, 1), (3, 1), 'mean', None, 'two T2'),
        ((3, 2), (3, 1), 'mean', None, 'one shape'),
        ((3, 2), (3, 2), 'pca', None, 'Unknown method'),
        ((3, 2), (3, 2), 'weighted-mean', None, 'number of volumes'),
        ((3, 2), (3, 2), 'weighted-mean', [100], 'number of volumes'),
        ((3, 2), (3, 2), 'weighted-mean', [100, 0], 'at least one volume'),
    ],
)
def test_combine_errors(shape, weights_shape, method, n_volumes, match):
    with pytest.raises(ValueError, match=match):
        combine_t2star_maps(np.ones(shape), np.ones(weights_shape), method, n_volumes=n_volumes)


def test_fill_t2star_map():
    t2star, used = fill_t2star_map(
        np.array([0.02, 0.5 * 0.03, 0.0]),
        np.array([1.0, 0.5, 0.0]),
        np.array([0.07, 0.07, 0.5]),
    )
    np.testing.assert_allclose(t2star, [0.02, 0.03, 0.5])
    assert used.tolist() == [True, True, False]


def test_t2star_agreement():
    """Correlation ignores a shift between runs; the median difference shows it."""
    rng = np.random.default_rng(0)
    shared = rng.uniform(0.02, 0.06, size=50)
    maps = np.stack([shared, shared + 0.01, np.full(50, 0.03), shared], axis=1)
    weights = np.ones(maps.shape)
    weights[1:, 3] = 0
    agreement = t2star_agreement(maps, weights)
    np.testing.assert_allclose(agreement['correlation'][0, 1], 1.0)
    np.testing.assert_allclose(agreement['difference'][0, 1], 0.01)
    np.testing.assert_array_equal(agreement['difference'], agreement['difference'].T)
    # A constant map has no correlation, but a difference
    assert np.isnan(agreement['correlation'][0, 2])
    assert np.isfinite(agreement['difference'][0, 2])
    # One voxel in common: too few to compare
    assert np.isnan(agreement['difference'][0, 3])


def test_t2star_spread():
    spread, coverage = t2star_spread(MAPS, WEIGHTS)
    np.testing.assert_allclose(spread[:2], [0.01, 0.01 * np.sqrt(2)])
    assert np.isnan(spread[2])
    assert coverage.tolist() == [3, 2, 1]


def test_run_labels_same_name():
    """Without a difference between the names, the runs are labeled with them."""
    source = 'sub-01_ses-1_task-rest_bold.nii.gz'
    assert run_labels([source, source]) == ['sub-01_ses-1_task-rest'] * 2


def test_group_name_source_subjects():
    with pytest.raises(ValueError, match='more than one subject'):
        group_name_source(['sub-01_task-a_bold.nii.gz', 'sub-02_task-a_bold.nii.gz'])


ACQUISITION = acquisition_key([0.015, 0.03, 0.045], [2.0, 2.0, 2.0], 0.05)


@dataclasses.dataclass(frozen=True)
class _Run:
    run_inputs: RunInputs
    acquisition: tuple = ACQUISITION

    @property
    def bold_file(self):
        return self.run_inputs.bold_file

    name_source = bold_file


def _run_inputs(root, level='run', session='1', run='1', anat_session=None, templates=()):
    """RunInputs of a run coregistered at ``level``, with fake file names."""
    func = root / 'sub-01' / f'ses-{session}' / 'func'
    prefix = f'sub-01_ses-{session}_task-rest_run-{run}'
    boldrefs = {'run': str(func / f'{prefix}_desc-coreg_boldref.nii.gz')}
    if level == 'run':
        chain = (str(func / f'{prefix}_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt'),)
    else:
        shared = f'sub-01_ses-{session}' if level == 'session' else 'sub-01'
        boldrefs[level] = str(root / f'{shared}_space-{level}_boldref.nii.gz')
        chain = (
            str(func / f'{prefix}_from-run_to-{level}_mode-image_desc-coreg_xfm.txt'),
            str(root / f'{shared}_from-{level}_to-T1w_mode-image_xfm.txt'),
        )

    anat_label = f'_ses-{anat_session}' if anat_session else ''
    return RunInputs(
        bold_file=str(func / f'{prefix}_bold.nii.gz'),
        entities={'subject': '01', 'session': session, 'task': 'rest', 'run': run},
        coreg_chain=chain,
        boldrefs=boldrefs,
        anat={'t1w_preproc': str(root / f'sub-01{anat_label}_desc-preproc_T1w.nii.gz')},
        anat2std={t: str(root / f'from-T1w_to-{t}_xfm.h5') for t in templates},
        std2anat={t: str(root / f'from-{t}_to-T1w_xfm.h5') for t in templates},
    )


@pytest.mark.parametrize('level', ['session', 'subject'])
def test_t2star_transforms_shared_reference(tmp_path, level):
    """Only the run-to-session (or subject) transform is used, inverted on the way back."""
    run_inputs = _run_inputs(tmp_path, level=level)
    transforms = t2star_transforms(run_inputs, level)
    assert transforms.to_space == run_inputs.coreg_chain[:1]
    assert transforms.to_space_inverse == (False,)
    assert transforms.from_space == run_inputs.coreg_chain[:1]
    assert transforms.from_space_inverse == (True,)
    assert t2star_group_key(run_inputs, level) == run_inputs.boldrefs[level]


@pytest.mark.parametrize(
    ('level', 'space'),
    [('run', 'session'), ('run', 'subject'), ('session', 'subject'), ('subject', 'session')],
)
def test_t2star_transforms_undefined_reference(tmp_path, level, space):
    """The session and subject spaces need fMRIPrep to have defined them."""
    with pytest.raises(ValueError, match=f'--bold-coreg-level {space}'):
        t2star_transforms(_run_inputs(tmp_path, level=level), space)


@pytest.mark.parametrize('level', ['run', 'session'])
def test_t2star_transforms_anat(tmp_path, level):
    run_inputs = _run_inputs(tmp_path, level=level)
    chain = run_inputs.coreg_chain
    transforms = t2star_transforms(run_inputs, 'T1w')
    assert transforms.to_space == chain
    assert transforms.from_space == tuple(reversed(chain))
    assert transforms.from_space_inverse == (True,) * len(chain)
    assert t2star_group_key(run_inputs, 'T1w') == run_inputs.anat['t1w_preproc']


def test_t2star_transforms_template(tmp_path):
    """fMRIPrep's transform from the template is used, not the inverse of the other one."""
    template = 'MNI152NLin6Asym'
    run_inputs = _run_inputs(tmp_path, level='session', templates=[template])
    chain = run_inputs.coreg_chain
    transforms = t2star_transforms(run_inputs, template, {'res': '2'})
    assert transforms.to_space == (*chain, run_inputs.anat2std[template])
    assert transforms.to_space_inverse == (False, False, False)
    assert transforms.from_space == (run_inputs.std2anat[template], *reversed(chain))
    assert transforms.from_space_inverse == (False, True, True)
    assert t2star_group_key(run_inputs, template, {'res': '2'}) == 'sub-01'

    for missing in ('std2anat', 'anat2std'):
        with pytest.raises(ValueError, match='missing transform chain'):
            t2star_transforms(dataclasses.replace(run_inputs, **{missing: {}}), template)


@pytest.mark.parametrize('missing', ['coreg_chain', 'boldrefs', 'anat'])
def test_t2star_transforms_missing(tmp_path, missing):
    run_inputs = _run_inputs(tmp_path)
    empty = type(getattr(run_inputs, missing))()
    with pytest.raises(ValueError, match=r'Cannot combine the T2\* map'):
        t2star_transforms(dataclasses.replace(run_inputs, **{missing: empty}), 'anat')


def test_t2star_group_key_no_anat(tmp_path):
    run_inputs = dataclasses.replace(_run_inputs(tmp_path), anat={})
    with pytest.raises(ValueError, match='no anatomical reference'):
        t2star_group_key(run_inputs, 'T1w')


def test_plan_t2star_groups(tmp_path):
    """Runs are combined when they share the T2* space."""
    runs = [
        _Run(_run_inputs(tmp_path, 'session', session='1', run='1', anat_session='1')),
        _Run(_run_inputs(tmp_path, 'session', session='1', run='2', anat_session='1')),
        _Run(_run_inputs(tmp_path, 'session', session='2', run='1', anat_session='2')),
    ]
    groups = plan_t2star_groups(runs, 'session')
    assert [group.runs for group in groups] == [tuple(runs[:2]), (runs[2],)]
    first = runs[0].run_inputs
    assert groups[0].grid.fixed_image == first.boldrefs['session']
    assert groups[0].grid.keep_native
    assert groups[0].moving_image == first.boldrefs['run']

    # Sessions with their own anatomical reference are combined separately in it
    assert [len(group.runs) for group in plan_t2star_groups(runs, 'T1w')] == [2, 1]


def test_plan_t2star_groups_acquisitions(tmp_path):
    """Runs with different echo times are not combined."""
    other = acquisition_key([0.012, 0.03, 0.045], [2.0, 2.0, 2.0], 0.05)
    runs = [
        _Run(
            _run_inputs(tmp_path, 'session', run=str(i_run)),
            acquisition=other if i_run == 3 else ACQUISITION,
        )
        for i_run in range(1, 5)
    ]
    groups = plan_t2star_groups(runs, 'session')
    assert [len(group.runs) for group in groups] == [3, 1]

    # The combined maps of two groups cannot have the same name
    runs[3] = dataclasses.replace(runs[3], acquisition=other)
    with pytest.raises(ValueError, match='would have the same name'):
        plan_t2star_groups(runs, 'session')


def test_plan_t2star_groups_failures(tmp_path):
    """Every run missing what the T2* space needs is reported."""
    runs = [_Run(_run_inputs(tmp_path, run=run)) for run in ('1', '2')]
    with pytest.raises(ValueError, match='--bold-coreg-level session') as excinfo:
        plan_t2star_groups(runs, 'session')

    assert str(excinfo.value).count('coregistered the run at the run level') == 2


def test_plan_t2star_groups_lone_failure(tmp_path):
    """A run that misses what the T2* space needs is an error only if it has a partner."""
    pair = [_Run(_run_inputs(tmp_path, 'session', run=run)) for run in ('1', '2')]
    # Without the session reference, in a session of its own
    lone = _Run(_run_inputs(tmp_path, 'run', session='2'))
    groups = plan_t2star_groups([*pair, lone], 'session')
    assert [group.runs for group in groups] == [tuple(pair), (lone,)]
    assert groups[1].grid is None

    # Another run of its session could be combined with it, unless its acquisition differs
    partner = _Run(_run_inputs(tmp_path, 'session', session='2', run='2'))
    with pytest.raises(ValueError, match='--bold-coreg-level session'):
        plan_t2star_groups([*pair, lone, partner], 'session')

    other = acquisition_key([0.012, 0.03, 0.045], [2.0, 2.0, 2.0], 0.05)
    partner = dataclasses.replace(partner, acquisition=other)
    groups = plan_t2star_groups([*pair, lone, partner], 'session')
    assert [len(group.runs) for group in groups] == [2, 1, 1]

    # In the other spaces, runs of any session could be combined with it
    lone = _Run(dataclasses.replace(lone.run_inputs, coreg_chain=None))
    with pytest.raises(ValueError, match='no coregistration transforms'):
        plan_t2star_groups([*pair, lone], 'T1w')

    assert [group.runs for group in plan_t2star_groups([lone], 'T1w')] == [(lone,)]
