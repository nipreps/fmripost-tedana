"""Tests for combining T2* maps across runs (``--combine-t2star``)."""

import dataclasses
import json
import shutil

import nibabel as nb
import numpy as np
import pytest
from fmripost.workflows.resampling import TargetGrid

from fmripost_tedana import config
from fmripost_tedana.utils.docs import mock_config
from fmripost_tedana.utils.t2star import T2StarGroup, T2StarTransforms


@dataclasses.dataclass(frozen=True)
class _Run:
    name_source: str
    n_volumes: int
    skip_vols: int = 2
    mem_gb: dict = dataclasses.field(default_factory=lambda: {'filesize': 0.1})


def _save(data, path, dtype='float32'):
    img = nb.Nifti1Image(np.asarray(data, dtype=dtype), np.diag([2.0, 2.0, 2.0, 1.0]))
    img.to_filename(path)
    return str(path)


@pytest.mark.parametrize('method', ['mean', 'weighted-mean'])
def test_combine_t2star_wf(tmp_path, method):
    """The combined map is written in the T2* space, and replaces each run's T2*."""
    from fmripost_tedana.workflows.t2star import init_combine_t2star_wf

    shape = (6, 6, 6)
    run_t2star = [0.03, 0.04, 0.056]
    maps, masks = [], []
    fmriprep = tmp_path / 'fmriprep'
    fmriprep.mkdir()
    for i_run, value in enumerate(run_t2star):
        t2star = np.full(shape, value)
        mask = np.ones(shape, dtype='uint8')
        # Outside the brain in every run, and voxels whose fit failed in all runs but one
        mask[0] = 0
        if i_run > 0:
            t2star[1] = 0.5 if i_run == 1 else 0.001

        # Whatever the units: tedana takes milliseconds as well
        scale = 1000 if i_run == 1 else 1
        maps.append(_save(t2star * scale, fmriprep / f't2star{i_run}.nii.gz'))
        masks.append(_save(mask, tmp_path / f'mask{i_run}.nii.gz', dtype='uint8'))

    reference = _save(np.ones(shape), tmp_path / 'reference.nii.gz')
    coreg = tmp_path / 'coreg.txt'
    coreg.write_text(
        (
            '#Insight Transform File V1.0\n'
            '#Transform 0\n'
            'Transform: AffineTransform_double_3_3\n'
            'Parameters: 1 0 0 0 1 0 0 0 1 0 0 0\n'
            'FixedParameters: 0 0 0\n'
        ),
    )
    identity = T2StarTransforms((str(coreg),), (False,), (str(coreg),), (True,))
    group = T2StarGroup(
        key=reference,
        runs=tuple(
            _Run(
                name_source=f'/data/sub-01/ses-1/func/sub-01_ses-1_task-{task}_bold.nii.gz',
                n_volumes=n_volumes,
            )
            for task, n_volumes in (('a', 102), ('b', 102), ('c', 202))
        ),
        transforms=(identity,) * 3,
        grid=TargetGrid(fixed_image=reference),
        moving_image=reference,
    )

    with mock_config():
        config.execution.output_dir = tmp_path / 'out'
        config.execution.dataset_links = {'fmriprep': fmriprep}
        wf = init_combine_t2star_wf(
            group=group,
            space='session',
            spec={},
            method=method,
            name='combine_t2star_wf',
        )
        wf.base_dir = str(tmp_path / 'work')
        for i_run in range(3):
            setattr(wf.inputs.inputnode, f't2star_{i_run}', maps[i_run])
            setattr(wf.inputs.inputnode, f'bold_mask_{i_run}', masks[i_run])

        result = wf.run()

    expected = np.average(run_t2star, weights=[1, 1, 2 if method == 'weighted-mean' else 1])
    func_dir = tmp_path / 'out' / 'sub-01' / 'ses-1' / 'func'
    stem = 'sub-01_ses-1_space-session'
    combined = nb.load(func_dir / f'{stem}_desc-combined_T2starmap.nii.gz').get_fdata()
    np.testing.assert_allclose(combined[2:], expected, rtol=1e-5)
    np.testing.assert_array_equal(combined[:2], 0)
    mask = nb.load(func_dir / f'{stem}_desc-combinedT2star_mask.nii.gz').get_fdata()
    np.testing.assert_array_equal(mask, combined > 0)

    metadata = json.loads((func_dir / f'{stem}_desc-combined_T2starmap.json').read_text())
    assert metadata['CombinationMethod'] == method
    assert metadata['Units'] == 's'
    assert metadata['Sources'] == [f'bids:fmriprep:t2star{i_run}.nii.gz' for i_run in range(3)]
    if method == 'weighted-mean':
        # Without the non-steady-state volumes
        np.testing.assert_allclose(metadata['RunWeights'], [0.75, 0.75, 1.5])

    figures = tmp_path / 'out' / 'sub-01' / 'ses-1' / 'figures'
    for desc in ('Combined', 'Similarity', 'Spread', 'Coverage'):
        assert (figures / f'{stem}_desc-t2star{desc}_T2starmap.svg').is_file()

    nodes = {node.name: node for node in result.nodes()}
    for i_run, (own, failed) in enumerate(zip(run_t2star, (0.03, 0.5, 0.001), strict=True)):
        filled = nb.load(nodes[f'fill_t2star_{i_run}'].result.outputs.out_file)
        np.testing.assert_allclose(filled.affine, nb.load(maps[i_run]).affine)
        filled = filled.get_fdata()
        np.testing.assert_allclose(filled[2:], expected, rtol=1e-5)
        # The run's own T2* where the combined map is undefined
        np.testing.assert_allclose(filled[0], own, rtol=1e-5)
        np.testing.assert_allclose(filled[1], failed, rtol=1e-5)


def test_combine_t2star_wf_native_grid(tmp_path):
    """Each direction has its own transforms, on a grid at the resolution of the BOLD data."""
    from fmripost_tedana.workflows.t2star import init_combine_t2star_wf

    files = {}
    for name in ('coreg.txt', 'to_std.h5', 'from_std.h5'):
        (tmp_path / name).touch()
        files[name] = str(tmp_path / name)

    coreg, to_std, from_std = files.values()
    transforms = T2StarTransforms(
        to_space=(coreg, to_std),
        to_space_inverse=(False, False),
        from_space=(from_std, coreg),
        from_space_inverse=(False, True),
    )
    image = _save(np.ones((2, 2, 2)), tmp_path / 'image.nii.gz')
    runs = tuple(
        _Run(name_source=f'/data/sub-01/func/sub-01_task-{task}_bold.nii.gz', n_volumes=10)
        for task in 'ab'
    )
    group = T2StarGroup(
        key='sub-01',
        runs=runs,
        transforms=(transforms, transforms),
        grid=TargetGrid(fixed_image=image, keep_native=True, fov_mask=image),
        moving_image=image,
    )
    with mock_config():
        wf = init_combine_t2star_wf(
            group=group,
            space='MNI152NLin2009cAsym',
            spec={},
            method='mean',
            name='combine_t2star_wf',
        )

    assert wf.get_node('t2star_ref').inputs.keep_native is True
    assert wf.get_node('t2star_ref').inputs.fov_mask == image
    to_space = wf.get_node('weight_to_space_1').inputs
    assert (to_space.transforms, to_space.inverse) == ([coreg, to_std], [False, False])
    to_run = wf.get_node('combined_map_to_run_0').inputs
    assert (to_run.transforms, to_run.inverse) == ([from_std, coreg], [False, True])


def test_t2star_interfaces_check_inputs(tmp_path):
    """Maps on different grids, and missing maps or labels, are refused."""
    from fmripost_tedana.interfaces.t2star import (
        CombineT2StarMaps,
        FillT2StarMap,
        MapRPT,
        MaskT2StarMap,
        T2StarSimilarityRPT,
    )

    small = _save(np.full((2, 2, 2), 0.03), tmp_path / 'small.nii.gz')
    large = _save(np.full((3, 3, 3), 0.03), tmp_path / 'large.nii.gz')
    # The same shape, at another position
    img = nb.load(small)
    affine = img.affine.copy()
    affine[0, 3] += 2
    shifted = str(tmp_path / 'shifted.nii.gz')
    nb.Nifti1Image(img.get_fdata(), affine).to_filename(shifted)
    for interface, match in (
        (MaskT2StarMap(t2star_map=small, mask=large), 'not on the grid'),
        (MaskT2StarMap(t2star_map=small, mask=shifted), 'not on the grid'),
        (
            FillT2StarMap(combined=small, weight=small, run_t2star=large, mask=large),
            'not on the grid',
        ),
        (
            FillT2StarMap(combined=shifted, weight=small, run_t2star=small, mask=small),
            'not on the grid',
        ),
        (
            FillT2StarMap(combined=small, weight=shifted, run_t2star=small, mask=small),
            'not on the grid',
        ),
        (
            FillT2StarMap(combined=small, weight=small, run_t2star=small, mask=shifted),
            'not on the grid',
        ),
        (
            CombineT2StarMaps(t2star_maps=[small, large], weights=[small, small], method='mean'),
            'not on the grid',
        ),
        (
            CombineT2StarMaps(t2star_maps=[small, small], weights=[small], method='mean'),
            'one weight map',
        ),
        (
            T2StarSimilarityRPT(
                t2star_maps=[small, small],
                weights=[small, small],
                run_labels=['run-1'],
            ),
            'one run label',
        ),
    ):
        with pytest.raises(ValueError, match=match):
            interface.run(cwd=str(tmp_path))

    # A map without any voxel to show, and too many runs to print their values
    empty = _save(np.zeros((3, 3, 3)), tmp_path / 'empty.nii.gz')
    result = MapRPT(in_file=large, mask=empty, underlay=large).run(cwd=str(tmp_path))
    assert result.outputs.out_report == str(tmp_path / 'map.svg')
    result = T2StarSimilarityRPT(
        t2star_maps=[small] * 13,
        weights=[_save(np.zeros((2, 2, 2)), tmp_path / 'weight.nii.gz')] * 13,
        run_labels=[f'run-{i_run}' for i_run in range(13)],
    ).run(cwd=str(tmp_path))
    assert result.outputs.out_report == str(tmp_path / 't2star_similarity.svg')


def test_t2star_units_in_brain(tmp_path):
    """The units are told from the brain, whatever the values outside of it."""
    from fmripost_tedana.interfaces.t2star import FillT2StarMap, MaskT2StarMap

    brain = np.zeros((6, 6, 6))
    brain[:2] = 1
    mask = _save(brain, tmp_path / 'mask.nii.gz', dtype='uint8')
    # Milliseconds in the brain, but a median below 1 over the whole map
    t2star = _save(np.where(brain, 30, 0.5), tmp_path / 't2star.nii.gz')
    result = MaskT2StarMap(t2star_map=t2star, mask=mask).run(cwd=str(tmp_path))
    masked = nb.load(result.outputs.out_file).get_fdata()
    np.testing.assert_allclose(masked, 0.03 * brain, rtol=1e-6)

    # The run's own T2* is kept in seconds where there is no combined T2*
    empty = _save(np.zeros(brain.shape), tmp_path / 'empty.nii.gz')
    result = FillT2StarMap(
        combined=empty,
        weight=empty,
        run_t2star=t2star,
        mask=mask,
    ).run(cwd=str(tmp_path))
    filled = nb.load(result.outputs.out_file).get_fdata()
    np.testing.assert_allclose(filled[:2], 0.03, rtol=1e-6)


def _echoes(tmp_path, t2star=0.03, n_volumes=8):
    """Write three echoes that decay with ``t2star``, and a brain mask."""
    rng = np.random.default_rng(0)
    shape = (8, 8, 8)
    s0 = rng.uniform(900, 1100, size=(*shape, 1)) * (1 + 0.01 * rng.normal(size=n_volumes))
    echo_times = [0.015, 0.03, 0.045]
    files = []
    for i_echo, echo_time in enumerate(echo_times, start=1):
        img = nb.Nifti1Image(
            (s0 * np.exp(-echo_time / t2star)).astype('float32'),
            np.diag([2, 2, 2, 1]),
        )
        img.header['pixdim'][4] = 2.0
        img.header.set_xyzt_units('mm', 'sec')
        img.to_filename(tmp_path / f'echo-{i_echo}_bold.nii.gz')
        files.append(str(tmp_path / f'echo-{i_echo}_bold.nii.gz'))

    return files, echo_times, _save(np.ones(shape), tmp_path / 'mask.nii.gz', dtype='uint8')


def test_t2smap(tmp_path):
    """T2* is estimated with tedana's t2smap, in seconds."""
    from fmripost_tedana.interfaces.tedana import T2SMap

    files, echo_times, mask = _echoes(tmp_path)
    result = T2SMap(
        in_files=files,
        echo_times=echo_times,
        mask=mask,
        dummy_scans=2,
        fittype='loglin',
    ).run(cwd=str(tmp_path))
    np.testing.assert_allclose(nb.load(result.outputs.t2star).get_fdata(), 0.03, rtol=1e-2)

    with pytest.raises(ValueError, match='2 echo times'):
        T2SMap(in_files=files, echo_times=echo_times[:2], mask=mask).run(cwd=str(tmp_path))


def _add_run(*dirs):
    """Copy the only run of each dataset as a second run."""
    for root in dirs:
        func_dir = root / 'sub-01' / 'func'
        for path in sorted(func_dir.glob('sub-01_task-rest_*')):
            name = path.name.removeprefix('sub-01_task-rest_')
            shutil.copy(path, func_dir / f'sub-01_task-rest_run-2_{name}')
            path.rename(func_dir / f'sub-01_task-rest_run-1_{name}')

    config.execution.bids_database_dir = None
    config.execution._layout = None
    config.execution.init()


def _connections(workflow, source, target):
    return sorted(
        connection
        for u, v, data in workflow._graph.edges(data=True)
        if u.name == source and v.name == target
        for connection in data['connect']
    )


RUNS = ('run_1', 'run_2')


@pytest.fixture
def combine_t2star(monkeypatch):
    """Combine the T2* maps, with the settings of a mock run."""
    with mock_config():
        monkeypatch.setattr(config.workflow, 'combine_t2star', 'mean')
        monkeypatch.setattr(config.workflow, 't2star_space', 'T1w')
        yield


@pytest.mark.usefixtures('combine_t2star')
def test_single_subject_wf_collected_t2star(monkeypatch):
    """fMRIPrep's T2* maps are combined, and tedana is given the combined map."""
    from fmripost_tedana.workflows.base import init_single_subject_wf

    func_dir = config.execution.bids_dir / 'sub-01' / 'func'
    shutil.copy(
        func_dir / 'sub-01_task-rest_desc-brain_mask.nii.gz',
        func_dir / 'sub-01_task-rest_space-boldref_T2starmap.nii.gz',
    )
    _add_run(config.execution.bids_dir)
    monkeypatch.setattr(config.workflow, 'denoise_method', ['nonaggr'])
    wf = init_single_subject_wf('01')

    combine_wf = wf.get_node('combine_t2star_0_wf')
    names = wf.list_node_names()
    assert not [name for name in names if 't2smap' in name]
    for i_run, run in enumerate(RUNS):
        run_wf = wf.get_node(f'single_run_task_rest_{run}_wf')
        label = run.replace('_', '-')
        t2star = getattr(combine_wf.inputs.inputnode, f't2star_{i_run}')
        assert t2star.endswith(f'sub-01_task-rest_{label}_space-boldref_T2starmap.nii.gz')
        assert _connections(wf, combine_wf.name, run_wf.name) == [
            (f'outputnode.t2star_{i_run}', 'inputnode.t2star'),
        ]
        assert _connections(run_wf, 'inputnode', 'tedana_wf') == [('t2star', 'inputnode.t2star')]
        tedana_wf = run_wf.get_node('tedana_wf')
        assert _connections(tedana_wf, 'inputnode', 'tedana').count(('t2star', 't2smap')) == 1
        assert tedana_wf.get_node('ds_s0') is None

    desc = wf.visit_desc()
    assert desc.count('The T2* maps of the runs were then combined') == 1
    assert 'T2* map combined across runs' in ' '.join(desc.split())
    # The single graph can be flattened: no workflow depends on itself
    wf._generate_flatgraph()


@pytest.mark.usefixtures('combine_t2star')
@pytest.mark.parametrize('rebuild', [False, True])
def test_single_subject_wf_estimated_t2star(tmp_path, monkeypatch, rebuild):
    """T2* is estimated in each run before tedana, with echoes that are generated once."""
    from fmripost_tedana.workflows import outputs
    from fmripost_tedana.workflows.base import init_single_subject_wf

    from .test_base import _raw_without_preprocessed_echoes

    _raw_without_preprocessed_echoes(tmp_path)
    _add_run(config.execution.bids_dir, config.execution.derivatives['fmriprep'])
    monkeypatch.setattr(config.workflow, 'combine_t2star', 'weighted-mean')
    monkeypatch.setattr(outputs, 'REBUILD_FROM_RAW_ECHOES', rebuild)
    wf = init_single_subject_wf('01')

    combine_wf = wf.get_node('combine_t2star_0_wf')
    assert combine_wf.get_node('combine').inputs.n_volumes == [10, 10]
    for i_run, run in enumerate(RUNS):
        t2star_wf = wf.get_node(f'run_t2star_task_rest_{run}_wf')
        run_wf = wf.get_node(f'single_run_task_rest_{run}_wf')
        assert t2star_wf.get_node('raw_echoes_wf') is not None
        assert t2star_wf.get_node('ds_run_t2star').inputs.desc == 'run'
        assert run_wf.get_node('raw_echoes_wf') is None
        assert _connections(wf, t2star_wf.name, combine_wf.name) == [
            ('outputnode.t2star', f'inputnode.t2star_{i_run}'),
        ]
        assert _connections(wf, t2star_wf.name, run_wf.name) == [
            ('outputnode.bold_minimal', 'inputnode.bold_minimal'),
            ('outputnode.echo_files', 'inputnode.echo_files'),
        ]
        assert _connections(run_wf, 'inputnode', 'tedana_wf') == [
            ('echo_files', 'inputnode.echo_files'),
            ('t2star', 'inputnode.t2star'),
        ]

    desc = ' '.join(wf.visit_desc().split())
    steps = (
        'echoes were generated from the raw data',
        'T2* was estimated in each voxel',
        'The T2* maps of the runs were then combined',
        'T2* map combined across runs',
    )
    positions = [desc.index(step) for step in steps]
    assert positions == sorted(positions)
    wf._generate_flatgraph()


@pytest.mark.usefixtures('combine_t2star')
def test_single_subject_wf_estimated_t2star_preprocessed_echoes(monkeypatch):
    """fMRIPrep's echoes are used as they are to estimate T2*."""
    from fmripost_tedana.workflows.base import init_single_subject_wf

    _add_run(config.execution.bids_dir)
    monkeypatch.setattr(config.workflow, 'interpolate_failing_voxels', True)
    wf = init_single_subject_wf('01')
    t2smap = wf.get_node('run_t2star_task_rest_run_1_wf.t2smap').inputs
    run_wf = wf.get_node('single_run_task_rest_run_1_wf')
    assert len(t2smap.in_files) == 3
    assert run_wf.get_node('tedana_wf.inputnode').inputs.echo_files == t2smap.in_files
    assert t2smap.interpolate_failing_voxels is True
    assert 'T2* was interpolated' in wf.visit_desc()


@pytest.mark.usefixtures('combine_t2star')
def test_single_subject_wf_lone_run(monkeypatch):
    """A run with no other run to combine with keeps its own T2* map, with a warning."""
    from fmripost_tedana.workflows.base import init_single_subject_wf

    wf = init_single_subject_wf('01')
    assert not [name for name in wf.list_node_names() if 'combine_t2star' in name]
    assert wf.get_node('single_run_task_rest_wf.tedana_wf.ds_s0') is not None

    monkeypatch.setattr(config.workflow, 'err_on_warn', True)
    with pytest.raises(RuntimeError, match='no other run shares'):
        init_single_subject_wf('01')


@pytest.mark.usefixtures('combine_t2star')
@pytest.mark.parametrize('known', [False, True])
def test_single_subject_wf_readout_time(monkeypatch, known):
    """Runs whose readout times are unknown are combined, with a warning."""
    from fmripost_tedana.workflows import base

    _add_run(config.execution.bids_dir)
    metadata = base._bold_metadata

    def _metadata(bold_file):
        found = {**metadata(bold_file), 'TotalReadoutTime': 0.05}
        if not known:
            found.pop('TotalReadoutTime')

        return found

    monkeypatch.setattr(base, '_bold_metadata', _metadata)
    messages = []
    monkeypatch.setattr(
        'fmripost_tedana.workflows.runs.warn_or_raise',
        messages.append,
    )
    wf = base.init_single_subject_wf('01')
    assert wf.get_node('combine_t2star_0_wf') is not None
    warned = [message for message in messages if 'TotalReadoutTime' in message]
    assert len(warned) == (0 if known else 1)
    if warned:
        assert 'run-1' in warned[0]
        assert 'run-2' in warned[0]


@pytest.mark.usefixtures('combine_t2star')
def test_t2star_references(monkeypatch):
    """The transforms to a template T2* space are collected, even if it is not an output."""
    from fmripost_tedana.utils.t2star import t2star_references

    assert t2star_references() == []
    monkeypatch.setattr(config.workflow, 't2star_space', 'MNI152NLin6Asym:res-2')
    assert t2star_references() == [('MNI152NLin6Asym', {'res': '2'})]
    monkeypatch.setattr(config.workflow, 'combine_t2star', None)
    assert t2star_references() == []
