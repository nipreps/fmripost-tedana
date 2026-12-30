"""Tests for fmripost_tedana.utils.tedana_inputs."""

import json

import pytest

from fmripost_tedana.utils.tedana_inputs import (
    FileQuery,
    collect_tedana_inputs,
    combine_regressors,
    count_mixing_rows,
    drop_padded_rows,
    input_datasets,
    load_tedana_inputs,
    select_columns,
)

RUN = {
    'subject': '01',
    'session': None,
    'task': 'rest',
    'acquisition': None,
    'ceagent': None,
    'reconstruction': None,
    'direction': None,
    'run': None,
}


def _dataset(root, files):
    """Write a derivatives dataset with ``files`` (relative path: content)."""
    root.mkdir()
    (root / 'dataset_description.json').write_text(
        json.dumps({'Name': root.name, 'BIDSVersion': '1.10.0', 'DatasetType': 'derivative'}),
    )
    for relpath, content in files.items():
        path = root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    return root


@pytest.fixture
def fmriprep_dir(tmp_path):
    return _dataset(
        tmp_path / 'fmriprep',
        {
            'sub-01/func/sub-01_task-rest_space-boldref_T2starmap.nii.gz': '',
            'sub-01/func/sub-01_task-rest_space-MNI152NLin6Asym_T2starmap.nii.gz': '',
            'sub-01/func/sub-01_task-rest_desc-confounds_timeseries.tsv': (
                'trans_x\ttrans_y\tcsf\n0\t1\t2\n0\t1\t2\n'
            ),
        },
    )


@pytest.fixture
def aroma_dir(tmp_path):
    return _dataset(
        tmp_path / 'aroma',
        {
            'sub-01/func/sub-01_task-rest_model-AROMA_space-MNI152NLin6Asym_res-2_param-mixing_'
            'timeseries.tsv': '1\t2\n0.1\t0.2\n',
            'sub-01/func/sub-01_task-rest_model-AROMA_space-MNI152NLin6Asym_res-2_param-metrics_'
            'timeseries.tsv': 'a\n1\n',
        },
    )


def _inputs(tmp_path, text):
    path = tmp_path / 'inputs.yml'
    path.write_text(text)
    return load_tedana_inputs(path)


def test_defaults():
    """By default, fMRIPrep's T2* map and confounds are used."""
    inputs = load_tedana_inputs()
    assert inputs.t2star.dataset == 'preprocessed'
    assert inputs.mixing is None
    assert inputs.tree is None
    assert list(inputs.external_regressors) == ['confounds']
    assert input_datasets(inputs) == []


def test_override(tmp_path):
    """Entries left out keep their default, and entries set to null are not used."""
    inputs = _inputs(
        tmp_path,
        'name: test\n'
        't2star: null\n'
        'tree: meica\n'
        'mixing:\n'
        '  dataset: aroma\n'
        '  query: {model: AROMA, param: mixing, suffix: timeseries, extension: .tsv, res: "2"}\n',
    )
    assert inputs.name == 'test'
    assert inputs.t2star is None
    assert inputs.tree == 'meica'
    assert list(inputs.external_regressors) == ['confounds']
    assert input_datasets(inputs) == ['aroma']
    # Short entity names are expanded
    assert inputs.mixing.alternatives()[0]['resolution'] == '2'


@pytest.mark.parametrize(
    'text',
    [
        'unknown: 1\n',
        't2star: {query: {suffix: T2starmap}}\n',
        'external_regressors: {confounds: {dataset: preprocessed, query: {}, other: 1}}\n',
        # Not valid YAML
        't2star: {dataset: preprocessed\n',
    ],
)
def test_invalid(tmp_path, text):
    with pytest.raises(ValueError, match='Invalid tedana inputs file'):
        _inputs(tmp_path, text)


def test_collect(tmp_path, fmriprep_dir, aroma_dir):
    inputs = _inputs(
        tmp_path,
        'mixing:\n'
        '  dataset: aroma\n'
        '  query: {space: MNI152NLin6Asym, model: AROMA, param: mixing, suffix: timeseries}\n'
        'external_regressors:\n'
        '  confounds:\n'
        '    dataset: preprocessed\n'
        '    query: {datatype: func, desc: confounds, suffix: timeseries, extension: .tsv}\n'
        "    columns: ['^trans_.*$']\n",
    )
    found = collect_tedana_inputs(
        inputs,
        RUN,
        fmriprep_dirs=[fmriprep_dir],
        datasets={'aroma': aroma_dir},
    )
    # fMRIPrep's T2* map in the BOLD reference, not in a template
    assert found.t2star.endswith('sub-01_task-rest_space-boldref_T2starmap.nii.gz')
    assert found.t2star_dataset == 'preprocessed'
    assert found.mixing.endswith(
        '_model-AROMA_space-MNI152NLin6Asym_res-2_param-mixing_timeseries.tsv'
    )
    ((confounds, columns),) = found.external_regressors.values()
    assert confounds.endswith('sub-01_task-rest_desc-confounds_timeseries.tsv')
    assert columns == ['^trans_.*$']


def test_collect_fmriprep_26(tmp_path):
    """fMRIPrep 26.0 writes the T2* map in space-run, not space-boldref."""
    fmriprep_dir = _dataset(
        tmp_path / 'fmriprep26',
        {
            'sub-01/func/sub-01_task-rest_space-run_T2starmap.nii.gz': '',
            'sub-01/func/sub-01_task-rest_space-T1w_T2starmap.nii.gz': '',
        },
    )
    found = collect_tedana_inputs(
        load_tedana_inputs(),
        RUN,
        fmriprep_dirs=[fmriprep_dir],
        datasets={},
    )
    assert found.t2star.endswith('sub-01_task-rest_space-run_T2starmap.nii.gz')


def test_collect_missing(tmp_path, fmriprep_dir, aroma_dir):
    """A missing T2* map is left out, but a missing mixing matrix is an error."""
    inputs = _inputs(
        tmp_path,
        'mixing: {dataset: aroma, query: {param: nothing, suffix: timeseries}}\n',
    )
    other_run = {**RUN, 'task': 'other'}
    with pytest.raises(ValueError, match='No mixing file was found'):
        collect_tedana_inputs(
            inputs,
            other_run,
            fmriprep_dirs=[fmriprep_dir],
            datasets={'aroma': aroma_dir},
        )

    found = collect_tedana_inputs(
        load_tedana_inputs(),
        other_run,
        fmriprep_dirs=[fmriprep_dir],
        datasets={},
    )
    assert found.t2star is None
    assert found.missing_regressors == ('confounds',)


def test_collect_errors(tmp_path, fmriprep_dir, aroma_dir):
    # Two files match: the query must select one
    inputs = _inputs(tmp_path, 'mixing: {dataset: aroma, query: {suffix: timeseries}}\n')
    with pytest.raises(ValueError, match='More than one file matches'):
        collect_tedana_inputs(
            inputs,
            RUN,
            fmriprep_dirs=[fmriprep_dir],
            datasets={'aroma': aroma_dir},
        )

    # The dataset must be given
    with pytest.raises(ValueError, match='was not given'):
        collect_tedana_inputs(inputs, RUN, fmriprep_dirs=[fmriprep_dir], datasets={})

    # The columns must be in the file
    inputs = _inputs(
        tmp_path,
        'external_regressors:\n'
        '  confounds:\n'
        '    dataset: preprocessed\n'
        '    query: {datatype: func, desc: confounds, suffix: timeseries, extension: .tsv}\n'
        '    columns: [white_matter]\n',
    )
    with pytest.raises(ValueError, match='"white_matter" is not in'):
        collect_tedana_inputs(inputs, RUN, fmriprep_dirs=[fmriprep_dir], datasets={})


def test_file_query_alternatives():
    query = FileQuery(dataset='preprocessed', query=[{'res': '2'}, {'den': '91k'}])
    assert query.alternatives() == [{'resolution': '2'}, {'density': '91k'}]


def test_select_columns():
    columns = ['trans_x', 'trans_y', 'csf', 'csf_derivative1']
    assert select_columns(columns, ['csf', '^trans_.*$'], source='x') == [
        'csf',
        'trans_x',
        'trans_y',
    ]
    with pytest.raises(ValueError, match='No column of x matches'):
        select_columns(columns, ['^rot_.*$'], source='x')


def test_combine_regressors(tmp_path, monkeypatch):
    import pandas as pd

    monkeypatch.chdir(tmp_path)
    (tmp_path / 'a.tsv').write_text('trans_x\tcsf\n0\tn/a\n1\t2\n')
    (tmp_path / 'b.tsv').write_text('aroma_1\taroma_2\n3\t4\n5\t6\n')
    out_file = combine_regressors(
        [str(tmp_path / 'a.tsv'), str(tmp_path / 'b.tsv')],
        [['^trans_.*$'], None],
        ['confounds', 'aroma'],
    )
    combined = pd.read_table(out_file)
    assert list(combined.columns) == ['trans_x', 'aroma_1', 'aroma_2']
    assert combined['aroma_2'].tolist() == [4, 6]

    (tmp_path / 'c.tsv').write_text('trans_x\n0\n')
    with pytest.raises(ValueError, match='different numbers of rows'):
        combine_regressors(
            [str(tmp_path / 'a.tsv'), str(tmp_path / 'c.tsv')],
            [None, None],
            ['a', 'c'],
        )

    (tmp_path / 'd.tsv').write_text('trans_x\n0\n1\n')
    with pytest.raises(ValueError, match='more than one file'):
        combine_regressors(
            [str(tmp_path / 'a.tsv'), str(tmp_path / 'd.tsv')],
            [None, None],
            ['a', 'd'],
        )


@pytest.mark.parametrize('n_padded', [0, 2])
def test_drop_padded_rows(tmp_path, monkeypatch, n_padded):
    """The rows of zeros that pad the beginning are dropped, and the others are unchanged."""
    mixing = tmp_path / 'mixing.tsv'
    # Zeros in some components or in later rows are not padding
    rows = ['0.0\t0.12345678901234567', '-1e-3\t0.5', '0.0\t0.0', '0.25\t0.0']
    mixing.write_text('\n'.join(['1\t2', *['0.0\t0.0'] * n_padded, *rows]) + '\n')
    assert count_mixing_rows(mixing) == (n_padded + 4, n_padded)

    out_dir = tmp_path / 'out'
    out_dir.mkdir()
    monkeypatch.chdir(out_dir)
    out_file = drop_padded_rows(str(mixing))
    assert out_file == str(out_dir / 'mixing.tsv')
    assert (out_dir / 'mixing.tsv').read_text().splitlines() == ['1\t2', *rows]
    assert count_mixing_rows(mixing) == (n_padded + 4, n_padded)
