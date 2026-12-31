# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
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
"""Tests for the command-line parser."""

import pytest

from fmripost_tedana.cli.parser import _build_parser


def _parse(tmp_path, *args):
    return _build_parser().parse_args([str(tmp_path), str(tmp_path / 'out'), 'participant', *args])


def test_bids_filter_file(tmp_path):
    from bids.layout import Query

    filter_file = tmp_path / 'filters.json'
    filter_file.write_text('{"task": "rest", "run": 1, "acquisition": null, "echo": "*"}')
    opts = _parse(tmp_path, '--bids-filter-file', str(filter_file))
    assert opts.bids_filters == {
        'task': 'rest',
        'run': 1,
        'acquisition': Query.NONE,
        'echo': Query.ANY,
    }


def test_bids_filter_file_lists(tmp_path):
    """``null`` and ``"*"`` inside lists are converted to ``Query`` values too."""
    from bids.layout import Query

    filter_file = tmp_path / 'filters.json'
    filter_file.write_text('{"run": [1, "*"], "session": ["01", null]}')
    filters = _parse(tmp_path, '--bids-filter-file', str(filter_file)).bids_filters
    assert filters == {'run': [1, Query.ANY], 'session': ['01', Query.NONE]}
    assert filters['run'][1] is Query.ANY
    assert filters['session'][1] is Query.NONE


@pytest.mark.parametrize(('value', 'expected'), [('0', 0), ('4', 4)])
def test_dummy_scans(tmp_path, value, expected):
    assert _parse(tmp_path, '--dummy-scans', value).dummy_scans == expected


@pytest.mark.parametrize('value', ['-1', 'two', '1.5'])
def test_dummy_scans_invalid(tmp_path, value):
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--dummy-scans', value)


def test_tedana_defaults(tmp_path):
    """The tedana options default to the values the config uses."""
    from fmripost_tedana import config

    opts = _parse(tmp_path)
    for name in (
        'masktype',
        'fittype',
        'interpolate_failing_voxels',
        'combmode',
        'tedpca',
        'tree',
        'n_independent_echos',
        'ica_method',
        'n_robust_runs',
        'maxit',
        'maxrestart',
        'tedort',
        'denoise_method',
        'gscontrol',
        'png_cmap',
        'backend',
    ):
        assert getattr(opts, name) == getattr(config.workflow, name), name


def test_tedana_defaults_match_tedana(tmp_path):
    """The tedana options default to tedana's own defaults, except the T2* fit.

    ``--fittype`` defaults to fMRIPrep's ``--me-t2s-fit-method``, so that fMRIPrep's
    T2* map is used.
    """
    import inspect

    from tedana.workflows import tedana_workflow

    opts = _parse(tmp_path)
    assert opts.fittype == 'curvefit'
    defaults = inspect.signature(tedana_workflow).parameters
    for name in (
        'masktype',
        'interpolate_failing_voxels',
        'combmode',
        'tedpca',
        'tree',
        'n_independent_echos',
        'ica_method',
        'n_robust_runs',
        'maxit',
        'maxrestart',
        'tedort',
        'png_cmap',
        'backend',
    ):
        assert getattr(opts, name) == defaults[name].default, name


def test_new_tedana_options(tmp_path):
    opts = _parse(
        tmp_path,
        '--masktype',
        'dropout',
        'decay',
        '--interpolate-failing-voxels',
        '--n-independent-echos',
        '2',
        '--ica-method',
        'robustica',
        '--n-robust-runs',
        '50',
        '--backend',
        'auto',
    )
    assert opts.masktype == ['dropout', 'decay']
    assert opts.interpolate_failing_voxels is True
    assert opts.n_independent_echos == 2
    assert opts.ica_method == 'robustica'
    assert opts.n_robust_runs == 50
    assert opts.backend == 'auto'


@pytest.mark.parametrize(
    'args',
    [
        ('--n-robust-runs', '4'),
        ('--n-robust-runs', '501'),
        ('--n-robust-runs', 'many'),
        ('--n-independent-echos', '0'),
        ('--ica-method', 'infomax'),
        ('--masktype', 'all'),
        ('--backend', 'gpu'),
    ],
)
def test_new_tedana_options_invalid(tmp_path, args):
    with pytest.raises(SystemExit):
        _parse(tmp_path, *args)


def test_tedana_options(tmp_path):
    opts = _parse(
        tmp_path,
        '--fittype',
        'curvefit',
        '--tree',
        'meica',
        '--maxit',
        '100',
        '--tedort',
        '--denoising-method',
        'aggr',
        'orthaggr',
        '--gscontrol',
        'mir',
        'gsr',
    )
    assert opts.fittype == 'curvefit'
    assert opts.tree == 'meica'
    assert opts.maxit == 100
    assert opts.tedort is True
    assert opts.denoise_method == ['aggr', 'orthaggr']
    assert opts.gscontrol == ['mir', 'gsr']


def test_force(tmp_path):
    """--force takes fMRIPrep's form, with the choices of fMRIPost-tedana."""
    assert _parse(tmp_path).force == []
    assert _parse(tmp_path, '--force', 'resample').force == ['resample']
    assert _parse(tmp_path, '--force', 'resample', 'slicetiming', 'fmap-jacobian').force == [
        'resample',
        'slicetiming',
        'fmap-jacobian',
    ]
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--force', 'bbr')

    with pytest.raises(SystemExit):
        _parse(tmp_path, '--force-resample')


def test_ignore(tmp_path):
    """--ignore takes fMRIPrep's form, with the steps fMRIPost-tedana can apply."""
    assert _parse(tmp_path).ignore == []
    assert _parse(tmp_path, '--ignore', 'slicetiming', 'fmap-jacobian').ignore == [
        'slicetiming',
        'fmap-jacobian',
    ]
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--ignore', 'fieldmaps')


@pytest.mark.parametrize(
    ('value', 'expected'),
    [('start', 0.0), ('middle', 0.5), ('0.25', 0.25), ('1', 1.0)],
)
def test_slice_time_ref(tmp_path, value, expected):
    assert _parse(tmp_path, '--slice-time-ref', value).slice_time_ref == expected


def test_slice_time_ref_default(tmp_path):
    """As in fMRIPrep, the raw echoes are corrected to the middle of acquisition."""
    assert _parse(tmp_path).slice_time_ref == 0.5


def test_output_defaults(tmp_path):
    """No CIFTI outputs, and warnings stay warnings, by default."""
    opts = _parse(tmp_path)
    assert opts.cifti_output is False
    assert opts.err_on_warn is False
    assert _parse(tmp_path, '--cifti-output').cifti_output == '91k'
    assert _parse(tmp_path, '--cifti-output', '170k').cifti_output == '170k'
    assert _parse(tmp_path, '--error-on-warnings').err_on_warn is True


@pytest.mark.parametrize('value', ['end', '-0.1', '1.5'])
def test_slice_time_ref_invalid(tmp_path, value):
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--slice-time-ref', value)


def test_force_and_ignore_jacobian(tmp_path, restore_config):
    """The Jacobian cannot be both forced and ignored, as in fMRIPrep."""
    with pytest.raises(SystemExit):
        _config_parse(tmp_path, '--force', 'fmap-jacobian', '--ignore', 'fmap-jacobian')


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        ('aic', 'aic'),
        ('kundu-stabilize', 'kundu-stabilize'),
        ('0.95', 0.95),
        ('20', 20),
        # As in tedana, 1 means all of the variance, not one component
        ('1', 1.0),
    ],
)
def test_tedpca(tmp_path, value, expected):
    tedpca = _parse(tmp_path, '--tedpca', value).tedpca
    assert tedpca == expected
    assert type(tedpca) is type(expected)


@pytest.mark.parametrize('value', ['bic', '0', '1.0', '1.5', '20.0', '-3'])
def test_tedpca_invalid(tmp_path, value):
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--tedpca', value)


def test_maxrestart_zero(tmp_path):
    """tedana may run the ICA once, without restarting it."""
    assert _parse(tmp_path, '--maxrestart', '0').maxrestart == 0


@pytest.mark.parametrize(
    ('tedpca', 'gscontrol'),
    [(0.95, ['mir', 'gsr']), (20, None), ('kundu', ['gsr'])],
)
def test_tedana_config_round_trip(tmp_path, tedpca, gscontrol):
    """The tedana settings survive writing and reading the config file."""
    from fmripost_tedana import config

    saved = {name: getattr(config.workflow, name) for name in ('tedpca', 'gscontrol', 'tree')}
    try:
        config.workflow.tedpca = tedpca
        config.workflow.gscontrol = gscontrol
        config.workflow.tree = 'meica'
        config_file = tmp_path / 'config.toml'
        config.to_filename(config_file)

        # Start from the defaults, as the process that reads the file does.
        # TOML has no null, so a None setting is left out of the file and keeps its default.
        config.workflow.tedpca = 'aic'
        config.workflow.gscontrol = None
        config.workflow.tree = 'tedana_orig'
        config.load(config_file, init=False)

        assert config.workflow.tedpca == tedpca
        assert type(config.workflow.tedpca) is type(tedpca)
        assert config.workflow.gscontrol == gscontrol
        assert config.workflow.tree == 'meica'
    finally:
        for name, value in saved.items():
            setattr(config.workflow, name, value)


@pytest.mark.parametrize(
    'content',
    [
        # fMRIPrep's format, keyed by data type
        '{"bold": {"task": "rest"}}',
        '["task", "rest"]',
        '{"task": ',
    ],
)
def test_bids_filter_file_invalid(tmp_path, content):
    filter_file = tmp_path / 'filters.json'
    filter_file.write_text(content)
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--bids-filter-file', str(filter_file))


def test_explicit_dests(tmp_path):
    from fmripost_tedana.cli.parser import _explicit_dests

    parser = _build_parser()
    args = [str(tmp_path), str(tmp_path / 'out'), 'participant', '--ignore', 'slicetiming']
    assert _explicit_dests(parser, args) == {
        'bids_dir',
        'output_dir',
        'analysis_level',
        'ignore',
    }
    # Defaults are restored after the second parse
    assert parser.get_default('ignore') == []
    assert parser.get_default('work_dir') is not None


@pytest.mark.parametrize(
    ('args', 'dests'),
    [
        # Repeated options read their earlier values
        (['-vv', '-v'], {'verbose_count'}),
        # ToDict reads its destination from the namespace
        (['--derivatives', 'fmriprep=/data/fmriprep'], {'derivatives'}),
        (['--debug', 'all'], {'debug'}),
    ],
)
def test_explicit_dests_custom_actions(tmp_path, args, dests):
    """Actions that read the namespace work while the explicit options are detected."""
    from argparse import Namespace

    from fmripost_tedana.cli.parser import _explicit_dests

    parser = _build_parser()
    args = [str(tmp_path), str(tmp_path / 'out'), 'participant', *args]
    expected = vars(parser.parse_args(args))
    explicit = _explicit_dests(parser, args, Namespace(dummy_scans=2))
    assert explicit == {'bids_dir', 'output_dir', 'analysis_level', 'dummy_scans', *dests}
    # The values of the second parse are not used, but the defaults must be untouched
    assert vars(parser.parse_args(args)).keys() == expected.keys()
    assert parser.get_default('derivatives') is None
    assert parser.get_default('verbose_count') == 0


def _config_parse(tmp_path, *args, execution='', namespace=None, wrap=list):
    """Run ``parse_args`` on a minimal BIDS dataset with a config file.

    ``execution`` adds TOML lines to the file's execution section, and ``wrap``
    converts the argument list before it is passed (e.g., to a one-shot iterator).
    """
    import json

    from fmripost_tedana.cli.parser import parse_args

    bids_dir = tmp_path / 'bids'
    bids_dir.mkdir(exist_ok=True)
    (bids_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'test', 'BIDSVersion': '1.9.0'}),
    )
    config_file = tmp_path / 'config.toml'
    config_file.write_text(
        '[execution]\n'
        f'work_dir = "{(tmp_path / "file_work").as_posix()}"\n'
        'log_level = 20\n'
        f'{execution}'
        '[workflow]\n'
        'ignore = ["slicetiming"]\n'
        'dummy_scans = 2\n'
    )
    parse_args(
        wrap(
            [
                str(bids_dir),
                str(tmp_path / 'out'),
                'participant',
                '--notrack',
                '--config-file',
                str(config_file),
                *args,
            ],
        ),
        namespace,
    )


def test_config_file_values_kept(tmp_path, restore_config):
    """Values in the config file are not overwritten by argparse defaults."""
    config = restore_config
    _config_parse(tmp_path)
    assert config.workflow.ignore == ['slicetiming']
    assert config.workflow.dummy_scans == 2
    assert config.execution.work_dir == tmp_path / 'file_work'
    assert config.execution.log_level == 20
    assert config.execution.output_dir == tmp_path / 'out'


def test_config_file_cli_overrides(tmp_path, restore_config):
    """Options given on the command line override the config file."""
    config = restore_config
    _config_parse(
        tmp_path,
        '--ignore',
        'fmap-jacobian',
        '-w',
        str(tmp_path / 'cli_work'),
        '-vv',
    )
    assert config.workflow.ignore == ['fmap-jacobian']
    assert config.workflow.dummy_scans == 2
    assert config.execution.work_dir == tmp_path / 'cli_work'
    assert config.execution.log_level == 15


def test_masktype_none_alone(tmp_path, restore_config):
    """--masktype none cannot be combined with other mask types."""
    config = restore_config
    _config_parse(tmp_path, '--masktype', 'none')
    assert config.workflow.masktype == ['none']

    with pytest.raises(SystemExit):
        _config_parse(tmp_path, '--masktype', 'none', 'dropout')


def test_tedana_inputs_datasets(tmp_path, restore_config):
    """The datasets of --tedana-inputs are set aside from fMRIPrep's derivatives."""
    config = restore_config
    aroma = tmp_path / 'aroma'
    aroma.mkdir()
    inputs_file = tmp_path / 'inputs.yml'
    inputs_file.write_text('mixing: {dataset: aroma, query: {param: mixing}}\n')

    _config_parse(
        tmp_path,
        '--tedana-inputs',
        str(inputs_file),
        '--derivatives',
        f'aroma={aroma}',
    )
    assert config.workflow.tedana_inputs == inputs_file
    assert config.execution.derivatives == {}
    assert config.execution.input_datasets == {'aroma': aroma}


def test_tedana_inputs_errors(tmp_path, restore_config):
    inputs_file = tmp_path / 'inputs.yml'
    inputs_file.write_text('mixing: {dataset: aroma, query: {param: mixing}}\n')
    # The dataset is not given
    with pytest.raises(SystemExit):
        _config_parse(tmp_path, '--tedana-inputs', str(inputs_file))

    # The tree is set twice
    inputs_file.write_text('tree: meica\n')
    with pytest.raises(SystemExit):
        _config_parse(tmp_path, '--tedana-inputs', str(inputs_file), '--tree', 'minimal')

    # Invalid file
    inputs_file.write_text('t2star: {dataset: preprocessed}\n')
    with pytest.raises(SystemExit):
        _config_parse(tmp_path, '--tedana-inputs', str(inputs_file))


FILE_RUN_UUID = '20200101-000000_00000000-0000-0000-0000-000000000000'


@pytest.mark.parametrize(
    ('execution', 'args', 'reuses_uuid'),
    [
        # Reports-only set in the file reuses the file's run UUID
        (f'run_uuid = "{FILE_RUN_UUID}"\nreports_only = true\n', (), True),
        # Reports-only set on the command line does too
        (f'run_uuid = "{FILE_RUN_UUID}"\n', ('--reports-only',), True),
        # A full run gets a new run UUID
        (f'run_uuid = "{FILE_RUN_UUID}"\n', (), False),
    ],
)
def test_config_file_run_uuid(tmp_path, restore_config, execution, args, reuses_uuid):
    config = restore_config
    new_run_uuid = config.execution.run_uuid
    _config_parse(tmp_path, *args, execution=execution)
    assert config.execution.reports_only is reuses_uuid
    assert config.execution.run_uuid == (FILE_RUN_UUID if reuses_uuid else new_run_uuid)


def test_config_file_namespace_overrides(tmp_path, restore_config):
    """Values preset on the namespace passed to ``parse_args`` override the file."""
    from argparse import Namespace

    config = restore_config
    _config_parse(tmp_path, namespace=Namespace(dummy_scans=5))
    assert config.workflow.dummy_scans == 5
    assert config.workflow.ignore == ['slicetiming']


def test_config_file_iterator_args(tmp_path, restore_config):
    """A one-shot iterator of arguments works with a config file."""
    config = restore_config
    _config_parse(tmp_path, '--dummy-scans', '5', wrap=iter)
    assert config.workflow.dummy_scans == 5
    assert config.workflow.ignore == ['slicetiming']


def test_config_file_end_to_end(tmp_path, restore_config):
    """Options given with a config file survive writing and reloading ``config.toml``.

    This is what ``fmripost-tedana`` does: ``parse_args``, then ``config.to_filename``
    and ``config.load`` (in the workflow-building process and after it).
    """
    from bids.layout import Query

    config = restore_config
    filter_file = tmp_path / 'filters.json'
    filter_file.write_text('{"task": "rest", "run": [1, "*"], "session": ["01", null]}')
    _config_parse(
        tmp_path,
        '--bids-filter-file',
        str(filter_file),
        '--dummy-scans',
        '3',
    )

    def _check():
        filters = config.execution.bids_filters
        assert filters == {
            'task': 'rest',
            'run': [1, Query.ANY],
            'session': ['01', Query.NONE],
        }
        assert type(filters['run'][0]) is int
        assert filters['run'][1] is Query.ANY
        assert filters['session'][1] is Query.NONE
        assert config.workflow.dummy_scans == 3
        # Kept from the original config file
        assert config.workflow.ignore == ['slicetiming']

    _check()

    config_file = tmp_path / 'written.toml'
    config.to_filename(config_file)

    config.execution.bids_filters = None
    config.workflow.dummy_scans = None
    config.workflow.ignore = ['fmap-jacobian']
    config.load(config_file, init=('execution',))
    _check()


def test_raw_derivatives_validation_no_t1w(tmp_path, restore_config, monkeypatch):
    """Raw+derivatives mode validates the raw dataset without requiring a T1w.

    Anatomical inputs come from the derivatives. The BIDS validator has no T1w
    requirement, and the configuration that ``parse_args`` passes on must not promote
    any issue to an error.
    """
    import json
    import subprocess
    from pathlib import Path

    fmriprep_dir = tmp_path / 'fmriprep'
    fmriprep_dir.mkdir()
    (fmriprep_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'fMRIPrep', 'BIDSVersion': '1.9.0', 'DatasetType': 'derivative'}),
    )

    validator_configs = []

    def _check_call(cmd, *args, **kwargs):
        # The validator configuration is a temporary file, so read it while it exists
        assert cmd[0] == 'bids-validator-deno'
        validator_configs.append(json.loads(Path(cmd[cmd.index('--config') + 1]).read_text()))
        return 0

    monkeypatch.setattr(subprocess, 'check_call', _check_call)
    _config_parse(tmp_path, '-d', f'fmriprep={fmriprep_dir}')
    assert len(validator_configs) == 1
    assert not validator_configs[0].get('error')


def test_session_label(tmp_path):
    """Sessions are given with or without their prefix."""
    assert _parse(tmp_path).session_label is None
    opts = _parse(tmp_path, '--session-label', 'ses-pre', 'post')
    assert opts.session_label == ['pre', 'post']


def test_no_echo_idx(tmp_path):
    """tedana needs every echo, so there is no --echo-idx."""
    with pytest.raises(SystemExit):
        _parse(tmp_path, '--echo-idx', '2')


@pytest.mark.parametrize(
    ('args', 'method', 'space'),
    [
        ([], None, None),
        (['--combine-t2star', 'mean'], 'mean', None),
        (
            ['--combine-t2star', 'weighted-mean', '--t2star-space', 'session'],
            'weighted-mean',
            'session',
        ),
        (
            ['--combine-t2star', 'mean', '--t2star-space', 'MNI152NLin6Asym:res-2'],
            'mean',
            'MNI152NLin6Asym:res-2',
        ),
    ],
)
def test_combine_t2star(tmp_path, restore_config, args, method, space):
    config = restore_config
    _config_parse(tmp_path, *args)
    assert config.workflow.combine_t2star == method
    assert config.workflow.t2star_space == space


@pytest.mark.parametrize(
    'args',
    [
        ['--combine-t2star', 'median'],
        # Each run has its own BOLD reference
        ['--combine-t2star', 'mean', '--t2star-space', 'func'],
        ['--combine-t2star', 'mean', '--t2star-space', 'NotATemplate'],
        ['--t2star-space', 'session'],
    ],
)
def test_combine_t2star_invalid(tmp_path, restore_config, args):
    with pytest.raises(SystemExit):
        _config_parse(tmp_path, *args)
