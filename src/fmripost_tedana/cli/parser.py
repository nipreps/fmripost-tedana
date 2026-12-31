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
"""Parser."""

import sys

from fmripost_tedana import config


def _build_parser(**kwargs):
    """Build parser object.

    ``kwargs`` are passed to ``argparse.ArgumentParser`` (mainly useful for debugging).
    """

    from argparse import Action, ArgumentDefaultsHelpFormatter, ArgumentParser
    from functools import partial
    from pathlib import Path

    from niworkflows.utils.spaces import OutputReferencesAction
    from packaging.version import Version

    from fmripost_tedana.cli.version import check_latest, is_flagged

    class ToDict(Action):
        def __call__(self, parser, namespace, values, option_string=None):
            d = {}
            for spec in values:
                try:
                    name, loc = spec.split('=')
                    loc = Path(loc)
                except ValueError:
                    loc = Path(spec)
                    name = loc.name

                if name in d:
                    raise ValueError(f'Received duplicate derivative name: {name}')

                d[name] = loc
            setattr(namespace, self.dest, d)

    def _path_exists(path, parser):
        """Ensure a given path exists."""
        if path is None or not Path(path).exists():
            raise parser.error(f'Path does not exist: <{path}>.')
        return Path(path).absolute()

    def _is_file(path, parser):
        """Ensure a given path exists and it is a file."""
        path = _path_exists(path, parser)
        if not path.is_file():
            raise parser.error(f'Path should point to a file (or symlink of file): <{path}>.')
        return path

    def _t2star_space(value, parser):
        """Check a --t2star-space value, and return it as given."""
        from fmripost_tedana.utils.t2star import parse_t2star_space

        try:
            parse_t2star_space(value)
        except ValueError as err:
            raise parser.error(str(err)) from None

        return value.strip()

    def _min_one(value, parser):
        """Ensure an argument is not lower than 1."""
        value = int(value)
        if value < 1:
            raise parser.error("Argument can't be less than one.")
        return value

    def _non_negative_int(value, parser):
        """Ensure an argument is an integer that is not lower than 0."""
        try:
            value = int(value)
        except ValueError:
            raise parser.error(f'Argument must be an integer. Received {value}.') from None

        if value < 0:
            raise parser.error(f"Argument can't be negative. Received {value}.")

        return value

    def _tedpca(value, parser):
        """Check the value of ``--tedpca``, as tedana's own command line does.

        It is a component selection method, a fraction of the variance to keep
        (between 0 and 1), or a positive number of components.
        As in tedana, 1 means all of the variance (1.0), not one component.
        """
        methods = ('mdl', 'kic', 'aic', 'kundu', 'kundu-stabilize')
        if value in methods:
            return value

        try:
            number = int(value)
        except ValueError:
            pass
        else:
            if number < 1:
                raise parser.error(f'An integer --tedpca must be positive. Received {value}.')

            return 1.0 if number == 1 else number

        try:
            number = float(value)
        except ValueError:
            raise parser.error(
                f'--tedpca must be one of {", ".join(methods)}, a fraction between 0 and 1, '
                f'or a positive integer. Received {value}.'
            ) from None

        if not 0 < number < 1:
            raise parser.error(
                f'A floating-point --tedpca must be between 0 and 1. Received {value}.'
            )

        return number

    def _n_robust_runs(value, parser):
        """Check the value of ``--n-robust-runs`` with tedana's own check."""
        from tedana.workflows.parser_utils import check_n_robust_runs_value

        try:
            return check_n_robust_runs_value(value, is_parser=False)
        except ValueError as err:
            raise parser.error(f'{err} Received {value}.') from None

    def _slice_time_ref(value, parser):
        """Parse a slice-time reference, as fMRIPrep's ``--slice-time-ref`` does."""
        value = {'start': 0, 'middle': 0.5}.get(value, value)
        try:
            value = float(value)
        except ValueError:
            raise parser.error(
                f"Slice time reference must be number, 'start', or 'middle'. Received {value}."
            ) from None

        if not 0 <= value <= 1:
            raise parser.error(f'Slice time reference must be in range 0-1. Received {value}.')

        return value

    def _to_gb(value):
        scale = {'G': 1, 'T': 10**3, 'M': 1e-3, 'K': 1e-6, 'B': 1e-9}
        digits = ''.join([c for c in value if c.isdigit()])
        units = value[len(digits) :] or 'M'
        return int(digits) * scale[units[0]]

    def _drop_sub(value):
        return value[4:] if value.startswith('sub-') else value

    def _drop_ses(value):
        return value.removeprefix('ses-')

    def _filter_pybids_none_any(dct):
        """Convert ``null`` and ``"*"`` to PyBIDS ``Query`` values, also inside lists."""
        from bids.layout import Query

        def _convert(value):
            if isinstance(value, list):
                return [_convert(val) for val in value]

            if value is None:
                return Query.NONE

            if value == '*':
                return Query.ANY

            return value

        return {k: _convert(v) for k, v in dct.items()}

    def _bids_filter(value, parser):
        from json import JSONDecodeError, loads

        if value:
            if not Path(value).exists():
                raise parser.error(f'Path does not exist: <{value}>.')

            try:
                filters = loads(Path(value).read_text(), object_hook=_filter_pybids_none_any)
            except JSONDecodeError as e:
                raise parser.error(f'JSON syntax error in: <{value}>.') from e

            if not isinstance(filters, dict):
                raise parser.error(
                    f'BIDS filter file <{value}> must contain a JSON object of entity filters, '
                    'e.g., {"task": "rest", "run": 1}.'
                )

            nested = sorted(key for key, val in filters.items() if isinstance(val, dict))
            if nested:
                raise parser.error(
                    f'BIDS filter file <{value}> has nested filters for {", ".join(nested)}. '
                    'fMRIPost-tedana only selects BOLD runs, so its filter file is a single '
                    'flat object of entity filters, e.g., {"task": "rest", "run": 1}, '
                    'not fMRIPrep\'s format keyed by data type (e.g., {"bold": {...}}).'
                )

            return filters

    verstr = f'fMRIPost-tedana v{config.environment.version}'
    currentv = Version(config.environment.version)
    is_release = not any(
        (currentv.is_devrelease, currentv.is_prerelease, currentv.is_postrelease),
    )

    parser = ArgumentParser(
        description=(
            'fMRIPost-tedana: multi-echo denoising of fMRIPrep derivatives with tedana '
            f'v{config.environment.version}'
        ),
        formatter_class=ArgumentDefaultsHelpFormatter,
        **kwargs,
    )
    PathExists = partial(_path_exists, parser=parser)
    IsFile = partial(_is_file, parser=parser)
    PositiveInt = partial(_min_one, parser=parser)
    NonNegativeInt = partial(_non_negative_int, parser=parser)
    BIDSFilter = partial(_bids_filter, parser=parser)
    SliceTimeRef = partial(_slice_time_ref, parser=parser)
    TedPCA = partial(_tedpca, parser=parser)
    NRobustRuns = partial(_n_robust_runs, parser=parser)

    # Arguments as specified by BIDS-Apps
    # required, positional arguments
    # IMPORTANT: they must go directly with the parser object
    parser.add_argument(
        'bids_dir',
        action='store',
        type=PathExists,
        help=(
            'The root folder of a BIDS-valid raw dataset '
            '(sub-XXXXX folders should be found at the top level in this folder).'
        ),
    )
    parser.add_argument(
        'output_dir',
        action='store',
        type=Path,
        help='The output path for the outcomes of preprocessing and visual reports',
    )
    parser.add_argument(
        'analysis_level',
        choices=['participant'],
        help=(
            "Processing stage to be run, only 'participant' in the case of "
            'fMRIPost-tedana (see BIDS-Apps specification).'
        ),
    )

    g_bids = parser.add_argument_group('Options for filtering BIDS queries')
    g_bids.add_argument(
        '--skip_bids_validation',
        '--skip-bids-validation',
        action='store_true',
        default=False,
        help='Assume the input dataset is BIDS compliant and skip the validation',
    )
    g_bids.add_argument(
        '--participant-label',
        '--participant_label',
        action='store',
        nargs='+',
        type=_drop_sub,
        help=(
            'A space delimited list of participant identifiers or a single '
            'identifier (the sub- prefix can be removed)'
        ),
    )
    g_bids.add_argument(
        '--session-label',
        '--session_label',
        action='store',
        nargs='+',
        type=_drop_ses,
        help=(
            'A space delimited list of session identifiers or a single '
            'identifier (the ses- prefix can be removed)'
        ),
    )
    g_bids.add_argument(
        '-t',
        '--task-id',
        action='store',
        help='Select a specific task to be processed',
    )
    g_bids.add_argument(
        '--bids-filter-file',
        dest='bids_filters',
        action='store',
        type=BIDSFilter,
        metavar='FILE',
        help=(
            'A JSON file of PyBIDS entity filters used to select the BOLD runs to process, '
            'as a single flat object mapping entity names to values, '
            'e.g., {"task": "rest", "run": 1}. '
            'A value may be a string, a number, a list of accepted values, '
            'null (the entity must be absent) or "*" (the entity must be present). '
            "Unlike fMRIPrep's filter file, it is not keyed by data type "
            '(e.g., {"bold": {...}}).'
        ),
    )
    g_bids.add_argument(
        '-d',
        '--derivatives',
        action=ToDict,
        metavar='PACKAGE=PATH',
        nargs='+',
        help=(
            'Search PATH(s) for pre-computed derivatives. '
            'These may be provided as named folders '
            '(e.g., `--derivatives smriprep=/path/to/smriprep`).'
        ),
    )
    g_bids.add_argument(
        '--bids-database-dir',
        metavar='PATH',
        type=Path,
        help=(
            'Path to a PyBIDS database folder, for faster indexing '
            '(especially useful for large datasets). '
            'Will be created if not present.'
        ),
    )

    g_perfm = parser.add_argument_group('Options to handle performance')
    g_perfm.add_argument(
        '--nprocs',
        '--nthreads',
        '--n_cpus',
        '--n-cpus',
        dest='nprocs',
        action='store',
        type=PositiveInt,
        help='Maximum number of threads across all processes',
    )
    g_perfm.add_argument(
        '--omp-nthreads',
        action='store',
        type=PositiveInt,
        help='Maximum number of threads per-process',
    )
    g_perfm.add_argument(
        '--mem',
        '--mem_mb',
        '--mem-mb',
        dest='memory_gb',
        action='store',
        type=_to_gb,
        metavar='MEMORY_MB',
        help='Upper bound memory limit for fMRIPost-tedana processes',
    )
    g_perfm.add_argument(
        '--low-mem',
        action='store_true',
        help='Attempt to reduce memory usage (will increase disk usage in working directory)',
    )
    g_perfm.add_argument(
        '--use-plugin',
        '--nipype-plugin-file',
        action='store',
        metavar='FILE',
        type=IsFile,
        help='Nipype plugin configuration file',
    )
    g_perfm.add_argument(
        '--sloppy',
        action='store_true',
        default=False,
        help='Use low-quality tools for speed - TESTING ONLY',
    )

    g_subset = parser.add_argument_group('Options for performing only a subset of the workflow')
    g_subset.add_argument(
        '--boilerplate-only',
        '--boilerplate_only',
        action='store_true',
        default=False,
        help='Generate boilerplate only',
    )
    g_subset.add_argument(
        '--reports-only',
        action='store_true',
        default=False,
        help=(
            "Only generate reports, don't run workflows. "
            'This will only rerun report aggregation, not reportlet generation for specific '
            'nodes.'
        ),
    )

    g_conf = parser.add_argument_group('Workflow configuration')
    g_conf.add_argument(
        '--output-spaces',
        nargs='*',
        action=OutputReferencesAction,
        help=(
            "Spaces to write tedana's outputs (its maps, and the denoised series) in. "
            'Standard spaces take the form '
            '``<SPACE>[:cohort-<label>][:res-<resolution>]``, where ``<SPACE>`` is a '
            'TemplateFlow template; without ``res``, the template is sampled at the '
            'resolution of the BOLD series. The nonstandard spaces ``T1w``/``anat`` (the '
            'anatomical reference) and ``func``/``run``/``boldref`` (the BOLD reference) '
            'are also supported, and so are surface spaces (``fsnative``, ``fsaverage`` '
            'with a ``den``, or ``fsLR`` with a ``den``), whose outputs are GIFTI files of '
            'both hemispheres. tedana runs in the BOLD reference (``func``), where its '
            "outputs are written by default. In every other space, fMRIPrep's "
            'preprocessed (optimally combined) BOLD series in that space is denoised with '
            "tedana's ICA components, as in fMRIPost-AROMA; where fMRIPrep wrote no series "
            "(or with --force resample), tedana's own series is generated instead: rebuilt "
            "from the raw echoes with tedana's echo-combination weights when the raw "
            'dataset is given, or else resampled from the BOLD reference (and sampled onto '
            "surfaces from the anatomical space). tedana's T2* and S0 maps are "
            'resampled from the BOLD reference to every space. '
            'An empty --output-spaces writes outputs in no space. '
            'For details, see https://fmriprep.readthedocs.io/en/'
            f'{currentv.base_version if is_release else "latest"}/spaces.html'
        ),
    )
    g_conf.add_argument(
        '--cifti-output',
        nargs='?',
        const='91k',
        default=False,
        choices=('91k', '170k'),
        type=str,
        help=(
            "Also write tedana's outputs as CIFTI files (``space-fsLR``) at this number of "
            "grayordinates (default: 91k): fMRIPrep's CIFTI dense time series is denoised "
            "with tedana's ICA components, with each method of --denoising-method, or, "
            "where fMRIPrep wrote none (or with --force resample), tedana's series is "
            'generated as for --output-spaces and sampled as fMRIPrep samples its own. '
            "tedana's T2* and "
            'S0 maps are written as CIFTI dense scalar files. '
            "fMRIPrep's surfaces and their registration to fsLR must be in its derivatives."
        ),
    )
    g_conf.add_argument(
        '--error-on-warnings',
        dest='err_on_warn',
        action='store_true',
        default=False,
        help=(
            "Raise an error, instead of a warning, when fMRIPost-tedana's checks of "
            "its inputs or outputs fail (e.g., when fMRIPrep's echo combination, recorded "
            "in its fmriprep.toml, differs from tedana's, so that fMRIPrep's series cannot "
            "be denoised with tedana's ICA components as they are)"
        ),
    )

    g_resample = parser.add_argument_group(
        'Options for resampling the raw BOLD series',
        description=(
            "Without fMRIPrep's preprocessed echoes (--me-output-echos), or with --force "
            'resample, the raw echoes are generated in the BOLD reference, reproducing '
            "fMRIPrep's processing as recorded in its outputs."
        ),
    )
    g_resample.add_argument(
        '--ignore',
        required=False,
        action='store',
        nargs='+',
        default=[],
        choices=['slicetiming', 'fmap-jacobian', 'goodvoxels'],
        help=(
            "Skip selected processing steps, whatever fMRIPrep's records say "
            '(a space delimited list).\n'
            ' * slicetiming: do not slice-timing correct the raw echoes\n'
            ' * fmap-jacobian: do not modulate fieldmap correction by the Jacobian\n'
            ' * goodvoxels: do not use the good-voxels mask fMRIPrep wrote (with its '
            '--project-goodvoxels) when sampling onto surfaces and CIFTI grayordinates'
        ),
    )
    g_resample.add_argument(
        '--force',
        required=False,
        action='store',
        nargs='+',
        default=[],
        choices=['resample', 'slicetiming', 'fmap-jacobian', 't2star'],
        help=(
            'Force selected processing choices, overriding automatic selections '
            '(a space delimited list).\n'
            ' * resample: generate the echoes from the raw BOLD series even when fMRIPrep '
            "wrote them, and resample tedana's outputs to every output space instead of "
            "denoising fMRIPrep's series in that space, so that all outputs come from one "
            'resampling pipeline\n'
            ' * slicetiming: slice-timing correct the raw echoes to --slice-time-ref\n'
            ' * fmap-jacobian: modulate fieldmap correction by the Jacobian\n'
            " * t2star: estimate T2* and S0 with tedana, instead of using fMRIPrep's T2* map "
            '(or the T2* map of --tedana-inputs)'
        ),
    )
    g_resample.add_argument(
        '--slice-time-ref',
        required=False,
        action='store',
        default=0.5,
        type=SliceTimeRef,
        help=(
            'With --force slicetiming, or when fMRIPrep left no record of its slice-timing '
            'correction: the time of the reference slice to correct BOLD values to, as a '
            'fraction of acquisition time. 0 indicates the start, 0.5 the midpoint, and 1 '
            'the end of acquisition. The alias `start` corresponds to 0, and `middle` to '
            '0.5. The default value is 0.5.'
        ),
    )
    g_conf.add_argument(
        '--dummy-scans',
        required=False,
        action='store',
        default=None,
        type=NonNegativeInt,
        help='Number of nonsteady-state volumes. Overrides automatic detection.',
    )
    g_conf.add_argument(
        '--random-seed',
        dest='_random_seed',
        action='store',
        type=int,
        default=None,
        help='Initialize the random seed for the workflow',
    )

    g_outputs = parser.add_argument_group('Options for modulating outputs')
    g_outputs.add_argument(
        '--md-only-boilerplate',
        action='store_true',
        default=False,
        help='Skip generation of HTML and LaTeX formatted citation with pandoc',
    )
    g_outputs.add_argument(
        '--aggregate-session-reports',
        dest='aggr_ses_reports',
        action='store',
        type=PositiveInt,
        default=4,
        help=(
            "Maximum number of sessions aggregated in one subject's visual report. "
            'If exceeded, visual reports are split by session.'
        ),
    )

    g_tedana = parser.add_argument_group('Options for running tedana')
    g_tedana.add_argument(
        '--masktype',
        action='store',
        nargs='+',
        choices=['dropout', 'decay', 'none'],
        default=['dropout'],
        help=(
            "Method(s) by which tedana defines its adaptive mask, within fMRIPrep's brain mask. "
            'The adaptive mask identifies, in each voxel, the echoes with good signal. '
            '"dropout" removes voxels with much lower signal than other voxels within each '
            'echo. "decay" removes voxels where the signal does not decay across echoes. '
            '"none" uses every echo in every voxel of the brain mask.'
        ),
    )
    g_tedana.add_argument(
        '--fittype',
        action='store',
        choices=['loglin', 'curvefit'],
        default='curvefit',
        help=(
            'Desired T2*/S0 fitting method. '
            '"loglin" means that a linear model is fit to the log of the data. '
            '"curvefit" means that a more computationally demanding monoexponential model '
            "is fit to the raw data. The default is fMRIPrep's (--me-t2s-fit-method). "
            "fMRIPrep's T2* map is used, instead of being re-estimated, when fMRIPrep "
            'fit T2* with this method (see --force t2star).'
        ),
    )
    g_tedana.add_argument(
        '--tedana-inputs',
        action='store',
        metavar='FILE',
        type=IsFile,
        default=None,
        help=(
            'YAML file of queries for the files given to tedana for each run: a T2* map '
            '(t2star), an ICA mixing matrix (mixing), a decision tree (tree), and external '
            'regressors (external_regressors), in fMRIPrep\'s derivatives ("preprocessed") '
            'or in datasets named with --derivatives NAME=PATH. Entries left out keep '
            "fMRIPost-tedana's defaults (fMRIPrep's T2* map and confounds), and entries set "
            'to null are not used. See the documentation for the format.'
        ),
    )
    g_tedana.add_argument(
        '--interpolate-failing-voxels',
        action='store_true',
        default=False,
        help=(
            'With --fittype curvefit, replace the T2* and S0 values of the voxels where the '
            'monoexponential fit failed with values interpolated from their nearest neighbors '
            'where it did not. Ignored with --fittype loglin.'
        ),
    )
    g_combine = parser.add_argument_group('Options for combining T2* maps across runs')
    g_combine.add_argument(
        '--combine-t2star',
        action='store',
        choices=['mean', 'weighted-mean'],
        default=None,
        help=(
            'Combine the T2* maps of the runs, and give tedana the combined map instead of each '
            "run's own. Each run's T2* map (fMRIPrep's, or tedana's where it would be "
            're-estimated, see --force t2star) is resampled to the space given by '
            "--t2star-space, where the maps are averaged ('mean'), or averaged with each run "
            "weighted by its number of volumes ('weighted-mean'). The combined map is resampled "
            "back to each run's BOLD reference. Runs are combined when they share the T2* "
            'space (the session or subject BOLD reference, the anatomical reference, or, for '
            'templates, the subject), and have the same echo times, voxel size and readout '
            'time. No S0 map is written for them.'
        ),
    )
    g_combine.add_argument(
        '--t2star-space',
        action='store',
        type=partial(_t2star_space, parser=parser),
        default=None,
        metavar='SPACE',
        help=(
            'The space the T2* maps are combined in, with --combine-t2star, written as '
            'for --output-spaces (e.g., ``MNI152NLin6Asym:res-2``). Besides templates and '
            '``T1w``/``anat``, ``session`` and ``subject`` name the BOLD references '
            'fMRIPrep shares across runs with --bold-coreg-level session or subject. '
            'Without a resolution, maps are combined at the resolution of the BOLD series. '
            "A template is reached through fMRIPrep's anatomical transforms, and "
            "TemplateFlow's template-to-template transforms when fMRIPrep's alone don't "
            'reach it, in each direction. The default is ``anat``.'
        ),
    )
    g_tedana.add_argument(
        '--combmode',
        action='store',
        choices=['t2s'],
        default='t2s',
        help='Combination scheme for TEs: t2s (Posse 1999)',
    )
    g_tedana.add_argument(
        '--tedpca',
        action='store',
        type=TedPCA,
        default='aic',
        help=(
            'Method with which to select components in TEDPCA. '
            'PCA decomposition with the mdl, kic and aic options '
            'is based on a Moving Average (stationary Gaussian) process '
            'and are ordered from most to least aggressive. '
            '"kundu" or "kundu-stabilize" are selection methods that were distributed with MEICA. '
            'Users may also provide a float from 0 to 1, '
            'in which case components will be selected based on the '
            'cumulative variance explained, or an integer greater than 1, '
            'in which case the specified number of components will be selected.'
        ),
    )
    g_tedana.add_argument(
        '--tree',
        action='store',
        default='tedana_orig',
        help=(
            'Decision tree to use. You may use a packaged tree '
            '(tedana_orig, meica, minimal) or supply a JSON file '
            'which matches the decision tree file specification. '
            'If the tree compares the components to external regressors '
            '(its "external_regressor_config"), they are taken from the columns of '
            "fMRIPrep's confounds file of each run (e.g., trans_x or csf), "
            "which the tree's regressor names must match."
        ),
    )
    g_tedana.add_argument(
        '--n-independent-echos',
        action='store',
        metavar='INT',
        type=PositiveInt,
        default=None,
        help=(
            'Number of independent echoes used in the goodness-of-fit metrics (F statistics). '
            'Primarily used for EPTI acquisitions, which have dependency across echoes. '
            'By default, the number of echoes.'
        ),
    )
    g_tedana.add_argument(
        '--ica-method',
        action='store',
        choices=['fastica', 'robustica'],
        default='fastica',
        help=(
            'ICA method. "fastica" runs FastICA once, with the random seed. '
            '"robustica" runs FastICA --n-robust-runs times and clusters the components, '
            'to overcome the randomness of FastICA; it is slower.'
        ),
    )
    g_tedana.add_argument(
        '--n-robust-runs',
        action='store',
        metavar='[5-500]',
        type=NRobustRuns,
        default=30,
        help='Number of runs of FastICA with --ica-method robustica.',
    )
    g_tedana.add_argument(
        '--maxit',
        action='store',
        metavar='INT',
        type=PositiveInt,
        default=500,
        help='Maximum number of iterations for ICA.',
    )
    g_tedana.add_argument(
        '--maxrestart',
        action='store',
        metavar='INT',
        type=NonNegativeInt,
        default=10,
        help=(
            'Maximum number of attempts for ICA. If ICA fails to converge, '
            'the fixed seed will be updated and ICA will be run again. '
            'If convergence is achieved before maxrestart attempts, ICA will finish early. '
            'Only used with --ica-method fastica.'
        ),
    )
    g_tedana.add_argument(
        '--denoising-method',
        action='store',
        nargs='+',
        choices=['aggr', 'nonaggr', 'orthaggr'],
        default=None,
        dest='denoise_method',
        help=(
            'How the rejected ICA components are removed from the optimally combined data. '
            'A denoised series is written, in each output space, for each method given. '
            'By default, as in fMRIPost-AROMA, no denoised series is written: the ICA '
            'mixing matrix and the classification of the components are. '
            '"nonaggr" fits all of the components and subtracts the fit of the '
            'rejected ones, as tedana does; "aggr" regresses out the rejected components, '
            'with the variance they share with the accepted ones; "orthaggr" regresses out '
            'the part of the rejected components orthogonal to the accepted ones, '
            'as tedana does with --tedort.'
        ),
    )
    g_tedana.add_argument(
        '--tedort',
        action='store_true',
        default=False,
        help=(
            'Orthogonalize rejected components w.r.t. accepted components prior to denoising, '
            "in tedana's own outputs and report. "
            'Without --denoising-method, it requests the "orthaggr" denoised series, which '
            'is how tedana denoises with --tedort.'
        ),
    )
    g_tedana.add_argument(
        '--gscontrol',
        action='store',
        nargs='+',
        choices=['mir', 'gsr'],
        default=None,
        help=(
            'Perform additional denoising to remove spatially diffuse noise. '
            'This argument can be a single value or a space delimited list.'
        ),
    )
    g_tedana.add_argument(
        '--png-cmap',
        action='store',
        type=str,
        default='coolwarm',
        help="Colormap for the figures of tedana's report",
    )
    g_tedana.add_argument(
        '--backend',
        action='store',
        choices=['cpu', 'cuda', 'auto'],
        default='cpu',
        help=(
            "tedana's compute backend. CUDA currently accelerates only the T2*/S0 estimation "
            'with --fittype curvefit. "auto" uses CUDA when it is available, and otherwise '
            'the CPU.'
        ),
    )

    g_carbon = parser.add_argument_group('Options for carbon usage tracking')
    g_carbon.add_argument(
        '--track-carbon',
        action='store_true',
        help='Tracks power draws using CodeCarbon package',
    )
    g_carbon.add_argument(
        '--country-code',
        action='store',
        default='CAN',
        type=str,
        help='Country ISO code used by carbon trackers',
    )

    g_other = parser.add_argument_group('Other options')
    g_other.add_argument('--version', action='version', version=verstr)
    g_other.add_argument(
        '-v',
        '--verbose',
        dest='verbose_count',
        action='count',
        default=0,
        help='Increases log verbosity for each occurrence, debug level is -vvv',
    )
    g_other.add_argument(
        '-w',
        '--work-dir',
        action='store',
        type=Path,
        default=Path('work').absolute(),
        help='Path where intermediate results should be stored',
    )
    g_other.add_argument(
        '--clean-workdir',
        action='store_true',
        default=False,
        help='Clears working directory of contents. Use of this flag is not '
        'recommended when running concurrent processes of fMRIPost-tedana.',
    )
    g_other.add_argument(
        '--resource-monitor',
        action='store_true',
        default=False,
        help="Enable Nipype's resource monitoring to keep track of memory and CPU usage",
    )
    g_other.add_argument(
        '--config-file',
        action='store',
        metavar='FILE',
        help='Use pre-generated configuration file. Values in file will be overridden '
        'by command-line arguments.',
    )
    g_other.add_argument(
        '--write-graph',
        action='store_true',
        default=False,
        help='Write workflow graph.',
    )
    g_other.add_argument(
        '--stop-on-first-crash',
        action='store_true',
        default=False,
        help='Force stopping on first crash, even if a work directory was specified.',
    )
    g_other.add_argument(
        '--notrack',
        action='store_true',
        default=False,
        help='Opt out of sending tracking information of this run to '
        'the NiPreps developers. This information helps to '
        'improve NiPreps and provides an indicator of real '
        'world usage crucial for obtaining funding.',
    )
    g_other.add_argument(
        '--debug',
        action='store',
        nargs='+',
        choices=config.DEBUG_MODES + ('all',),
        help="Debug mode(s) to enable. 'all' is alias for all available modes.",
    )

    latest = check_latest()
    if latest is not None and currentv < latest:
        print(
            f"""\
You are using fMRIPost-tedana-{currentv},
and a newer version of fMRIPost-tedana is available: {latest}.
Please check out our documentation about how and when to upgrade:
https://fmriprep.readthedocs.io/en/latest/faq.html#upgrading""",
            file=sys.stderr,
        )

    _blist = is_flagged()
    if _blist[0]:
        _reason = _blist[1] or 'unknown'
        print(
            f"""\
WARNING: Version {config.environment.version} of fMRIPost-tedana (current) has been FLAGGED
(reason: {_reason}).
That means some severe flaw was found in it and we strongly
discourage its usage.""",
            file=sys.stderr,
        )

    return parser


def _explicit_dests(parser, args=None, namespace=None):
    """Return the destinations of the options given explicitly on the command line.

    The arguments are parsed a second time with every default suppressed, so only
    options (and positional arguments) that were actually passed, or preset on
    ``namespace``, end up in the namespace. The parser's defaults are restored afterwards.

    Custom actions may read their destination (or another one) from the namespace
    before setting it, e.g., niworkflows' ``OutputReferencesAction`` does
    ``getattr(namespace, self.dest)``. So reading a destination that was not set
    returns (a copy of) its original default, without adding it to the namespace.
    """
    from argparse import SUPPRESS, Namespace
    from copy import deepcopy

    defaults = {action: action.default for action in parser._actions}
    fallbacks = {
        action.dest: default
        for action, default in defaults.items()
        if action.dest is not SUPPRESS and default is not SUPPRESS
    }

    class _ExplicitNamespace(Namespace):
        def __getattr__(self, name):
            # Only called for attributes that are not set
            if name in fallbacks:
                return deepcopy(fallbacks[name])

            raise AttributeError(name)

    explicit = _ExplicitNamespace(**vars(namespace or Namespace()))
    try:
        for action in defaults:
            action.default = SUPPRESS

        parser.parse_args(args, explicit)
    finally:
        for action, default in defaults.items():
            action.default = default

    return set(vars(explicit))


def _check_tedana_inputs(parser):
    """Load ``--tedana-inputs``, and set aside the datasets its queries search.

    The datasets the inputs are found in are named with ``--derivatives NAME=PATH``, but
    are not fMRIPrep's derivatives: they are moved to ``execution.input_datasets``.
    """
    from fmripost_tedana.utils.tedana_inputs import load_tedana_inputs

    try:
        inputs = load_tedana_inputs(config.workflow.tedana_inputs)
    except ValueError as err:
        parser.error(str(err))

    from fmripost_tedana.utils.tedana_inputs import input_datasets

    derivatives = dict(config.execution.derivatives or {})
    datasets = dict(config.execution.input_datasets or {})
    for name in input_datasets(inputs):
        if name in derivatives:
            datasets[name] = derivatives.pop(name)
        elif name not in datasets:
            parser.error(
                f'The tedana inputs are searched for in a dataset named "{name}", which must be '
                f'given with `--derivatives {name}=PATH`.'
            )

    config.execution.derivatives = derivatives
    config.execution.input_datasets = datasets

    if inputs.tree is not None and config.workflow.tree != 'tedana_orig':
        parser.error('The decision tree is set both with `--tree` and in `--tedana-inputs`.')


def parse_args(args=None, namespace=None):
    """Parse args and run further checks on the command line."""

    import logging
    from copy import copy

    # Arguments are parsed twice with --config-file, so neither may be used up by the first parse
    if args is not None:
        args = list(args)

    explicit_namespace = copy(namespace)

    parser = _build_parser()
    opts = parser.parse_args(args, namespace)
    settings = vars(opts)

    if opts.config_file:
        new_run_uuid = config.execution.run_uuid
        config.load(opts.config_file, init=False)
        config.loggers.cli.info(f'Loaded previous configuration file {opts.config_file}')

        # Only options given on the command line override the file, not argparse defaults
        explicit = _explicit_dests(parser, args, explicit_namespace)
        settings = {k: v for k, v in settings.items() if k in explicit}

        # Reports-only runs (set on the command line or in the file) reuse the file's run UUID
        if not settings.get('reports_only', config.execution.reports_only):
            config.execution.run_uuid = new_run_uuid

    if not opts.config_file or 'verbose_count' in settings:
        config.execution.log_level = int(max(25 - 5 * opts.verbose_count, logging.DEBUG))

    config.from_dict(settings, init=['nipype'])

    # Consistency checks
    conflicts = set(config.workflow.force or ()) & set(config.workflow.ignore or ())
    if conflicts:
        names = ', '.join(f'`{name}`' for name in sorted(conflicts))
        parser.error(
            f'Cannot force and ignore {names} at the same time. '
            'Remove them from either the `--force` or the `--ignore` option.'
        )

    if config.workflow.t2star_space and not config.workflow.combine_t2star:
        parser.error('--t2star-space is only used with --combine-t2star.')

    masktype = config.workflow.masktype or ()
    if 'none' in masktype and len(set(masktype)) > 1:
        parser.error('`--masktype none` cannot be combined with other mask types.')

    _check_tedana_inputs(parser)

    if not config.execution.notrack:
        import importlib.util

        if importlib.util.find_spec('sentry_sdk') is None:
            config.execution.notrack = True
            config.loggers.cli.warning('Telemetry disabled because sentry_sdk is not installed.')
        else:
            config.loggers.cli.info(
                'Telemetry system to collect crashes and errors is enabled '
                '- thanks for your feedback!. Use option ``--notrack`` to opt out.'
            )

    # Retrieve logging level
    build_log = config.loggers.cli

    # Load base plugin_settings from file if --use-plugin
    if opts.use_plugin is not None:
        import yaml

        with open(opts.use_plugin) as f:
            plugin_settings = yaml.safe_load(f)
        _plugin = plugin_settings.get('plugin')
        if _plugin:
            config.nipype.plugin = _plugin
            config.nipype.plugin_args = plugin_settings.get('plugin_args', {})
            config.nipype.nprocs = opts.nprocs or config.nipype.plugin_args.get(
                'n_procs', config.nipype.nprocs
            )

    # Resource management options
    # Note that we're making strong assumptions about valid plugin args
    # This may need to be revisited if people try to use batch plugins
    if 1 < config.nipype.nprocs < config.nipype.omp_nthreads:
        build_log.warning(
            f'Per-process threads (--omp-nthreads={config.nipype.omp_nthreads}) exceed '
            f'total threads (--nthreads/--n_cpus={config.nipype.nprocs})'
        )

    bids_dir = config.execution.bids_dir
    output_dir = config.execution.output_dir
    derivatives = config.execution.derivatives
    work_dir = config.execution.work_dir
    version = config.environment.version

    # Wipe out existing work_dir
    if opts.clean_workdir and work_dir.exists():
        from niworkflows.utils.misc import clean_directory

        build_log.info(f'Clearing previous fMRIPost-tedana working directory: {work_dir}')
        if not clean_directory(work_dir):
            build_log.warning(f'Could not clear all contents of working directory: {work_dir}')

    # Update the config with an empty dict to trigger initialization of all config
    # sections (we used `init=False` above).
    # This must be done after cleaning the work directory, or we could delete an
    # open SQLite database
    config.from_dict({})

    # Ensure input and output folders are not the same
    if output_dir == bids_dir:
        recommended_path = bids_dir / 'derivatives' / f'fmripost_tedana-{version.split("+")[0]}'
        parser.error(
            'The selected output folder is the same as the input BIDS folder. '
            f'Please modify the output path (suggestion: {recommended_path}.'
        )

    if bids_dir in work_dir.parents:
        parser.error(
            'The selected working directory is a subdirectory of the input BIDS folder. '
            'Please modify the output path.'
        )

    # Validate raw inputs if running in raw+derivatives mode.
    if derivatives and not opts.skip_bids_validation:
        from fmripost_tedana.utils.bids import validate_input_dir

        build_log.info(
            'Making sure the input data is BIDS compliant (warnings can be ignored in most cases).'
        )
        validate_input_dir(
            config.environment.exec_env,
            bids_dir,
            config.execution.participant_label,
        )

    # Setup directories
    config.execution.log_dir = config.execution.output_dir / 'logs'
    # Check and create output and working directories
    config.execution.log_dir.mkdir(exist_ok=True, parents=True)
    work_dir.mkdir(exist_ok=True, parents=True)

    # Force initialization of the BIDSLayout
    config.execution.init()
    all_subjects = config.execution.layout.get_subjects()
    if config.execution.participant_label is None:
        config.execution.participant_label = all_subjects

    participant_label = set(config.execution.participant_label)
    missing_subjects = participant_label - set(all_subjects)
    if missing_subjects:
        parser.error(
            'One or more participant labels were not found in the BIDS directory: '
            f'{", ".join(missing_subjects)}.'
        )

    config.execution.participant_label = sorted(participant_label)
