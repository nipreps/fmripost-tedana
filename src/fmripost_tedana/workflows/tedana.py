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
"""Workflows to denoise multi-echo BOLD data with tedana.

.. autofunction:: init_tedana_wf
.. autofunction:: tree_uses_external_regressors
.. autofunction:: init_carpetplot_wf

"""

from functools import cache
from pathlib import Path

from fmripost.workflows.runs import estimate_datasink_mem_gb
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from fmripost_tedana import config

#: tedana's images, which are in the BOLD reference (``func``), as
#: (output of :class:`~fmripost_tedana.interfaces.tedana.Tedana`, entities).
#: The BOLD series, the T2* and S0 maps are also resampled to the other output spaces.
NATIVE_DERIVATIVES = (
    ('optcom', {'desc': 'optcom', 'suffix': 'bold', 'compress': True}),
    ('t2star', {'suffix': 'T2starmap', 'compress': True}),
    ('s0', {'suffix': 'S0map', 'compress': True}),
    ('adaptive_mask', {'desc': 'adaptiveGoodSignal', 'suffix': 'mask', 'compress': True}),
    ('ica_components', {'desc': 'ICA', 'suffix': 'components', 'compress': True}),
)
#: tedana's outputs that are not images, which are written whatever the output spaces
TABULAR_DERIVATIVES = (
    ('ica_mixing', {'desc': 'ICA', 'suffix': 'mixing', 'extension': '.tsv'}),
    ('metrics', {'desc': 'tedana', 'suffix': 'metrics', 'extension': '.tsv'}),
    ('metrics_json', {'desc': 'tedana', 'suffix': 'metrics', 'extension': '.json'}),
)


def denoising_methods() -> list[str]:
    """The denoising methods of ``--denoising-method`` (each once).

    By default, no denoised series is written, as in fMRIPost-AROMA: tedana's ICA mixing
    matrix and the classification of its components are its outputs. ``--tedort`` alone
    requests the ``orthaggr`` series, which is how tedana itself denoises with it.
    """
    if config.workflow.denoise_method:
        return list(dict.fromkeys(config.workflow.denoise_method))

    return ['orthaggr'] if config.workflow.tedort else []


def denoised_outputs() -> tuple:
    """The denoised BOLD series, as (output of :func:`init_tedana_wf`, entities).

    The series of each method of :func:`denoising_methods` is named as fMRIPost-AROMA's,
    e.g., ``desc-nonaggrDenoised_bold``.
    """
    return tuple(
        (f'{method}Denoised', {'desc': f'{method}Denoised', 'suffix': 'bold', 'compress': True})
        for method in denoising_methods()
    )


@cache
def tree_uses_external_regressors(tree: str) -> bool:
    """Whether a decision tree compares the components to external regressors.

    Such a tree has an ``external_regressor_config``. ``tree`` is a tree packaged with
    tedana, a JSON file, or a URL, which tedana loads and validates as it will when it runs.

    >>> tree_uses_external_regressors('tedana_orig')
    False
    """
    import tempfile

    from tedana.selection.component_selector import load_config

    with tempfile.TemporaryDirectory() as tmpdir:
        tree_config = load_config(tree, out_dir=tmpdir)

    return bool(tree_config.get('external_regressor_config'))


def init_tedana_wf(
    *,
    bold_file: str,
    echo_times: list[float],
    skip_vols: int,
    mem_gb: float,
    native_outputs: bool = True,
    tree: str | None = None,
    t2star: str | None = None,
    t2star_source: str | None = None,
    combined_t2star: bool = False,
    mixing: str | None = None,
    external_regressors: dict | None = None,
    inputs_description: str | None = None,
    bold_shape: tuple | None = None,
    name: str = 'tedana_wf',
):
    """Denoise the echoes of one multi-echo BOLD run with tedana.

    tedana fits T2* and S0 in each voxel, combines the echoes, decomposes the
    combined data with PCA and ICA, classifies the ICA components as BOLD-like
    or noise based on their TE-dependence, and removes the noise components.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost_tedana.utils.docs import mock_config
            from fmripost_tedana.workflows.tedana import init_tedana_wf

            with mock_config():
                wf = init_tedana_wf(
                    bold_file='sub-01_task-rest_bold.nii.gz',
                    echo_times=[0.015, 0.03, 0.045],
                    skip_vols=0,
                    mem_gb=1,
                )

    Parameters
    ----------
    bold_file : :obj:`str`
        The name the outputs are based on: the run's BOLD series, without an echo entity.
    echo_times : :obj:`list` of :obj:`float`
        Echo time of each echo, in seconds.
    skip_vols : :obj:`int`
        Number of non-steady-state volumes at the beginning of the run.
        tedana removes them, so they are not in the outputs.
    mem_gb : :obj:`float`
        Memory that tedana is expected to need, in GB.
    native_outputs : :obj:`bool`
        Whether to write tedana's images, and the denoised series, in the BOLD reference
        (``func``; the denoised series are computed for the carpet plots either way).
        Its tables (the ICA mixing matrix and the component metrics) are always written.
    tree : :obj:`str` or None
        Decision tree (by default, ``--tree``).
    t2star : :obj:`str` or None
        T2* map in the BOLD reference, given to tedana instead of estimating T2* and S0.
        Without it, there is no S0 map.
    t2star_source : :obj:`str` or None
        Where ``t2star`` comes from: ``'fmriprep'``, or the name of its dataset.
    combined_t2star : :obj:`bool`
        Whether the T2* map given to tedana is combined across runs
        (``--combine-t2star``), and comes from the ``t2star`` input, not from ``t2star``.
    mixing : :obj:`str` or None
        ICA mixing matrix, given to tedana instead of running its PCA and ICA.
        Rows of zeros at its beginning (the non-steady-state volumes, in
        fMRIPost-AROMA's) are dropped.
    external_regressors : :obj:`dict` or None
        Files of external regressors, as ``{name: (TSV, columns or None)}``, combined into
        one TSV for tedana, when the decision tree uses them
        (see :func:`tree_uses_external_regressors`).
    inputs_description : :obj:`str` or None
        Description of the inputs, from ``--tedana-inputs``, added to the boilerplate.
    bold_shape : :obj:`tuple` or None
        Shape of an echo's series, to estimate the memory that writing out a series, or
        the maps of the components (at most one per volume), needs.
    name : :obj:`str`
        Name of the workflow.

    Inputs
    ------
    echo_files
        Preprocessed BOLD series of each echo, in the BOLD reference, ordered by echo.
    bold_mask
        Brain mask in the space of ``echo_files``.
    t2star
        T2* map combined across runs, in the BOLD reference (with ``combined_t2star``).
    warnings
        Warnings about the run, shown in the summary of the visual report.

    Outputs
    -------
    optcom
        The optimally combined BOLD series.
    t2star, s0
        The T2* and S0 maps.
    ica_mixing, metrics
        The ICA mixing matrix, and the metrics and classification of the components,
        to denoise the data in other spaces.
    <method>Denoised
        The optimally combined series, denoised with each method of ``--denoising-method``
        (see :func:`denoised_outputs`), in the BOLD reference.
    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from tedana import __version__ as tedana_version

    from fmripost_tedana.interfaces.bids import DerivativesDataSink
    from fmripost_tedana.interfaces.tedana import (
        CopyTedanaReport,
        KappaRhoRPT,
        Tedana,
        TedanaComponentsRPT,
        TedanaDenoise,
        TedanaMethods,
        TedanaSummary,
    )

    workflow = Workflow(name=name)

    tedpca = config.workflow.tedpca
    if isinstance(tedpca, float):
        tedpca_desc = f'the components explaining {tedpca:.0%} of the variance were kept'
    elif isinstance(tedpca, int):
        tedpca_desc = f'{tedpca} components were kept'
    else:
        tedpca_desc = f'the number of components was selected with the "{tedpca}" method'

    echo_times_desc = ', '.join(f'{te * 1000:.4g}' for te in echo_times)
    dummy_desc = ''
    if skip_vols:
        dummy_desc = f'The first {skip_vols} volumes were removed as non-steady states.\n'

    masktype = config.workflow.masktype or ['dropout']
    if 'none' in masktype:
        mask_desc = "All of the echoes were used in every voxel of *fMRIPrep*'s brain mask.\n"
    else:
        mask_criteria = {
            'dropout': 'signal dropout',
            'decay': 'the absence of signal decay across echoes',
        }
        mask_desc = (
            'An adaptive mask identified, in each voxel, the echoes with good signal, '
            f'based on {" and ".join(mask_criteria[method] for method in masktype)}.\n'
        )

    tree = tree or config.workflow.tree
    fit_desc = 'log-linear' if config.workflow.fittype == 'loglin' else 'monoexponential'
    if combined_t2star:
        t2star_desc = (
            'The echoes were combined with a weighted average, with weights based on the T2* '
            'map combined across runs [@posse1999].\n'
        )
    elif t2star_source == 'fmriprep':
        t2star_desc = (
            f'T2* was not re-estimated: the echoes were combined with a weighted average, '
            f'with weights based on the T2* map that *fMRIPrep* had estimated with a {fit_desc} '
            "fit, with *tedana*'s `t2smap` [@posse1999].\n"
        )
    elif t2star:
        t2star_desc = (
            'The echoes were combined with a weighted average, with weights based on a T2* '
            f'map from the "{t2star_source}" dataset [@posse1999].\n'
        )
    else:
        t2star_desc = (
            f'T2* and S0 were estimated in each voxel with a {fit_desc} fit to the echoes, and '
            'the echoes were combined with a weighted average, with weights based on the '
            'estimated T2* [@posse1999].\n'
        )
        if config.workflow.fittype == 'curvefit' and config.workflow.interpolate_failing_voxels:
            t2star_desc += (
                'In the voxels where the fit failed, T2* and S0 were interpolated from their '
                'nearest neighbors where it did not.\n'
            )

    # The master seed is set when the configuration is initialized;
    # otherwise (e.g., when building the workflow for the documentation) use tedana's default
    seed = config.seeds.master if config.seeds.master is not None else 42
    if config.workflow.ica_method == 'robustica':
        ica_desc = (
            f'with *robustica* [@anglada2022robustica], which ran FastICA '
            f'{config.workflow.n_robust_runs} times and clustered the components of the runs '
            f'into robust ones (random seed: {seed})'
        )
        iterations_desc = (
            f'Each run of FastICA ran for at most {config.workflow.maxit} iterations.\n'
        )
    else:
        ica_desc = f'(random seed: {seed})'
        iterations_desc = (
            f'The ICA ran for at most {config.workflow.maxit} iterations, and was restarted '
            f'with a new seed at most {config.workflow.maxrestart} times if it did not converge '
            'or if no component was classified as BOLD-like.\n'
        )

    if mixing:
        ica_sentence = (
            'The optimally combined data were not decomposed: the components of a given ICA '
            f'mixing matrix ({Path(mixing).name}) were used.\n'
        )
        iterations_desc = ''
    else:
        ica_sentence = (
            'The optimally combined data were decomposed with a principal component analysis '
            f'(PCA), for which {tedpca_desc}, then with an independent component analysis (ICA) '
            f'{ica_desc}.\n'
        )

    external_desc = ''
    if external_regressors:
        external_desc = (
            ', and on their fit to external regressors '
            f'({", ".join(sorted(external_regressors))}), as the tree specifies'
        )

    tree_name = Path(tree).name if Path(tree).suffix == '.json' else tree
    extra_desc = f'{inputs_description.strip()}\n' if inputs_description else ''
    workflow.__desc__ = f"""\
The {len(echo_times)} echoes of the BOLD series (echo times: {echo_times_desc} ms) were \
denoised with *tedana* {tedana_version} [@tedana; @kundu2012; @kundu2013].
{dummy_desc}{mask_desc}\
{t2star_desc}\
{ica_sentence}\
The ICA components were classified as BOLD-like or noise with the "{tree_name}" \
decision tree, based on the TE-dependence of their signal{external_desc}.
{_denoising_desc()}\
{iterations_desc}\
{_options_desc()}\
{extra_desc}\
The methods of each run, as described by *tedana* (including the numbers of components), \
are in the run's section of this report.
"""

    inputnode = pe.Node(
        niu.IdentityInterface(fields=['echo_files', 'bold_mask', 't2star', 'warnings']),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'optcom',
                't2star',
                's0',
                'adaptive_mask',
                'ica_mixing',
                'metrics',
                *dict(denoised_outputs()),
            ],
        ),
        name='outputnode',
    )

    # By default, --omp-nthreads may exceed --nthreads (e.g., with --nthreads 1),
    # but the node cannot get more processors than the plugin has
    omp_nthreads = config.nipype.omp_nthreads
    n_threads = min(omp_nthreads, config.nipype.nprocs or omp_nthreads)
    tedana = pe.Node(
        Tedana(
            echo_times=echo_times,
            dummy_scans=skip_vols,
            masktype=list(config.workflow.masktype),
            fittype=config.workflow.fittype,
            interpolate_failing_voxels=config.workflow.interpolate_failing_voxels,
            combmode=config.workflow.combmode,
            tedpca=config.workflow.tedpca,
            tree=str(tree),
            ica_method=config.workflow.ica_method,
            n_robust_runs=config.workflow.n_robust_runs,
            fixed_seed=seed,
            maxit=config.workflow.maxit,
            maxrestart=config.workflow.maxrestart,
            tedort=config.workflow.tedort,
            gscontrol=config.workflow.gscontrol,
            png_cmap=config.workflow.png_cmap,
            n_threads=n_threads,
            backend=config.workflow.backend,
        ),
        name='tedana',
        mem_gb=mem_gb,
        n_procs=n_threads,
    )
    if config.workflow.n_independent_echos is not None:
        tedana.inputs.n_independent_echos = config.workflow.n_independent_echos

    if combined_t2star:
        workflow.connect([(inputnode, tedana, [('t2star', 't2smap')])])
    elif t2star:
        tedana.inputs.t2smap = t2star

    if mixing:
        from fmripost_tedana.utils.tedana_inputs import drop_padded_rows

        # tedana expects no rows for the volumes it removes
        drop_padding = pe.Node(
            niu.Function(function=drop_padded_rows, output_names=['out_file']),
            name='drop_padding',
        )
        drop_padding.inputs.mixing_file = mixing
        workflow.connect([(drop_padding, tedana, [('out_file', 'mixing_file')])])

    if external_regressors:
        from fmripost_tedana.utils.tedana_inputs import combine_regressors

        names = sorted(external_regressors)
        combine = pe.Node(
            niu.Function(
                function=combine_regressors,
                input_names=['regressors_files', 'columns', 'names'],
                output_names=['out_file'],
            ),
            name='combine_regressors',
        )
        combine.inputs.regressors_files = [external_regressors[name][0] for name in names]
        combine.inputs.columns = [external_regressors[name][1] for name in names]
        combine.inputs.names = names
        workflow.connect([(combine, tedana, [('out_file', 'external_regressors')])])

    has_s0 = not (t2star or combined_t2star)
    workflow.connect([
        (inputnode, tedana, [
            ('echo_files', 'in_files'),
            ('bold_mask', 'mask'),
        ]),
        (tedana, outputnode, [
            ('optcom', 'optcom'),
            ('t2star', 't2star'),
            ('adaptive_mask', 'adaptive_mask'),
            ('ica_mixing', 'ica_mixing'),
            ('metrics', 'metrics'),
        ]),
    ])  # fmt:skip
    if has_s0:
        workflow.connect([(tedana, outputnode, [('s0', 's0')])])

    derivatives = TABULAR_DERIVATIVES
    if native_outputs:
        derivatives = NATIVE_DERIVATIVES + TABULAR_DERIVATIVES

    for output, entities in derivatives:
        if output == 's0' and not has_s0:
            continue

        ds_output = pe.Node(
            DerivativesDataSink(
                base_directory=config.execution.output_dir,
                source_file=bold_file,
                **entities,
            ),
            name=f'ds_{output}',
            mem_gb=estimate_datasink_mem_gb(
                bold_shape if output in ('optcom', 'ica_components') else None
            ),
        )
        workflow.connect([(tedana, ds_output, [(output, 'in_file')])])

    # The rejected components are removed from the optimally combined data with each
    # method, in the BOLD reference (other spaces are denoised in their own workflows)
    for method, (output, entities) in zip(denoising_methods(), denoised_outputs(), strict=True):
        denoise = pe.Node(
            TedanaDenoise(method=method),
            name=f'denoise_{method}',
            mem_gb=mem_gb,
        )
        workflow.connect([
            (tedana, denoise, [
                ('optcom', 'bold_file'),
                ('adaptive_mask', 'mask_file'),
                ('ica_mixing', 'mixing'),
                ('metrics', 'metrics'),
            ]),
            (denoise, outputnode, [('denoised_file', output)]),
        ])  # fmt:skip
        if native_outputs:
            ds_denoised = pe.Node(
                DerivativesDataSink(
                    base_directory=config.execution.output_dir,
                    source_file=bold_file,
                    **entities,
                ),
                name=f'ds_{output}',
                mem_gb=estimate_datasink_mem_gb(bold_shape),
            )
            workflow.connect([(denoise, ds_denoised, [('denoised_file', 'in_file')])])

    # tedana's own report, with its figures and its description of the methods
    copy_report = pe.Node(
        CopyTedanaReport(
            output_dir=str(config.execution.output_dir),
            source_file=bold_file,
        ),
        name='copy_report',
        run_without_submitting=True,
    )
    workflow.connect([(tedana, copy_report, [('out_dir', 'out_dir')])])

    summary = pe.Node(
        TedanaSummary(echo_times=echo_times, dummy_scans=skip_vols),
        name='summary',
    )
    workflow.connect([
        (inputnode, summary, [('warnings', 'warnings')]),
        (tedana, summary, [('metrics', 'metrics')]),
        (copy_report, summary, [('report_link', 'report_link')]),
    ])  # fmt:skip

    methods = pe.Node(TedanaMethods(), name='methods')
    workflow.connect([
        (tedana, methods, [
            ('report_txt', 'report_txt'),
            ('references', 'references'),
        ]),
    ])  # fmt:skip

    # The components, as fMRIPost-AROMA plots its own, and their kappa and rho
    components_rpt = pe.Node(TedanaComponentsRPT(), name='components_rpt', mem_gb=mem_gb)
    kappa_rho_rpt = pe.Node(KappaRhoRPT(), name='kappa_rho_rpt')
    workflow.connect([
        (inputnode, components_rpt, [('bold_mask', 'report_mask')]),
        (tedana, components_rpt, [
            ('optcom', 'in_file'),
            ('ica_zmaps', 'zmaps'),
            ('ica_mixing', 'mixing'),
            ('metrics', 'metrics'),
        ]),
        (tedana, kappa_rho_rpt, [('metrics', 'metrics')]),
    ])  # fmt:skip
    for reportlet, desc in ((components_rpt, 'tedanaComponents'), (kappa_rho_rpt, 'kappaRho')):
        ds_reportlet = pe.Node(
            DerivativesDataSink(
                base_directory=config.execution.output_dir,
                source_file=bold_file,
                datatype='figures',
                desc=desc,
                suffix='bold',
                extension='.svg',
            ),
            name=f'ds_report_{reportlet.name}',
            mem_gb=estimate_datasink_mem_gb(),
        )
        workflow.connect([(reportlet, ds_reportlet, [('out_report', 'in_file')])])

    for reportlet, desc in ((summary, 'tedana'), (methods, 'tedanaMethods')):
        ds_reportlet = pe.Node(
            DerivativesDataSink(
                base_directory=config.execution.output_dir,
                source_file=bold_file,
                datatype='figures',
                desc=desc,
                suffix='bold',
                extension='.html',
            ),
            name=f'ds_report_{reportlet.name}',
            mem_gb=estimate_datasink_mem_gb(),
        )
        workflow.connect([(reportlet, ds_reportlet, [('out_report', 'in_file')])])

    # tedana's figures, which vary with its options (see TEDANA_FIGURES)
    ds_report_figures = pe.MapNode(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            source_file=bold_file,
            datatype='figures',
            suffix='bold',
            extension='.svg',
        ),
        iterfield=['in_file', 'desc'],
        name='ds_report_figures',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([
        (tedana, ds_report_figures, [
            ('figures', 'in_file'),
            ('figure_descs', 'desc'),
        ]),
    ])  # fmt:skip

    return workflow


def init_carpetplot_wf(
    *,
    bold_file: str,
    series: tuple[str, ...],
    metadata: dict,
    skip_vols: int,
    segmentation: str,
    coreg_xfms: list[str],
    mem_gb: float,
    name: str = 'carpetplot_wf',
):
    """Plot tedana's BOLD series with fMRIPrep's carpet plots, in the BOLD reference.

    The plots are those of fMRIPrep and fMRIPost-AROMA (``FMRISummary``): the head motion
    and framewise displacement from fMRIPrep's confounds, over a carpet plot of the
    voxels, grouped by tissue.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost_tedana.utils.docs import mock_config
            from fmripost_tedana.workflows.tedana import init_carpetplot_wf

            with mock_config():
                wf = init_carpetplot_wf(
                    bold_file='sub-01_task-rest_bold.nii.gz',
                    series=('optcom', 'nonaggrDenoised'),
                    metadata={'RepetitionTime': 2.0},
                    skip_vols=0,
                    segmentation='template',
                    coreg_xfms=['from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt'],
                    mem_gb=1,
                )

    Parameters
    ----------
    bold_file : :obj:`str`
        The name the reportlets are based on.
    series : :obj:`tuple` of :obj:`str`
        Names of the BOLD series to plot, each an input of the workflow, and the
        ``desc`` of its carpet plot (``<series>Carpetplot``).
    metadata : :obj:`dict`
        Metadata of the BOLD series.
    skip_vols : :obj:`int`
        Number of non-steady-state volumes, which tedana removed from its outputs,
        and which are removed from the confounds.
    segmentation : {'template', 'dseg'}
        Where the voxels' tissues come from: fMRIPrep's carpet-plot parcellation of
        MNI152NLin2009cAsym (``template``; cortical and deep gray matter, white matter and
        CSF, and cerebellum), or the anatomical segmentation (``dseg``; gray matter, and
        white matter and CSF).
    coreg_xfms : :obj:`list` of :obj:`str`
        fMRIPrep's transforms from the BOLD reference to the anatomical space, in order.

    Inputs
    ------
    <series>
        BOLD series in the BOLD reference.
    bold_mask
        Brain mask in the BOLD reference.
    confounds_file
        fMRIPrep's confounds.
    std2anat_xfm
        fMRIPrep's transform from MNI152NLin2009cAsym to the anatomical space
        (``template`` segmentation).
    anat_dseg
        fMRIPrep's anatomical segmentation (``dseg`` segmentation).
    """
    from fmripost.interfaces.confounds import FMRISummary
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.fixes import FixHeaderApplyTransforms as ApplyTransforms
    from templateflow.api import get as get_template

    from fmripost_tedana.interfaces.bids import DerivativesDataSink

    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                *series,
                'bold_mask',
                'confounds_file',
                'std2anat_xfm',
                'anat_dseg',
            ],
        ),
        name='inputnode',
    )

    # The tissues, on the grid of the BOLD series. ANTs maps the points of the BOLD
    # reference through each transform in turn: the inverse of each coregistration
    # transform, and then the transform from the anatomical space to the template.
    resample_segmentation = pe.Node(
        ApplyTransforms(
            dimension=3,
            interpolation='MultiLabel',
            args='-u int',
        ),
        name='resample_segmentation',
        mem_gb=1,
    )
    workflow.connect([
        (inputnode, resample_segmentation, [('bold_mask', 'reference_image')]),
    ])  # fmt:skip
    if segmentation == 'template':
        resample_segmentation.inputs.input_image = str(
            get_template(
                'MNI152NLin2009cAsym',
                resolution=1,
                desc='carpet',
                suffix='dseg',
                extension=['.nii', '.nii.gz'],
            ),
        )
        resample_segmentation.inputs.invert_transform_flags = [True] * len(coreg_xfms) + [False]
        merge_xfms = pe.Node(
            niu.Function(function=_join_xfms, output_names=['out']),
            name='merge_xfms',
            run_without_submitting=True,
        )
        merge_xfms.inputs.coreg_xfms = list(coreg_xfms)
        workflow.connect([
            (inputnode, merge_xfms, [('std2anat_xfm', 'std2anat_xfm')]),
            (merge_xfms, resample_segmentation, [('out', 'transforms')]),
        ])  # fmt:skip
    else:
        resample_segmentation.inputs.invert_transform_flags = [True] * len(coreg_xfms)
        resample_segmentation.inputs.transforms = list(coreg_xfms)
        workflow.connect([(inputnode, resample_segmentation, [('anat_dseg', 'input_image')])])

    parcels = pe.Node(
        niu.Function(function=_carpet_parcellation),
        name='parcels',
    )
    parcels.inputs.source = segmentation

    # tedana removed the non-steady-state volumes from its outputs
    confounds = pe.Node(
        niu.Function(function=_drop_volumes),
        name='confounds',
    )
    confounds.inputs.skip_vols = skip_vols
    workflow.connect([
        (inputnode, confounds, [('confounds_file', 'confounds_file')]),
        (resample_segmentation, parcels, [('output_image', 'segmentation')]),
    ])  # fmt:skip

    for bold_series in series:
        carpetplot = pe.Node(
            FMRISummary(
                tr=metadata['RepetitionTime'],
                confounds_list=[
                    ('trans_x', 'mm', 'x'),
                    ('trans_y', 'mm', 'y'),
                    ('trans_z', 'mm', 'z'),
                    # fMRIPrep's rotations are in radians, and are plotted as they are
                    ('rot_x', 'rad', 'pitch'),
                    ('rot_y', 'rad', 'roll'),
                    ('rot_z', 'rad', 'yaw'),
                    ('framewise_displacement', 'mm', 'FD'),
                ],
            ),
            name=f'carpetplot_{bold_series}',
            mem_gb=mem_gb,
        )
        ds_carpetplot = pe.Node(
            DerivativesDataSink(
                base_directory=config.execution.output_dir,
                source_file=bold_file,
                datatype='figures',
                desc=f'{bold_series}Carpetplot',
                suffix='bold',
                extension='.svg',
            ),
            name=f'ds_report_{bold_series}_carpetplot',
            mem_gb=estimate_datasink_mem_gb(),
        )
        workflow.connect([
            (inputnode, carpetplot, [(bold_series, 'in_nifti')]),
            (confounds, carpetplot, [('out', 'confounds_file')]),
            (parcels, carpetplot, [('out', 'in_segm')]),
            (carpetplot, ds_carpetplot, [('out_file', 'in_file')]),
        ])  # fmt:skip

    return workflow


def _join_xfms(coreg_xfms, std2anat_xfm):
    """List the coregistration transforms, and then the transform from the template.

    A nipype node cannot have an input named ``items``: it hides the ``items`` method
    of the node's inputs, which nipype calls to list the inputs of a workflow.
    """
    return [*coreg_xfms, std2anat_xfm]


def _carpet_parcellation(segmentation, source):
    """Label the tissues of the carpet plot, as fMRIPrep's ``FMRISummary`` groups them.

    Labels: 1, cortical gray matter; 2, deep gray matter; 3, white matter and CSF;
    5, cerebellum. fMRIPrep's deep white matter and CSF (4) and crown (6) masks are not
    in its derivatives. The anatomical segmentation (``dseg``) only distinguishes gray
    matter (1) from white matter and CSF (3).
    """
    from pathlib import Path

    import nibabel as nb
    import numpy as np

    img = nb.load(segmentation)
    lut = np.zeros((256,), dtype='uint8')
    if source == 'template':
        lut[100:201] = 1  # Cortical GM
        lut[30:99] = 2  # Deep GM
        lut[1:11] = 3  # WM+CSF
        lut[255] = 5  # Cerebellum
    else:
        lut[1] = 1  # GM
        lut[2:4] = 3  # WM and CSF

    seg = lut[np.clip(np.asanyarray(img.dataobj).astype(np.int64), 0, 255)]
    out_img = img.__class__(seg.astype('uint8'), img.affine, img.header)
    out_img.set_data_dtype('uint8')
    out_file = Path('segments.nii.gz').absolute()
    out_img.to_filename(out_file)
    return str(out_file)


def _drop_volumes(confounds_file, skip_vols):
    """Remove the first ``skip_vols`` rows of a confounds file."""
    from pathlib import Path

    import pandas as pd

    confounds = pd.read_table(confounds_file)
    out_file = Path('confounds.tsv').absolute()
    confounds.iloc[skip_vols:].to_csv(out_file, sep='\t', index=False, na_rep='n/a')
    return str(out_file)


def _denoising_desc():
    """Describe the denoising methods, for the boilerplate."""
    descs = {
        'aggr': (
            'the rejected components were regressed out of the optimally combined data '
            '("aggressive" denoising)'
        ),
        'nonaggr': (
            'all of the components were fit to the optimally combined data, and the fit of '
            'the rejected components was subtracted, so that the variance they share with the '
            'accepted components was kept ("non-aggressive" denoising)'
        ),
        'orthaggr': (
            'the part of the rejected components orthogonal to the accepted components was '
            'regressed out of the optimally combined data ("orthogonalized aggressive" '
            'denoising)'
        ),
    }
    methods = [descs[method] for method in denoising_methods()]
    if not methods:
        return (
            'No denoised series was written (see `--denoising-method`): the ICA mixing '
            'matrix and the classification of the components can be used to denoise the '
            'data.\n'
        )

    if len(methods) == 1:
        return f'To denoise the data, {methods[0]}.\n'

    return (
        'The data were denoised with each of these methods, in separate outputs: '
        + '; '.join(f'({i}) {desc}' for i, desc in enumerate(methods, start=1))
        + '.\n'
    )


def _options_desc():
    """Describe tedana's options that are off by default, for the boilerplate."""
    options = []
    if config.workflow.gscontrol:
        methods = {
            'gsr': 'global signal regression',
            'mir': 'minimum image regression [@kundu2013]',
        }
        options.append(
            'Spatially diffuse noise was removed with '
            + ' and '.join(methods[method] for method in config.workflow.gscontrol)
            + '.'
        )

    if config.workflow.tedort:
        options.append(
            "In *tedana*'s own outputs and report, the rejected components were orthogonalized "
            'with respect to the accepted components before denoising.'
        )

    if config.workflow.n_independent_echos is not None:
        options.append(
            'The goodness-of-fit metrics of the components (F statistics) assumed '
            f'{config.workflow.n_independent_echos} independent echoes.'
        )

    return ''.join(f'{option}\n' for option in options)
