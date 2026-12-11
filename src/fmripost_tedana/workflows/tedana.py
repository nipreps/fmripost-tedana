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

"""

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from fmripost_tedana import config

#: tedana's images, which are in the native BOLD space, as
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
    """The denoising methods of ``--denoising-method`` (each once), or their default."""
    if config.workflow.denoise_method:
        return list(dict.fromkeys(config.workflow.denoise_method))

    return ['orthaggr' if config.workflow.tedort else 'nonaggr']


def denoised_outputs() -> tuple:
    """The denoised BOLD series, as (output of :func:`init_tedana_wf`, entities).

    The series of each method of ``--denoising-method`` is named as fMRIPost-AROMA's,
    e.g., ``desc-nonaggrDenoised_bold``.
    """
    return tuple(
        (f'{method}Denoised', {'desc': f'{method}Denoised', 'suffix': 'bold', 'compress': True})
        for method in denoising_methods()
    )


def init_tedana_wf(
    *,
    bold_file: str,
    echo_times: list[float],
    skip_vols: int,
    mem_gb: float,
    native_outputs: bool = True,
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
        Whether to write tedana's images, and the denoised series, in the native BOLD space.
        Its tables (the ICA mixing matrix and the component metrics) are always written.
    name : :obj:`str`
        Name of the workflow.

    Inputs
    ------
    echo_files
        Preprocessed BOLD series of each echo, in the native BOLD space, ordered by echo.
    bold_mask
        Brain mask in the space of ``echo_files``.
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
    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from tedana import __version__ as tedana_version

    from fmripost_tedana.interfaces.bids import DerivativesDataSink
    from fmripost_tedana.interfaces.tedana import (
        CopyTedanaReport,
        Tedana,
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

    fit_desc = 'log-linear' if config.workflow.fittype == 'loglin' else 'monoexponential'
    # The master seed is set when the configuration is initialized;
    # otherwise (e.g., when building the workflow for the documentation) use tedana's default
    seed = config.seeds.master if config.seeds.master is not None else 42
    workflow.__desc__ = f"""\
The {len(echo_times)} echoes of the BOLD series (echo times: {echo_times_desc} ms) were \
denoised with *tedana* {tedana_version} [@tedana; @kundu2012; @kundu2013].
{dummy_desc}An adaptive mask identified, in each voxel, the echoes with good signal.
T2* and S0 were estimated in each voxel with a {fit_desc} fit to the echoes, and the echoes \
were combined with a weighted average, with weights based on the estimated T2* [@posse1999].
The optimally combined data were decomposed with a principal component analysis (PCA), \
for which {tedpca_desc}, then with an independent component analysis (ICA) \
(random seed: {seed}).
The ICA components were classified as BOLD-like or noise with the "{config.workflow.tree}" \
decision tree, based on the TE-dependence of their signal.
{_denoising_desc()}\
The ICA ran for at most {config.workflow.maxit} iterations, and was restarted with a new \
seed at most {config.workflow.maxrestart} times if it did not converge or if no component \
was classified as BOLD-like.
{_options_desc()}\
The methods of each run, as described by *tedana* (including the numbers of components), \
are in the run's section of this report.
"""

    inputnode = pe.Node(
        niu.IdentityInterface(fields=['echo_files', 'bold_mask', 'warnings']),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['optcom', 't2star', 's0', 'ica_mixing', 'metrics']),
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
            fittype=config.workflow.fittype,
            combmode=config.workflow.combmode,
            tedpca=config.workflow.tedpca,
            tree=config.workflow.tree,
            fixed_seed=seed,
            maxit=config.workflow.maxit,
            maxrestart=config.workflow.maxrestart,
            tedort=config.workflow.tedort,
            gscontrol=config.workflow.gscontrol,
            png_cmap=config.workflow.png_cmap,
            n_threads=n_threads,
        ),
        name='tedana',
        mem_gb=mem_gb,
        n_procs=n_threads,
    )
    workflow.connect([
        (inputnode, tedana, [
            ('echo_files', 'in_files'),
            ('bold_mask', 'mask'),
        ]),
        (tedana, outputnode, [
            ('optcom', 'optcom'),
            ('t2star', 't2star'),
            ('s0', 's0'),
            ('ica_mixing', 'ica_mixing'),
            ('metrics', 'metrics'),
        ]),
    ])  # fmt:skip

    derivatives = TABULAR_DERIVATIVES
    if native_outputs:
        derivatives = NATIVE_DERIVATIVES + TABULAR_DERIVATIVES

    for output, entities in derivatives:
        ds_output = pe.Node(
            DerivativesDataSink(
                base_directory=config.execution.output_dir,
                source_file=bold_file,
                **entities,
            ),
            name=f'ds_{output}',
            run_without_submitting=True,
        )
        workflow.connect([(tedana, ds_output, [(output, 'in_file')])])

    # The rejected components are removed from the optimally combined data with each
    # method, in the native BOLD space (other spaces are denoised in their own workflows)
    methods = zip(denoising_methods(), denoised_outputs(), strict=True) if native_outputs else ()
    for method, (output, entities) in methods:
        denoise = pe.Node(
            TedanaDenoise(method=method),
            name=f'denoise_{method}',
            mem_gb=mem_gb,
        )
        ds_denoised = pe.Node(
            DerivativesDataSink(
                base_directory=config.execution.output_dir,
                source_file=bold_file,
                **entities,
            ),
            name=f'ds_{output}',
            run_without_submitting=True,
        )
        workflow.connect([
            (tedana, denoise, [
                ('optcom', 'bold_file'),
                ('adaptive_mask', 'mask_file'),
                ('ica_mixing', 'mixing'),
                ('metrics', 'metrics'),
            ]),
            (denoise, ds_denoised, [('denoised_file', 'in_file')]),
        ])  # fmt:skip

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
            run_without_submitting=True,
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
        run_without_submitting=True,
    )
    workflow.connect([
        (tedana, ds_report_figures, [
            ('figures', 'in_file'),
            ('figure_descs', 'desc'),
        ]),
    ])  # fmt:skip

    return workflow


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

    return ''.join(f'{option}\n' for option in options)
