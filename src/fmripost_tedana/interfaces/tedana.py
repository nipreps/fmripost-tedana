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
"""Nipype interfaces for tedana."""

import html
import json
import os
from pathlib import Path

from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    InputMultiObject,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)

from fmripost_tedana.interfaces.reportlets import SummaryInterface, SummaryOutputSpec

#: Outputs of :class:`Tedana`, and the descriptions under which tedana registers them
#: in its ``desc-tedana_registry.json``
TEDANA_OUTPUTS = {
    'optcom': 'combined img',
    'denoised': 'denoised ts img',
    't2star': 't2star img',
    's0': 's0 img',
    'adaptive_mask': 'adaptive mask img',
    'ica_mixing': 'ICA mixing tsv',
    'ica_components': 'ICA components img',
    'ica_zmaps': 'z-scored ICA components img',
    'metrics': 'ICA metrics tsv',
    'metrics_json': 'ICA metrics json',
}

#: tedana's figures shown in the visual report, as (file in tedana's ``figures`` folder,
#: ``desc`` of the reportlet). Figures that tedana did not make (e.g., the S0 map,
#: which is not written for some fits) are left out.
TEDANA_FIGURES = (
    ('adaptive_mask.svg', 'adaptiveMask'),
    ('t2star_brain.svg', 't2starMap'),
    ('t2star_histogram.svg', 't2starHistogram'),
    ('s0_brain.svg', 's0Map'),
    ('s0_histogram.svg', 's0Histogram'),
    ('rmse_brain.svg', 'rmseMap'),
    ('rmse_timeseries.svg', 'rmseTimeseries'),
    ('pca_criteria.svg', 'pcaCriteria'),
    ('pca_variance_explained.svg', 'pcaVarianceExplained'),
)


class _TedanaInputSpec(BaseInterfaceInputSpec):
    in_files = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='Preprocessed BOLD series of each echo, in the same space, ordered by echo',
    )
    echo_times = traits.List(
        traits.Float,
        mandatory=True,
        desc='Echo time of each file in in_files, in seconds',
    )
    mask = File(exists=True, desc='Brain mask in the space of in_files')
    dummy_scans = traits.Int(
        0,
        usedefault=True,
        desc='Number of non-steady-state volumes, which tedana removes from the beginning',
    )
    fittype = traits.Enum('loglin', 'curvefit', usedefault=True, desc='T2*/S0 fitting method')
    combmode = traits.Enum('t2s', usedefault=True, desc='Combination scheme for the echoes')
    tedpca = traits.Either(
        traits.Str,
        traits.Float,
        traits.Int,
        default='aic',
        usedefault=True,
        desc='Component selection method, fraction of variance, or number of PCA components',
    )
    tree = traits.Str('tedana_orig', usedefault=True, desc='Decision tree')
    fixed_seed = traits.Int(42, usedefault=True, desc='Seed of the ICA')
    maxit = traits.Int(500, usedefault=True, desc='Maximum number of iterations of the ICA')
    maxrestart = traits.Int(10, usedefault=True, desc='Maximum number of attempts of the ICA')
    tedort = traits.Bool(
        False,
        usedefault=True,
        desc='Orthogonalize rejected components w.r.t. accepted ones before denoising',
    )
    gscontrol = traits.Either(
        None,
        traits.List(traits.Enum('mir', 'gsr')),
        default=None,
        usedefault=True,
        desc='Additional denoising of spatially diffuse noise',
    )
    png_cmap = traits.Str('coolwarm', usedefault=True, desc="Colormap of tedana's figures")
    n_threads = traits.Int(1, usedefault=True, desc='Number of threads tedana may use')


class _TedanaOutputSpec(TraitedSpec):
    out_dir = traits.Directory(exists=True, desc="tedana's output directory")
    optcom = File(exists=True, desc='Optimally combined BOLD series')
    denoised = File(exists=True, desc='Denoised, optimally combined BOLD series')
    t2star = File(exists=True, desc='T2* map, in seconds')
    s0 = File(exists=True, desc='S0 map')
    adaptive_mask = File(exists=True, desc='Number of echoes with good signal in each voxel')
    ica_mixing = File(exists=True, desc='ICA mixing matrix')
    ica_components = File(exists=True, desc='ICA component maps')
    ica_zmaps = File(exists=True, desc='z-scored ICA component maps')
    metrics = File(exists=True, desc='Metrics and classification of the ICA components')
    metrics_json = File(exists=True, desc='Description of the columns of metrics')
    report = File(exists=True, desc="tedana's HTML report")
    report_txt = File(exists=True, desc="tedana's description of its methods, in LaTeX")
    references = File(exists=True, desc='BibTeX references cited by report_txt')
    figures = traits.List(File(exists=True), desc='Figures of TEDANA_FIGURES that tedana made')
    figure_descs = traits.List(traits.Str, desc='desc entity of each of figures')


class Tedana(SimpleInterface):
    """Run tedana's workflow on the echoes of a multi-echo BOLD run.

    The outputs follow tedana's BIDS naming convention, in ``out_dir``.
    """

    input_spec = _TedanaInputSpec
    output_spec = _TedanaOutputSpec

    def _run_interface(self, runtime):
        from threadpoolctl import threadpool_limits

        if len(self.inputs.in_files) != len(self.inputs.echo_times):
            raise ValueError(
                f'{len(self.inputs.in_files)} echoes, '
                f'but {len(self.inputs.echo_times)} echo times were given.'
            )

        out_dir = os.path.join(runtime.cwd, 'tedana')
        # tedana's command line limits the threads of NumPy's libraries around the workflow,
        # but tedana_workflow itself does not
        with threadpool_limits(limits=self.inputs.n_threads, user_api=None):
            self._run_tedana(out_dir)

        registry = json.loads(
            Path(out_dir, 'desc-tedana_registry.json').read_text(encoding='utf-8'),
        )
        self._results['out_dir'] = out_dir
        for name, description in TEDANA_OUTPUTS.items():
            if description not in registry:
                raise RuntimeError(f'tedana did not write its {description} ({name}).')

            self._results[name] = os.path.join(out_dir, registry[description])

        for name, filename in (
            ('report', 'tedana_report.html'),
            ('report_txt', 'report.txt'),
            ('references', 'references.bib'),
        ):
            self._results[name] = os.path.join(out_dir, filename)

        figures = [
            (os.path.join(out_dir, 'figures', filename), desc)
            for filename, desc in TEDANA_FIGURES
            if os.path.isfile(os.path.join(out_dir, 'figures', filename))
        ]
        self._results['figures'] = [figure for figure, _ in figures]
        self._results['figure_descs'] = [desc for _, desc in figures]
        return runtime

    def _run_tedana(self, out_dir):
        """Run tedana's workflow, writing its outputs in ``out_dir``."""
        from tedana.workflows import tedana_workflow

        tedana_workflow(
            data=list(self.inputs.in_files),
            tes=list(self.inputs.echo_times),
            out_dir=out_dir,
            mask=self.inputs.mask if self.inputs.mask else None,
            convention='bids',
            prefix='',
            dummy_scans=self.inputs.dummy_scans,
            fittype=self.inputs.fittype,
            combmode=self.inputs.combmode,
            tree=self.inputs.tree,
            tedpca=self.inputs.tedpca,
            fixed_seed=self.inputs.fixed_seed,
            maxit=self.inputs.maxit,
            maxrestart=self.inputs.maxrestart,
            tedort=self.inputs.tedort,
            gscontrol=self.inputs.gscontrol,
            png_cmap=self.inputs.png_cmap,
            n_threads=self.inputs.n_threads,
            overwrite=True,
        )


TEDANA_SUMMARY_TEMPLATE = """\
\t\t<details open>
\t\t<summary>tedana</summary>
\t\t<ul class="elem-desc">
\t\t\t<li>Echo times: {echo_times}</li>
\t\t\t<li>Non-steady-state volumes removed: {dummy_scans:d}</li>
\t\t\t<li>ICA components: {n_components:d}</li>
{classifications}{report_link}
\t\t</ul>
\t\t</details>
"""


class _TedanaSummaryInputSpec(BaseInterfaceInputSpec):
    metrics = File(exists=True, mandatory=True, desc="tedana's ICA component metrics")
    echo_times = traits.List(traits.Float, mandatory=True, desc='Echo times, in seconds')
    dummy_scans = traits.Int(0, usedefault=True, desc='Number of non-steady-state volumes')
    report_link = traits.Str(
        desc="Path of tedana's own HTML report, relative to the visual report",
    )
    warnings = traits.List(traits.Str, desc='Warnings about the run, shown in the summary')


class TedanaSummary(SummaryInterface):
    """Summarize the classification of tedana's ICA components in an HTML reportlet."""

    input_spec = _TedanaSummaryInputSpec
    output_spec = SummaryOutputSpec

    def _generate_segment(self):
        import pandas as pd

        metrics = pd.read_table(self.inputs.metrics)
        lines = []
        for classification, group in metrics.groupby('classification', sort=True):
            n_components = len(group)
            variance = group['variance explained'].sum()
            lines.append(
                f'\t\t\t<li>{classification.capitalize()}: {n_components:d} '
                f'component{"" if n_components == 1 else "s"}, '
                f'{variance:.1f}% of the variance</li>'
            )

        report_link = ''
        if isdefined(self.inputs.report_link):
            report_link = (
                f'\n\t\t\t<li><a href="{html.escape(self.inputs.report_link)}" '
                'target="_blank">tedana\'s report</a>, with the figures of each component</li>'
            )

        if isdefined(self.inputs.warnings):
            report_link += ''.join(
                f'\n\t\t\t<li class="text-warning">Warning: {html.escape(warning)}</li>'
                for warning in self.inputs.warnings
            )

        echo_times = ', '.join(f'{te * 1000:.4g}' for te in self.inputs.echo_times)
        return TEDANA_SUMMARY_TEMPLATE.format(
            echo_times=f'{echo_times} ms',
            dummy_scans=self.inputs.dummy_scans,
            n_components=len(metrics),
            classifications='\n'.join(lines),
            report_link=report_link,
        )


class _TedanaMethodsInputSpec(BaseInterfaceInputSpec):
    report_txt = File(exists=True, mandatory=True, desc="tedana's report.txt")
    references = File(exists=True, mandatory=True, desc="tedana's references.bib")


class TedanaMethods(SummaryInterface):
    """Show tedana's description of its methods, with its references, in an HTML reportlet.

    tedana cites its references with LaTeX ``\\citep`` commands. They are formatted as
    in tedana's own report.
    """

    input_spec = _TedanaMethodsInputSpec
    output_spec = SummaryOutputSpec

    def _generate_segment(self):
        from tedana.reporting.html_report import _bib2html, _inline_citations

        references, bibliography = _bib2html(self.inputs.references)
        text = Path(self.inputs.report_txt).read_text(encoding='utf-8')
        paragraphs = [
            _inline_citations(html.escape(paragraph.strip(), quote=False), bibliography)
            for paragraph in text.split('\n\n')
            if paragraph.strip()
        ]
        body = '\n'.join(f'\t\t<p>{paragraph}</p>' for paragraph in paragraphs)
        return (
            '\t\t<details open>\n'
            '\t\t<summary>Methods, as described by tedana</summary>\n'
            f'{body}\n'
            '\t\t<h4>References</h4>\n'
            f'\t\t<ul>{references}</ul>\n'
            '\t\t</details>\n'
        )


class _CopyTedanaReportInputSpec(BaseInterfaceInputSpec):
    out_dir = traits.Directory(exists=True, mandatory=True, desc="tedana's output directory")
    output_dir = traits.Directory(mandatory=True, desc='Output directory of fMRIPost-tedana')
    source_file = traits.Str(mandatory=True, desc='File the outputs of the run are named after')


class _CopyTedanaReportOutputSpec(TraitedSpec):
    report_dir = traits.Directory(exists=True, desc='Copy of the report and its figures')
    report_link = traits.Str(desc="tedana's report, relative to the output directory")


class CopyTedanaReport(SimpleInterface):
    """Copy tedana's HTML report, its figures and its methods to the output directory.

    They are written in the ``figures`` folder of the run's subject (and session), in a
    folder named after the run, e.g.,
    ``sub-01/ses-1/figures/sub-01_ses-1_task-rest_tedana/tedana_report.html``.
    """

    input_spec = _CopyTedanaReportInputSpec
    output_spec = _CopyTedanaReportOutputSpec

    #: Files of tedana's output directory that its report needs, or that describe its methods
    report_files = ('tedana_report.html', 'report.txt', 'references.bib')

    def _run_interface(self, runtime):
        import re
        import shutil

        from bids.layout import parse_file_entities

        entities = parse_file_entities(self.inputs.source_file)
        stem = re.sub(r'_[a-zA-Z0-9]+\.nii(\.gz)?$', '', Path(self.inputs.source_file).name)
        report_dir = Path(self.inputs.output_dir, f'sub-{entities["subject"]}')
        if entities.get('session'):
            report_dir = report_dir / f'ses-{entities["session"]}'

        report_dir = report_dir / 'figures' / f'{stem}_tedana'
        if report_dir.exists():
            shutil.rmtree(report_dir)

        shutil.copytree(Path(self.inputs.out_dir, 'figures'), report_dir / 'figures')
        for filename in self.report_files:
            in_file = Path(self.inputs.out_dir, filename)
            if in_file.is_file():
                shutil.copyfile(in_file, report_dir / filename)

        self._results['report_dir'] = str(report_dir)
        self._results['report_link'] = (
            report_dir.relative_to(self.inputs.output_dir) / 'tedana_report.html'
        ).as_posix()
        return runtime


#: How the rejected ICA components are removed from the optimally combined data,
#: as fMRIPost-AROMA's ``--denoising-method``
DENOISING_METHODS = ('aggr', 'nonaggr', 'orthaggr')


class _TedanaDenoiseInputSpec(BaseInterfaceInputSpec):
    method = traits.Enum(*DENOISING_METHODS, mandatory=True, desc='Denoising method')
    bold_file = File(
        exists=True,
        mandatory=True,
        desc=(
            "Optimally combined BOLD series: tedana's, or fMRIPrep's in a target space, "
            'with the non-steady-state volumes'
        ),
    )
    mask_file = File(exists=True, mandatory=True, desc='Mask of the voxels to denoise')
    skip_vols = traits.Int(
        0,
        usedefault=True,
        desc=(
            'Number of non-steady-state volumes at the beginning of bold_file, which tedana '
            'removed: they are removed from the denoised series too'
        ),
    )
    mixing = File(exists=True, mandatory=True, desc="tedana's ICA mixing matrix")
    metrics = File(
        exists=True,
        mandatory=True,
        desc="tedana's ICA component metrics, with the classification of each component",
    )


class _TedanaDenoiseOutputSpec(TraitedSpec):
    denoised_file = File(exists=True, desc='Denoised BOLD series')


class TedanaDenoise(SimpleInterface):
    """Remove tedana's rejected ICA components from optimally combined data.

    The data are tedana's optimally combined series in the native BOLD space, or
    fMRIPrep's (or tedana's, resampled) in a target space.
    See :func:`denoise_timeseries` for the methods. ``nonaggr`` reproduces tedana's
    denoised series, and ``orthaggr`` its denoised series with ``--tedort``.
    """

    input_spec = _TedanaDenoiseInputSpec
    output_spec = _TedanaDenoiseOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb
        import numpy as np
        import pandas as pd

        bold_img = nb.load(self.inputs.bold_file)
        mask = np.asanyarray(nb.load(self.inputs.mask_file).dataobj) > 0
        mixing = pd.read_table(self.inputs.mixing)
        classification = (
            pd.read_table(self.inputs.metrics)
            .set_index('Component')['classification']
            .reindex(mixing.columns)
        )
        if classification.isna().any():
            raise ValueError(
                'No classification for the components '
                f'{", ".join(classification.index[classification.isna()])} of the mixing matrix.'
            )

        data = bold_img.get_fdata(dtype=np.float32)[..., self.inputs.skip_vols :]
        if data.shape[-1] != len(mixing):
            raise ValueError(
                f'{self.inputs.bold_file} has {data.shape[-1]} volumes after the '
                f'{self.inputs.skip_vols} non-steady-state ones, but the mixing matrix has '
                f'{len(mixing)}.'
            )

        if mask.shape != data.shape[:3]:
            raise ValueError(f'The mask {self.inputs.mask_file} is not on the grid of the data.')

        denoised = np.zeros(data.shape, dtype=np.float32)
        denoised[mask] = denoise_timeseries(
            data[mask].T,
            mixing.to_numpy(),
            rejected=(classification == 'rejected').to_numpy(),
            accepted=(classification == 'accepted').to_numpy(),
            method=self.inputs.method,
        ).T

        out_img = nb.Nifti1Image(denoised, bold_img.affine, bold_img.header)
        out_img.set_data_dtype(np.float32)
        out_file = os.path.join(runtime.cwd, f'{self.inputs.method}Denoised_bold.nii.gz')
        out_img.to_filename(out_file)
        self._results['denoised_file'] = out_file
        return runtime


def denoise_timeseries(data, mixing, *, rejected, accepted, method):
    """Remove the rejected ICA components from time series.

    The methods are those of fMRIPost-AROMA's ``--denoising-method``. The component
    time series are fit to the mean-centered data, and their fit is subtracted, so the
    mean of the data is kept.

    Parameters
    ----------
    data : :obj:`numpy.ndarray`
        Time series, time by voxels.
    mixing : :obj:`numpy.ndarray`
        Time series of the ICA components, time by components.
    rejected, accepted : :obj:`numpy.ndarray`
        Whether each component was rejected or accepted (boolean, one per component).
    method : {'aggr', 'nonaggr', 'orthaggr'}
        ``aggr`` regresses the rejected components out of the data, with all of the
        variance they share with the accepted components.
        ``nonaggr`` fits all of the components, and subtracts the fit of the rejected ones,
        as tedana does: the variance that the rejected components share with the others
        is kept.
        ``orthaggr`` regresses out the part of the rejected components that is orthogonal
        to the accepted ones, as tedana does with ``--tedort``.

    Returns
    -------
    :obj:`numpy.ndarray`
        The denoised time series, time by voxels.

    Examples
    --------
    A rejected component that shares variance with an accepted one:

    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> # Orthonormal, mean-centered time series
    >>> series = np.linalg.qr(rng.standard_normal((100, 2)) - 0.5)[0]
    >>> series -= series.mean(axis=0)
    >>> accepted_ts, other_ts = np.linalg.qr(series)[0].T
    >>> mixing = np.column_stack([accepted_ts, accepted_ts + other_ts])
    >>> data = (100 + 2 * mixing[:, 0] + 3 * mixing[:, 1])[:, None]
    >>> components = {'accepted': np.array([True, False]), 'rejected': np.array([False, True])}

    The weight of the accepted component's time series in the denoised data:

    >>> for method in DENOISING_METHODS:
    ...     denoised = denoise_timeseries(data, mixing, **components, method=method)
    ...     weight = (denoised[:, 0] - denoised[:, 0].mean()) @ accepted_ts
    ...     print(f'{method}: {weight:.2f}, mean {denoised.mean():.2f}')
    aggr: 1.00, mean 100.00
    nonaggr: 2.00, mean 100.00
    orthaggr: 5.00, mean 100.00
    """
    import numpy as np

    data = np.asarray(data, dtype=np.float64)
    mixing = np.asarray(mixing, dtype=np.float64)
    rejected = np.asarray(rejected, dtype=bool)
    accepted = np.asarray(accepted, dtype=bool)
    if not rejected.any():
        return data.copy()

    centered = data - data.mean(axis=0)
    noise = mixing[:, rejected]
    if method == 'nonaggr':
        betas = np.linalg.lstsq(mixing, centered, rcond=None)[0][rejected]
    else:
        if method == 'orthaggr' and accepted.any():
            signal = mixing[:, accepted]
            noise = noise - signal @ np.linalg.lstsq(signal, noise, rcond=None)[0]

        betas = np.linalg.lstsq(noise, centered, rcond=None)[0]

    return data - noise @ betas


class _TedanaComponentsRPTInputSpec(BaseInterfaceInputSpec):
    in_file = File(
        exists=True,
        mandatory=True,
        desc="tedana's optimally combined BOLD series, for its repetition time",
    )
    zmaps = File(exists=True, mandatory=True, desc="tedana's z-scored ICA component maps")
    mixing = File(exists=True, mandatory=True, desc="tedana's ICA mixing matrix")
    metrics = File(exists=True, mandatory=True, desc="tedana's ICA component metrics")
    report_mask = File(exists=True, mandatory=True, desc='Brain mask, outlined on the maps')
    out_report = File('tedana_components.svg', usedefault=True, desc='Reportlet file name')
    compress_report = traits.Bool(True, usedefault=True, desc='Compress the SVG with SVGO')


class _ReportletOutputSpec(TraitedSpec):
    out_report = File(exists=True, desc='Reportlet')


class TedanaComponentsRPT(SimpleInterface):
    """Plot tedana's ICA components as fMRIPost-AROMA plots its components.

    Each component's z-scored map, time series and power spectrum are plotted with
    niworkflows' :func:`~niworkflows.viz.utils.plot_melodic_components`, in red if
    tedana rejected it and in green otherwise. tedana's outputs are written in the
    layout of a MELODIC directory for it.
    """

    input_spec = _TedanaComponentsRPTInputSpec
    output_spec = _ReportletOutputSpec

    def _run_interface(self, runtime):
        import numpy as np
        import pandas as pd
        from niworkflows.viz.utils import plot_melodic_components

        mixing = pd.read_table(self.inputs.mixing)
        metrics = pd.read_table(self.inputs.metrics).set_index('Component').reindex(mixing.columns)
        melodic_dir = Path(runtime.cwd, 'melodic')
        melodic_dir.mkdir(exist_ok=True)
        Path(melodic_dir, 'melodic_IC.nii.gz').unlink(missing_ok=True)
        os.symlink(self.inputs.zmaps, melodic_dir / 'melodic_IC.nii.gz')

        timeseries = mixing.to_numpy()
        np.savetxt(melodic_dir / 'melodic_mix', timeseries)
        # Power spectra, without the mean, as MELODIC's
        power = np.abs(np.fft.rfft(timeseries - timeseries.mean(axis=0), axis=0)[1:]) ** 2
        np.savetxt(melodic_dir / 'melodic_FTmix', power)
        variance = metrics['variance explained'].to_numpy()
        np.savetxt(melodic_dir / 'melodic_ICstats', np.column_stack([variance, variance]))
        rejected = np.flatnonzero(metrics['classification'].to_numpy() == 'rejected') + 1
        noise_file = melodic_dir / 'noise_components.csv'
        noise_file.write_text(','.join(str(component) for component in rejected) + '\n')

        out_file = os.path.join(runtime.cwd, self.inputs.out_report)
        plot_melodic_components(
            melodic_dir=str(melodic_dir),
            in_file=self.inputs.in_file,
            out_file=out_file,
            compress=self.inputs.compress_report,
            report_mask=self.inputs.report_mask,
            noise_components_file=str(noise_file) if rejected.size else None,
        )
        self._results['out_report'] = out_file
        return runtime


class _KappaRhoRPTInputSpec(BaseInterfaceInputSpec):
    metrics = File(exists=True, mandatory=True, desc="tedana's ICA component metrics")
    out_report = File('kappa_rho.svg', usedefault=True, desc='Reportlet file name')


class KappaRhoRPT(SimpleInterface):
    """Plot the kappa and rho of tedana's ICA components, by classification.

    Kappa measures how much of a component's signal depends on the echo time, as
    BOLD signal does, and rho how much does not. The size of each point is the
    variance that the component explains.
    """

    input_spec = _KappaRhoRPTInputSpec
    output_spec = _ReportletOutputSpec

    def _run_interface(self, runtime):
        import matplotlib as mpl

        mpl.use('Agg')
        import matplotlib.pyplot as plt
        import pandas as pd

        metrics = pd.read_table(self.inputs.metrics)
        colors = {'accepted': '#69A00A', 'rejected': '#E8384F'}
        variance = metrics['variance explained']
        sizes = 10 + 290 * variance / max(variance.max(), 1e-12)

        fig, ax = plt.subplots(figsize=(6, 5))
        for classification, group in metrics.groupby('classification', sort=True):
            ax.scatter(
                group['kappa'],
                group['rho'],
                s=sizes[group.index],
                c=colors.get(classification, '#999999'),
                alpha=0.6,
                edgecolors='k',
                linewidths=0.5,
                label=f'{classification.capitalize()} ({len(group)})',
            )

        ax.set_xscale('log')
        ax.set_yscale('log')
        # Plain tick labels, at 1, 2 and 5 times powers of ten
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(mpl.ticker.LogLocator(subs=(1, 2, 5)))
            axis.set_major_formatter(mpl.ticker.FormatStrFormatter('%g'))
            axis.set_minor_formatter(mpl.ticker.NullFormatter())

        ax.set_xlabel('Kappa (TE-dependence)')
        ax.set_ylabel('Rho (TE-independence)')
        legend = ax.legend(title='Point size: variance explained', fontsize=8, title_fontsize=8)
        # The same size for every class: in the plot, sizes are those of the components
        for handle in legend.legend_handles:
            handle.set_sizes([40])
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)

        fig.tight_layout()
        out_file = os.path.join(runtime.cwd, self.inputs.out_report)
        fig.savefig(out_file, format='svg')
        plt.close(fig)
        self._results['out_report'] = out_file
        return runtime
