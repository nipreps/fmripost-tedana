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
    'metrics': 'ICA metrics tsv',
    'metrics_json': 'ICA metrics json',
}

#: tedana's figures shown in the visual report, as (file in tedana's ``figures`` folder,
#: ``desc`` of the reportlet). Figures that tedana did not make (e.g., the S0 map,
#: which is not written for some fits) are left out.
TEDANA_FIGURES = (
    ('carpet_optcom.svg', 'carpetOptcom'),
    ('carpet_denoised.svg', 'carpetDenoised'),
    ('carpet_accepted.svg', 'carpetAccepted'),
    ('carpet_rejected.svg', 'carpetRejected'),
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
