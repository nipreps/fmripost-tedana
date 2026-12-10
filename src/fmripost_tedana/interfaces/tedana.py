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

import json
import os
from pathlib import Path

from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    InputMultiObject,
    SimpleInterface,
    TraitedSpec,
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
    carpet_optcom = File(exists=True, desc='Carpet plot of the optimally combined data')
    carpet_denoised = File(exists=True, desc='Carpet plot of the denoised data')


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

        self._results['report'] = os.path.join(out_dir, 'tedana_report.html')
        for name in ('carpet_optcom', 'carpet_denoised'):
            self._results[name] = os.path.join(out_dir, 'figures', f'{name}.svg')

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
{classifications}
\t\t</ul>
\t\t</details>
"""


class _TedanaSummaryInputSpec(BaseInterfaceInputSpec):
    metrics = File(exists=True, mandatory=True, desc="tedana's ICA component metrics")
    echo_times = traits.List(traits.Float, mandatory=True, desc='Echo times, in seconds')
    dummy_scans = traits.Int(0, usedefault=True, desc='Number of non-steady-state volumes')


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

        echo_times = ', '.join(f'{te * 1000:.4g}' for te in self.inputs.echo_times)
        return TEDANA_SUMMARY_TEMPLATE.format(
            echo_times=f'{echo_times} ms',
            dummy_scans=self.inputs.dummy_scans,
            n_components=len(metrics),
            classifications='\n'.join(lines),
        )
