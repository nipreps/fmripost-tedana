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
"""Resample tedana's outputs from the native BOLD space to other spaces.

.. autofunction:: init_tedana_resample_wf

"""

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

#: Outputs of tedana resampled to the output spaces, other than the BOLD series:
#: 3D maps, with the interpolation they are resampled with
RESAMPLED_MAPS = {
    't2star': 'LanczosWindowedSinc',
    's0': 'LanczosWindowedSinc',
    'bold_mask': 'MultiLabel',
}


def init_tedana_resample_wf(
    *,
    series: tuple[str, ...] = ('optcom',),
    metadata: dict,
    mem_gb: dict,
    omp_nthreads: int = 1,
    name: str = 'tedana_resample_wf',
):
    """Resample tedana's outputs from the native BOLD space to one target space.

    tedana's outputs are in the native BOLD space (fMRIPrep's BOLD reference), so
    they are already motion and distortion corrected. They are resampled to the anatomical
    space with fMRIPrep's coregistration transform, and to standard spaces with the
    anatomical-to-standard transforms as well, in a single interpolation step, as fMRIPrep
    resamples its own outputs: the BOLD series with fMRIPrep's
    :func:`~fmriprep.workflows.bold.apply.init_bold_volumetric_resample_wf`, the T2* and S0
    maps and the brain mask with ANTs' ``antsApplyTransforms``.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost_tedana.workflows.resampling import init_tedana_resample_wf

            wf = init_tedana_resample_wf(
                metadata={'RepetitionTime': 2.0},
                mem_gb={'resampled': 1},
            )

    Parameters
    ----------
    series : :obj:`tuple` of :obj:`str`
        Names of the BOLD series to resample (e.g., ``optcom`` and ``nonaggrDenoised``),
        each an input and an output of the workflow.
    metadata : :obj:`dict`
        Metadata of the BOLD series.
    mem_gb : :obj:`dict`
        Memory estimates of fMRIPrep's
        :func:`~fmriprep.utils.misc.estimate_bold_mem_usage`, in GB.
    omp_nthreads : :obj:`int`
        Threads of each resampling node.
    name : :obj:`str`
        Name of the workflow.

    Inputs
    ------
    <series>
        BOLD series in the native BOLD space: tedana's optimally combined series, and the
        denoised ones.
    t2star, s0
        tedana's T2* and S0 maps, in the native BOLD space.
    bold_mask
        Brain mask in the native BOLD space.
    boldref2anat_xfm
        fMRIPrep's transform from the BOLD reference to the anatomical space.
    anat2std_xfm
        fMRIPrep's transform from the anatomical space to the standard space
        (undefined for the anatomical space).
    target_ref_file
        Image whose grid (or, for native resolution, extent) is the target grid.
    target_mask
        Brain mask of ``target_ref_file``, which limits the field of view.
    resolution
        Resolution of the target space (``native`` for the resolution of the BOLD data).

    Outputs
    -------
    <series>, t2star, s0, bold_mask
        The inputs, resampled to the target space.
    resampling_reference
        The grid they were resampled to.
    """
    from fmriprep.workflows.bold.apply import init_bold_volumetric_resample_wf
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.fixes import FixHeaderApplyTransforms as ApplyTransforms

    workflow = Workflow(name=name)

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                *series,
                *RESAMPLED_MAPS,
                'boldref2anat_xfm',
                'anat2std_xfm',
                'target_ref_file',
                'target_mask',
                'resolution',
            ],
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[*series, *RESAMPLED_MAPS, 'resampling_reference'],
        ),
        name='outputnode',
    )

    series_wfs = []
    for bold_series in series:
        series_wf = init_bold_volumetric_resample_wf(
            metadata=metadata,
            mem_gb=mem_gb,
            jacobian=False,
            omp_nthreads=omp_nthreads,
            name=f'resample_{bold_series}_wf',
        )
        workflow.connect([
            (inputnode, series_wf, [
                (bold_series, 'inputnode.bold_file'),
                # The grid of the BOLD reference, to keep its resolution
                ('bold_mask', 'inputnode.run_boldref'),
                ('target_ref_file', 'inputnode.target_ref_file'),
                ('target_mask', 'inputnode.target_mask'),
                ('boldref2anat_xfm', 'inputnode.template2anat_xfm'),
                ('anat2std_xfm', 'inputnode.anat2std_xfm'),
                ('resolution', 'inputnode.resolution'),
            ]),
            (series_wf, outputnode, [('outputnode.bold_file', bold_series)]),
        ])  # fmt:skip
        series_wfs.append(series_wf)

    workflow.connect([
        (series_wfs[0], outputnode, [
            ('outputnode.resampling_reference', 'resampling_reference'),
        ]),
    ])  # fmt:skip

    # ANTs expects the transforms in target-to-source order.
    # The transform to the standard space is undefined for the anatomical space.
    boldref2target = pe.Node(niu.Merge(2), name='boldref2target', run_without_submitting=True)
    workflow.connect([
        (inputnode, boldref2target, [
            ('anat2std_xfm', 'in1'),
            ('boldref2anat_xfm', 'in2'),
        ]),
    ])  # fmt:skip

    for image, interpolation in RESAMPLED_MAPS.items():
        resample = pe.Node(
            ApplyTransforms(
                dimension=3,
                default_value=0,
                float=interpolation != 'MultiLabel',
                interpolation=interpolation,
            ),
            name=f'resample_{image}',
            mem_gb=1,
        )
        workflow.connect([
            (inputnode, resample, [(image, 'input_image')]),
            (boldref2target, resample, [('out', 'transforms')]),
            (series_wfs[0], resample, [
                ('outputnode.resampling_reference', 'reference_image'),
            ]),
            (resample, outputnode, [('output_image', image)]),
        ])  # fmt:skip

    return workflow
