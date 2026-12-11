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
"""Preprocess the raw echoes of a run with fMRIPrep's transforms.

When fMRIPrep was not run with ``--me-output-echos``, its derivatives have no
preprocessed echoes, but they have the transforms fMRIPrep estimated for the run.
Each raw echo is then slice-timing corrected and resampled to fMRIPrep's BOLD
reference, as fMRIPrep's own minimal resampling workflow does.

.. autofunction:: init_echo_preproc_wf
.. autofunction:: slice_timing_reference

"""

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe


def slice_timing_reference(metadata, slice_time_ref=0.5):
    """Return the time slice-timing correction corrects to, as fMRIPrep computes it.

    Parameters
    ----------
    metadata : :obj:`dict`
        Metadata of the BOLD series, with its ``SliceTiming``.
    slice_time_ref : :obj:`float`
        The fraction of the range of the slice times to correct to.

    Returns
    -------
    float
        The time, in seconds, rounded to milliseconds.

    Examples
    --------
    >>> slice_timing_reference({'SliceTiming': [0.0, 0.5, 1.0, 1.5]})
    0.75
    >>> slice_timing_reference({'SliceTiming': [0.0, 0.5, 1.0, 1.5]}, slice_time_ref=0)
    0.0
    """
    import numpy as np

    slice_times = metadata['SliceTiming']
    first, last = min(slice_times), max(slice_times)
    return float(np.round(first + slice_time_ref * (last - first), 3))


def init_echo_preproc_wf(
    *,
    echo_files,
    metadata,
    slice_timing,
    fieldmap_id=None,
    jacobian=False,
    slice_time_ref=0.5,
    fallback_readout_time=None,
    mem_gb,
    omp_nthreads=1,
    name='echo_preproc_wf',
):
    """Correct the raw echoes of a run for slice timing, head motion and distortions.

    Each echo is slice-timing corrected (with AFNI's ``3dTshift``, if ``slice_timing``)
    and then resampled to fMRIPrep's BOLD reference in a single step, with fMRIPrep's
    head-motion transforms and, with a field map, its susceptibility distortion
    correction, as fMRIPrep's :func:`~fmriprep.workflows.bold.fit.init_bold_native_wf`
    does for the echoes it writes with ``--me-output-echos``.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost_tedana.workflows.echoes import init_echo_preproc_wf

            wf = init_echo_preproc_wf(
                echo_files=['echo-1_bold.nii.gz', 'echo-2_bold.nii.gz', 'echo-3_bold.nii.gz'],
                metadata={
                    'RepetitionTime': 2.0,
                    'SliceTiming': [0.0, 0.5, 1.0, 1.5],
                    'PhaseEncodingDirection': 'j-',
                    'TotalReadoutTime': 0.05,
                },
                slice_timing=True,
                fieldmap_id='auto00000',
                jacobian=True,
                mem_gb={'filesize': 1, 'resampled': 1},
            )

    Parameters
    ----------
    echo_files : :obj:`list` of :obj:`str`
        The raw BOLD series of each echo, in echo order.
    metadata : :obj:`dict`
        Metadata of the first echo.
    slice_timing : :obj:`bool`
        Whether to correct the echoes for slice timing.
    fieldmap_id : :obj:`str` or None
        ID of the field map fMRIPrep corrected the run's distortions with, if any.
    jacobian : :obj:`bool`
        Whether to modulate the intensities with the Jacobian of the distortion.
    slice_time_ref : :obj:`float`
        The fraction of the range of the slice times to correct to.
    fallback_readout_time : :obj:`float`, ``'estimated'`` or None
        The readout time to use when the metadata have none, as fMRIPrep's
        ``--fallback-total-readout-time``.
    mem_gb : :obj:`dict`
        Memory estimates of a BOLD series (see
        :func:`~fmriprep.utils.misc.estimate_bold_mem_usage`).
    omp_nthreads : :obj:`int`
        Number of threads of each resampling.
    name : :obj:`str`
        Name of the workflow.

    Inputs
    ------
    echo_files
        The raw BOLD series of each echo (set to ``echo_files``).
    bold_ref
        An image on the grid of fMRIPrep's BOLD reference (e.g., its brain mask).
    hmc_xfm
        fMRIPrep's head-motion transforms, from each volume to the BOLD reference.
    boldref2fmap_xfm
        fMRIPrep's transform from the BOLD reference to the field map.
    fmap_coeff
        The B-spline coefficients of the field map.
    skip_vols
        Number of non-steady-state volumes, which slice-timing correction ignores.

    Outputs
    -------
    echo_files
        The preprocessed echoes, on the grid of the BOLD reference, in echo order.
    """
    from fmriprep.interfaces.resampling import (
        DistortionParameters,
        ReconstructFieldmap,
        ReconstructGradient,
        ResampleSeries,
    )
    from fmriprep.workflows.bold.stc import TShift
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.header import CopyXForm, ValidateImage

    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'echo_files',
                'bold_ref',
                'hmc_xfm',
                'boldref2fmap_xfm',
                'fmap_coeff',
                'skip_vols',
            ],
        ),
        name='inputnode',
    )
    inputnode.inputs.echo_files = echo_files
    outputnode = pe.Node(niu.IdentityInterface(fields=['echo_files']), name='outputnode')
    merge_echoes = pe.Node(niu.Merge(len(echo_files)), name='merge_echoes')
    workflow.connect([(merge_echoes, outputnode, [('out', 'echo_files')])])

    if fieldmap_id:
        distortion_params = pe.Node(
            DistortionParameters(metadata=metadata, fallback=fallback_readout_time),
            name='distortion_params',
            run_without_submitting=True,
        )
        workflow.connect([
            (inputnode, distortion_params, [(('echo_files', _first), 'in_file')]),
        ])  # fmt:skip
        boldref_fmap = pe.Node(
            ReconstructFieldmap(inverse=[True]),
            name='boldref_fmap',
            mem_gb=1,
        )
        workflow.connect([
            (inputnode, boldref_fmap, [
                ('bold_ref', 'target_ref_file'),
                ('boldref2fmap_xfm', 'transforms'),
                ('fmap_coeff', 'in_coeffs'),
            ]),
        ])  # fmt:skip

    if fieldmap_id and jacobian:
        boldref_grad = pe.Node(
            ReconstructGradient(inverse=[True]),
            name='boldref_grad',
            mem_gb=1,
        )
        workflow.connect([
            (inputnode, boldref_grad, [
                ('bold_ref', 'target_ref_file'),
                ('boldref2fmap_xfm', 'transforms'),
                ('boldref2fmap_xfm', 'epi2fmap_xfm'),
                ('fmap_coeff', 'in_coeffs'),
            ]),
        ])  # fmt:skip

    if slice_timing:
        tzero = slice_timing_reference(metadata, slice_time_ref)

    for echo in range(1, len(echo_files) + 1):
        validate = pe.Node(ValidateImage(), name=f'validate_echo{echo}')
        resample = pe.Node(
            ResampleSeries(),
            name=f'resample_echo{echo}',
            n_procs=omp_nthreads,
            mem_gb=mem_gb['resampled'],
        )
        resample.inputs.num_threads = omp_nthreads
        workflow.connect([
            (inputnode, validate, [(('echo_files', _select, echo - 1), 'in_file')]),
            (inputnode, resample, [
                ('bold_ref', 'ref_file'),
                ('hmc_xfm', 'transforms'),
            ]),
            (resample, merge_echoes, [('out_file', f'in{echo}')]),
        ])  # fmt:skip

        if slice_timing:
            stc = pe.Node(
                TShift(
                    outputtype='NIFTI_GZ',
                    tr=f'{metadata["RepetitionTime"]}s',
                    slice_timing=metadata['SliceTiming'],
                    slice_encoding_direction=metadata.get('SliceEncodingDirection', 'k'),
                    tzero=tzero,
                ),
                name=f'stc_echo{echo}',
                mem_gb=mem_gb['filesize'] * 2,
            )
            copy_xform = pe.Node(CopyXForm(), name=f'copy_xform_echo{echo}', mem_gb=0.1)
            workflow.connect([
                (inputnode, stc, [('skip_vols', 'ignore')]),
                (validate, stc, [('out_file', 'in_file')]),
                (stc, copy_xform, [('out_file', 'in_file')]),
                (validate, copy_xform, [('out_file', 'hdr_file')]),
                (copy_xform, resample, [('out_file', 'in_file')]),
            ])  # fmt:skip
        else:
            workflow.connect([(validate, resample, [('out_file', 'in_file')])])

        if fieldmap_id:
            workflow.connect([
                (distortion_params, resample, [
                    ('readout_time', 'ro_time'),
                    ('pe_direction', 'pe_dir'),
                ]),
                (boldref_fmap, resample, [('out_file', 'fieldmap')]),
            ])  # fmt:skip

        if fieldmap_id and jacobian:
            workflow.connect([(boldref_grad, resample, [('out_file', 'fieldmap_gradient')])])

    return workflow


def _first(inlist):
    return inlist[0]


def _select(inlist, index):
    return inlist[index]
