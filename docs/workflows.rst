.. include:: links.rst

===========================
Processing pipeline details
===========================

*fMRIPost-tedana* denoises multi-echo BOLD data preprocessed with *fMRIPrep*,
using *tedana*.

A (very) high-level view of the simplest pipeline is presented below:

.. workflow::
    :graph2use: orig
    :simple_form: yes

    from fmripost_tedana.utils.docs import mock_config
    from fmripost_tedana.workflows.base import init_single_subject_wf

    with mock_config():
        wf = init_single_subject_wf('01')


**********
Input Data
**********

*fMRIPost-tedana* expects *fMRIPrep* derivatives as input.
They must include the preprocessed BOLD series of each echo in the native BOLD space,
which *fMRIPrep* writes when it is run with ``--me-output-echos``,
along with the brain mask in that space and the confounds of each run.
The echo times are read from the JSON sidecars of the echoes.

Users can also provide the raw dataset, with the *fMRIPrep* derivatives given with
``--derivatives``.


*********************
Non-steady-state data
*********************

The number of non-steady-state volumes at the beginning of each run is read from
the ``non_steady_state_outlier*`` columns of *fMRIPrep*'s confounds,
unless it is set with ``--dummy-scans``.
*tedana* removes these volumes, so the outputs do not include them.


********************
Multi-echo Denoising
********************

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

*tedana* fits T2* and S0 in each voxel, combines the echoes with a T2*-weighted average,
decomposes the optimally combined data with a principal component analysis (PCA)
and an independent component analysis (ICA),
classifies the ICA components as BOLD-like or noise based on the TE-dependence of
their signal.
The rejected components are then removed from the optimally combined data in the native
BOLD space, with each method of ``--denoising-method`` (see :ref:`outputs`).
The options in the "Options for running tedana" group of the command line
(see :ref:`Usage`) are passed to *tedana*.
The ICA uses the master random seed of the run (``--random-seed``).

*tedana*'s figures, its own report and its description of the methods of the run
are added to the visual report (see :ref:`outputs`).


Resampling to the output spaces
-------------------------------
:py:func:`~fmripost_tedana.workflows.resampling.init_tedana_resample_wf`

.. workflow::
    :graph2use: orig
    :simple_form: yes

    from fmripost_tedana.workflows.resampling import init_tedana_resample_wf

    wf = init_tedana_resample_wf(
        metadata={'RepetitionTime': 2.0},
        mem_gb={'resampled': 1},
    )

*tedana*'s outputs are in the native BOLD space.
In the anatomical and standard spaces requested with ``--output-spaces``,
*fMRIPrep*'s preprocessed BOLD series is denoised with *tedana*'s ICA components,
as in *fMRIPost-AROMA*, and *tedana*'s T2* and S0 maps are resampled to its grid
with ``antsApplyTransforms`` and linear interpolation (see :ref:`outputs`).

With ``--force-resample``, or where *fMRIPrep*'s series is not found,
*tedana*'s optimally combined BOLD series is resampled with *fMRIPrep*'s own resampling
workflow, and the T2* and S0 maps and the brain mask with ``antsApplyTransforms``,
in a single step that combines *fMRIPrep*'s coregistration transform and, for standard
spaces, its spatial normalization transform, and the resampled series is denoised.
The data are already corrected for head motion and susceptibility distortions
in the native BOLD space, so these corrections are not applied again.
