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
They must include the preprocessed BOLD series of each echo in the BOLD reference,
which *fMRIPrep* writes when it is run with ``--me-output-echos``,
along with the brain mask in that space and the confounds of each run.
The echo times are read from the JSON sidecars of the echoes.

Users can also provide the raw dataset, with the *fMRIPrep* derivatives given with
``--derivatives``.
Then, if the derivatives do not include the preprocessed echoes of a run,
or with ``--force resample``, its raw echoes are generated in the BOLD reference as
*fMRIPrep* generates the echoes it writes, with the transforms *fMRIPrep* estimated:
the derivatives must include its head-motion transforms (``desc-hmc_xfm``),
its BOLD reference (``desc-coreg_boldref``) and brain mask and,
if *fMRIPrep* corrected the run's distortions with a fieldmap, its transform from the
BOLD reference to the fieldmap and the fieldmap's B-spline coefficients
(``desc-coeff``, in the ``fmap`` folder).


******************************
Generation of the raw echoes
******************************
:py:func:`~fmripost_tedana.workflows.echoes.init_raw_echoes_wf`

Each raw echo is processed as *fMRIPrep* processed the run, with *nipost*'s shared
resampling workflows
(:py:func:`~fmripost.workflows.resampling.init_bold_minimal_wf` and
:py:func:`~fmripost.workflows.resampling.init_bold_resample_wf`).
It is slice-timing corrected with AFNI's ``3dTshift`` if *fMRIPrep* corrected the run,
as recorded in the sidecars of its preprocessed BOLD series or in its configuration file
(``fmriprep.toml``), to the same reference time.
``--force slicetiming`` and ``--ignore slicetiming`` override *fMRIPrep*'s records,
and ``--slice-time-ref`` (0.5, the middle of acquisition, by default) sets the reference
time when the run is corrected with ``--force slicetiming`` or when *fMRIPrep* left no
record.
The echo is then resampled to *fMRIPrep*'s BOLD reference in a single step, with cubic
B-spline interpolation, with *fMRIPrep*'s head-motion transforms and the fieldmap
*fMRIPrep* applied to the run, if any.
The intensities are modulated by the Jacobian of the distortion as *fMRIPrep* modulated
them (by default, for fieldmaps estimated from EPI images with opposite phase encoding):
``--force fmap-jacobian`` modulates them for any fieldmap, and ``--ignore fmap-jacobian``
for none.

When the echoes are processed differently from *fMRIPrep*'s records (with ``--force`` or
``--ignore``), or when *fMRIPrep* left no record and its defaults are assumed,
a warning is logged and shown in the summary of the run in the visual report.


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
The rejected components are then removed from the optimally combined data in the BOLD
reference, with each method of ``--denoising-method`` (none by default, see :ref:`outputs`).
The options in the "Options for running tedana" group of the command line
(see :ref:`Usage`) are passed to *tedana*.
The ICA uses the master random seed of the run (``--random-seed``).

By default, *tedana* is given *fMRIPrep*'s T2* map, instead of re-estimating T2* and S0,
and, when the decision tree uses external regressors, *fMRIPrep*'s confounds.
These files, an ICA mixing matrix and the decision tree may be found in other datasets
with ``--tedana-inputs`` (see :ref:`tedana_inputs`).

*tedana*'s figures, its own report and its description of the methods of the run
are added to the visual report (see :ref:`outputs`).


Outputs in other spaces
-----------------------
:py:mod:`~fmripost_tedana.workflows.outputs`

*tedana*'s outputs are in the BOLD reference (``func``).
In the anatomical, template and surface spaces requested with ``--output-spaces``,
and in CIFTI grayordinates with ``--cifti-output``,
*fMRIPrep*'s preprocessed BOLD series is denoised with *tedana*'s ICA components,
as in *fMRIPost-AROMA* (see :ref:`outputs`).

With ``--force resample``, or where *fMRIPrep*'s series is not found,
*tedana*'s optimally combined BOLD series is generated in the output space, and denoised.
With the raw dataset, it is rebuilt from the raw echoes, so it is interpolated once: each
echo is resampled to the volume with *nipost*, in a single step that combines *fMRIPrep*'s
head-motion and susceptibility distortion corrections, its coregistration transforms and,
for template spaces, its spatial normalization transforms
(:py:func:`~fmripost_tedana.workflows.outputs.init_series_to_spaces_wf`), and the echoes are
combined there with the weights *tedana* combines them with in the BOLD reference
(:py:class:`~fmripost_tedana.interfaces.tedana.TedanaEchoWeights`, from its T2* map and
adaptive mask), resampled with linear interpolation.
Without the raw echoes, or with ``--gscontrol gsr``, *tedana*'s combined series is
resampled from the BOLD reference (with cubic B-spline interpolation) with the
coregistration and normalization transforms only, as it is already corrected for head
motion and susceptibility distortions there.
The brain mask is resampled with nearest-neighbor interpolation.
On surfaces and CIFTI grayordinates, the series is sampled as *fMRIPrep* samples its own,
from the series in the anatomical space (and, for CIFTI, in MNI152NLin6Asym),
with *fMRIPrep*'s surfaces and their registration to the template.

*tedana*'s T2* and S0 maps are resampled from the BOLD reference to every output space,
in the same way, with linear interpolation.
