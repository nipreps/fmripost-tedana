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


.. _combine_t2star:

Combining T2* maps across runs
------------------------------
:py:mod:`~fmripost_tedana.workflows.t2star`

T2* maps estimated from a single run are noisy, and the weights of the echoes depend on them.
With ``--combine-t2star`` (``mean`` or ``weighted-mean``), the T2* maps of the runs are
combined, and *tedana* is given the combined map for each run:

1.  The T2* map of each run is the one *tedana* would otherwise be given: *fMRIPrep*'s,
    or the one found with ``--tedana-inputs``.
    Where T2* would be re-estimated (e.g., with ``--force t2star``, see
    :ref:`tedana_inputs`), it is estimated first with *tedana*'s ``t2smap``, with the same
    settings.
2.  Each map is resampled to the T2* space (``--t2star-space``, written as for
    ``--output-spaces``) with linear interpolation.
    Only the voxels of the brain mask where the fit succeeded are used: voxels at the
    limits of *tedana*'s fit (T2* of 1 ms or less, or 500 ms or more) are left out.
3.  The maps are averaged (``mean``), or averaged with each run weighted by its number of
    volumes, without the non-steady-state volumes (``weighted-mean``).
    Only voxels valid in at least half of the runs are combined.
4.  The combined map is resampled back to the BOLD reference of each run,
    where it replaces the run's own T2* in the voxels it covers.
5.  *tedana* combines the echoes of each run with that map, and denoises them.
    As with any T2* map it is given, *tedana* does not estimate S0.

The T2* space decides which runs are combined:

``session``, ``subject``
    *fMRIPrep*'s BOLD reference shared by the runs of a session or subject
    (``--bold-coreg-level session`` or ``subject``), sampled at the resolution of the BOLD
    series. Runs are combined when they share that reference, and their maps are resampled
    with the run-to-session (or run-to-subject) transform only.
``T1w``/``anat`` (default)
    The anatomical reference, sampled at the resolution of the BOLD series.
    Runs are combined when they share an anatomical reference, so sessions with their own
    anatomical reference are combined separately.
Templates (e.g., ``MNI152NLin6Asym:res-2``)
    All runs of the subject are combined.
    The maps are resampled to the template through a chain of *fMRIPrep*'s anatomical
    transforms, and TemplateFlow's template-to-template transforms when *fMRIPrep*'s alone
    don't reach it, as for ``--output-spaces``.
    The chain back to each run is searched on its own, so *fMRIPrep*'s transforms from the
    template are used where it wrote them, rather than inverting nonlinear transforms.

T2* depends on the acquisition, so only runs with the same echo times, voxel size and total
readout time are combined.
Runs without a ``TotalReadoutTime`` in their metadata are combined with each other,
with a warning, as their readouts cannot be compared.
A run with no other run to combine with is denoised with its own T2* map,
with a warning (an error with ``--error-on-warnings``).

The report shows the combined map, and how well the runs' T2* maps agree in the T2* space:

- the spatial correlation and the median absolute difference, in milliseconds, of the T2*
  of each pair of runs, in the voxels valid in both;
- the standard deviation of the runs' T2* in each voxel valid in at least two runs;
- the number of runs valid in each voxel.

*fMRIPrep* combined the echoes with each run's own T2* map. Its preprocessed series in the
output spaces thus differs from the series *tedana* decomposed, and a warning is shown when
it is denoised with *tedana*'s components (see :ref:`outputs`).
With ``--force resample``, *tedana*'s own series is resampled instead, which needs the raw
dataset.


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
As *fMRIPrep* resamples a multi-echo series, *tedana*'s combined series is
resampled from the BOLD reference (with cubic B-spline interpolation) with the
coregistration and normalization transforms only, as it is already corrected for head
motion and susceptibility distortions there
(:py:func:`~fmripost_tedana.workflows.outputs.init_series_to_spaces_wf`).
It is thus interpolated twice.
The workflow can instead rebuild the series from the raw echoes, each resampled to the
volume in a single step and combined there with *tedana*'s echo-combination weights
(:py:class:`~fmripost_tedana.interfaces.tedana.TedanaEchoWeights`), resampled with linear
interpolation. This is turned off
(:py:data:`~fmripost_tedana.workflows.outputs.REBUILD_FROM_RAW_ECHOES`), as the series
combined in an output space differs from the one *tedana* combined where the weights
change from voxel to voxel.
The brain mask is resampled with nearest-neighbor interpolation.
On surfaces and CIFTI grayordinates, the series is sampled as *fMRIPrep* samples its own,
from the series in the anatomical space (and, for CIFTI, in MNI152NLin6Asym),
with *fMRIPrep*'s surfaces and their registration to the template.

*tedana*'s T2* and S0 maps are resampled from the BOLD reference to every output space,
in the same way, with linear interpolation.
