.. include:: links.rst

.. _outputs:

----------------------------
Outputs of *fMRIPost-tedana*
----------------------------

*fMRIPost-tedana* outputs conform to the :abbr:`BIDS (brain imaging data structure)`
Derivatives specification (see `BIDS Derivatives`_, along with the
upcoming `BEP 011`_ and `BEP 012`_).
*fMRIPost-tedana* generates three broad classes of outcomes:

1.  **Visual QA (quality assessment) reports**:
    One :abbr:`HTML (hypertext markup language)` per subject,
    that allows the user a thorough visual assessment of the quality
    of processing and ensures the transparency of *fMRIPost-tedana* operation.

2.  **Derivatives**:
    The optimally combined BOLD series, the T2* and S0 maps, and the denoised BOLD series
    requested with ``--denoising-method``, in the BOLD reference and in the spaces
    requested with ``--output-spaces``.

3.  **ICA outputs**:
    Outputs from the independent component analysis (ICA):
    the mixing matrix, the component maps, and the metrics and classification
    of the components.


Layout
------

Assuming fMRIPost-tedana is invoked with::

    fmripost-tedana <input_dir>/ <output_dir>/ participant [OPTIONS]

The outputs will be a `BIDS Derivatives`_ dataset of the form::

    <output_dir>/
      logs/
      sub-<label>/
      sub-<label>.html
      dataset_description.json
      .bidsignore

For each participant in the dataset,
a directory of derivatives (``sub-<label>/``)
and a visual report (``sub-<label>.html``) are generated.
The log directory contains `citation boilerplate`_ text.
``dataset_description.json`` is a metadata file in which fMRIPost-tedana
records metadata recommended by the BIDS standard.


Visual Reports
--------------

*fMRIPost-tedana* outputs summary reports, written to ``<output dir>/sub-<label>.html``.
For each run, they show:

- a summary of the classification of the ICA components,
  with a link to *tedana*'s own report;
- the ICA components, as *fMRIPost-AROMA* shows its own: the map, time series and
  power spectrum of each, in red if *tedana* rejected it;
- the kappa and rho of each component, by classification;
- *fMRIPrep*'s "carpet" plots of the optimally combined data, and of the data denoised with
  each method of ``--denoising-method``, in the BOLD reference, with the head motion
  and framewise displacement from *fMRIPrep*'s confounds.
  The voxels are grouped by tissue with *fMRIPrep*'s carpet-plot parcellation of
  MNI152NLin2009cAsym, if its transform to the anatomical space is in the derivatives,
  or else with the anatomical segmentation (gray matter, and white matter and CSF);
- *tedana*'s figures of the adaptive mask, the T2* and S0 maps and their distributions,
  the error of the T2* and S0 fit, and the selection of the number of PCA components;
- *tedana*'s description of the methods of the run, with its references.
  Unlike the boilerplate of the report, it includes the numbers of components.

With ``--combine-t2star``, they also show the combined T2* map, and how well the T2* maps of
the runs agree (see :ref:`combine_t2star`).

*tedana*'s own report, with the time series, spectrum and maps of each component,
is copied with its figures and its description of the methods
(``report.txt`` and ``references.bib``) to::

  sub-<label>/
    figures/
      sub-<label>_[specifiers]_tedana/
        tedana_report.html
        report.txt
        references.bib
        figures/


Functional derivatives
----------------------

Derivative data are written to ``<output dir>/sub-<label>/``.
All derivatives contain ``task-<task_label>`` (mandatory) and ``run-<run_index>`` (optional),
and these will be indicated with ``[specifiers]``.
*tedana* denoises the data in the BOLD reference of *fMRIPrep* (``func``),
and its outputs there have no ``space`` entity.
They describe the combined echoes, so they have no ``echo`` entity::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_desc-optcom_bold.nii.gz
      sub-<label>_[specifiers]_desc-<method>Denoised_bold.nii.gz
      sub-<label>_[specifiers]_T2starmap.nii.gz
      sub-<label>_[specifiers]_S0map.nii.gz
      sub-<label>_[specifiers]_desc-adaptiveGoodSignal_mask.nii.gz
      sub-<label>_[specifiers]_desc-ICA_components.nii.gz
      sub-<label>_[specifiers]_desc-ICA_mixing.tsv
      sub-<label>_[specifiers]_desc-tedana_metrics.tsv
      sub-<label>_[specifiers]_desc-tedana_metrics.json

- ``desc-optcom_bold``: the echoes, combined with a T2*-weighted average.
- ``desc-<method>Denoised_bold``: the optimally combined data, without the ICA
  components that *tedana* rejected, for each method of ``--denoising-method``
  (as *fMRIPost-AROMA*'s).
  By default, as in *fMRIPost-AROMA*, no denoised series is written: the mixing matrix and
  the classification of the components can be used to denoise the data, e.g., in a
  confound regression. ``--tedort`` alone requests the ``orthaggr`` series.

  - ``nonaggr``: all of the components are fit to the data, and the fit of
    the rejected ones is subtracted, so that the variance they share with the accepted
    components is kept. This is *tedana*'s own denoising.
  - ``aggr``: the rejected components are regressed out, with the variance they share with
    the accepted components.
  - ``orthaggr``: the part of the rejected components that is orthogonal to the accepted
    ones is regressed out. This is *tedana*'s denoising with ``--tedort``.
- ``T2starmap`` and ``S0map``: the T2* (in seconds) and S0 estimated in each voxel.
  When *fMRIPrep*'s T2* map is used (see :ref:`tedana_inputs`), ``T2starmap`` is
  *fMRIPrep*'s, and there is no ``S0map``: *fMRIPrep* writes none, and *tedana* does not
  estimate S0 when it is given a T2* map.
  With ``--combine-t2star``, ``T2starmap`` is the map combined across runs, resampled to the
  run, and there is no ``S0map`` either.
- ``desc-adaptiveGoodSignal_mask``: the number of echoes with good signal in each voxel.
- ``desc-ICA_components`` and ``desc-ICA_mixing``: the maps and time series of
  the ICA components.
- ``desc-tedana_metrics``: the metrics and classification of each ICA component,
  and a JSON file describing the columns.

The non-steady-state volumes at the beginning of each run are not included in
the BOLD series and component time series.

With ``--combine-t2star`` (see :ref:`combine_t2star`), the combined map is also written in
the T2* space, with the entities that the combined runs share::

  sub-<label>/
    func/
      sub-<label>_[shared specifiers]_space-<space>[_cohort-<label>][_res-<res>]_desc-combined_T2starmap.nii.gz
      sub-<label>_[shared specifiers]_space-<space>[_cohort-<label>][_res-<res>]_desc-combined_T2starmap.json
      sub-<label>_[shared specifiers]_space-<space>[_cohort-<label>][_res-<res>]_desc-combinedT2star_mask.nii.gz
      sub-<label>_[specifiers]_desc-run_T2starmap.nii.gz

- ``desc-combined_T2starmap``: the T2* (in seconds) averaged across runs.
  The JSON file lists the maps it was made from, and the weight of each run.
- ``desc-combinedT2star_mask``: the voxels that were combined.
  Elsewhere, each run keeps its own T2*.
- ``desc-run_T2starmap``: the run's own T2* map, in its BOLD reference.
  It is only written when it was estimated by *tedana*'s ``t2smap``, rather than by
  *fMRIPrep*.


Output spaces
~~~~~~~~~~~~~

By default, the outputs are only written in the BOLD reference.
``--output-spaces`` selects the spaces to write them in:
``func`` for the BOLD reference, ``T1w`` (or ``anat``) for the anatomical space,
standard spaces such as ``MNI152NLin2009cAsym:res-2``,
and surface spaces: ``fsnative``, ``fsaverage:den-<density>`` and ``fsLR:den-<density>``.
For example, ``--output-spaces func T1w MNI152NLin2009cAsym:res-2 fsnative``
writes the outputs in all four.
``--cifti-output`` adds CIFTI outputs, at 91k or 170k grayordinates.

As in *fMRIPost-AROMA*, the data are denoised in each output space.
*tedana* estimates its ICA components in the BOLD reference, and their time series
are the same in every space, so *fMRIPrep*'s preprocessed BOLD series in an output space
(``space-<space>[_cohort-<label>][_res-<res>]_desc-preproc_bold``, the echoes optimally
combined by *fMRIPrep*; the GIFTI series of both hemispheres of a surface space; or the
CIFTI dense time series) is denoised with them, and nothing is resampled but the T2*
and S0 maps.
In a volume, the denoised series is limited to *fMRIPrep*'s brain mask in that space,
which is copied to the outputs; surfaces and CIFTI files are denoised at every vertex
and grayordinate.

These data only match those that *tedana*'s components were estimated from if *fMRIPrep*
fit T2* and combined the echoes as *tedana* did.
*fMRIPrep* combines them with a T2*-weighted average (``--combmode t2s``), with T2* fit
with its ``--me-t2s-fit-method`` (``curvefit`` by default), which is read from
its configuration file (``sub-<label>/log/<run>/fmriprep.toml``).
When *tedana* used *fMRIPrep*'s T2* map (the default, see :ref:`tedana_inputs`), the echoes
were weighted with the same T2* as in *fMRIPrep*, and the fit method is not compared.
The data still differ slightly: *tedana*'s adaptive mask, which sets how many echoes are
combined in each voxel, is made within the brain mask, while *fMRIPrep* dilates the brain
mask by two voxels, so the two can differ, mostly at the edge of the brain.
Otherwise, when these differ from ``--fittype`` and ``--combmode`` (``curvefit`` and ``t2s``
by default, as in *fMRIPrep*),
when *tedana* removed the global signal (``--gscontrol gsr``),
or when the configuration file is not found,
a warning is logged and shown in the summary of the run in the visual report
(an error, with ``--error-on-warnings``).
These checks are only made when a denoised series is written.

With ``--force resample``, and in the output spaces in which *fMRIPrep*'s preprocessed
series is not found, *tedana*'s optimally combined series is instead generated,
and denoised in the output space.
*tedana*'s optimally combined series in the BOLD reference is resampled to the volume
with *nipost*, with cubic B-spline interpolation, *fMRIPrep*'s coregistration transforms
and, for template spaces, its spatial normalization transforms, as *fMRIPrep* resamples
a multi-echo series. The series is thus interpolated twice: into the BOLD reference
(by *fMRIPrep*, or when the raw echoes are generated there), and into the output space.
The echoes are not combined in the output space: a series combined there with resampled
echo-combination weights differs from *tedana*'s where the weights change from voxel to
voxel, at the edge of the brain and where *tedana* drops late echoes.
In the anatomical space and in templates without a resolution, the series keeps the
resolution of the BOLD data, and the brain mask is resampled with nearest-neighbor
interpolation.
On a surface, the series is sampled, as *fMRIPrep* samples its own, from the series
in the anatomical space; a CIFTI file is made from the series sampled onto
fsLR and the series in MNI152NLin6Asym.
*fMRIPrep*'s good-voxels mask is used if it wrote one (with ``--project-goodvoxels``),
unless ``--ignore goodvoxels`` is given; it is never computed.
This does not change the series *fMRIPrep* wrote, but it applies to *tedana*'s maps in
every space.
With ``--force resample``, the echoes are also generated from the raw data, so that
all outputs come from one resampling pipeline: the raw dataset must be given, with
*fMRIPrep*'s derivatives in ``--derivatives``.

The T2* and S0 maps are resampled from the BOLD reference to every output space in the
same way, with linear interpolation: to the grid of *fMRIPrep*'s brain mask where its
series is denoised, and sampled onto surfaces and CIFTI grayordinates.

The transforms (and, for surfaces and CIFTI files, *fMRIPrep*'s surfaces and their
registration to the template) must be in the *fMRIPrep* derivatives in either case.
Nothing is registered anew.
The outputs in volumes are::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_space-<space>[_cohort-<label>][_res-<res>]_desc-<method>Denoised_bold.nii.gz
      sub-<label>_[specifiers]_space-<space>[_cohort-<label>][_res-<res>]_T2starmap.nii.gz
      sub-<label>_[specifiers]_space-<space>[_cohort-<label>][_res-<res>]_S0map.nii.gz
      sub-<label>_[specifiers]_space-<space>[_cohort-<label>][_res-<res>]_desc-brain_mask.nii.gz
      sub-<label>_[specifiers]_space-<space>[_cohort-<label>][_res-<res>]_desc-optcom_bold.nii.gz

The anatomical space is named ``space-T1w``, also when requested as ``anat``.
On surfaces, the series are GIFTI files of each hemisphere, and the maps shape GIFTI
files::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_hemi-<L|R>_space-<space>[_den-<density>]_desc-<method>Denoised_bold.func.gii
      sub-<label>_[specifiers]_hemi-<L|R>_space-<space>[_den-<density>]_desc-optcom_bold.func.gii
      sub-<label>_[specifiers]_hemi-<L|R>_space-<space>[_den-<density>]_T2starmap.shape.gii
      sub-<label>_[specifiers]_hemi-<L|R>_space-<space>[_den-<density>]_S0map.shape.gii

With ``--cifti-output``, the series are CIFTI dense time series, and the maps dense
scalar files::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_space-fsLR_den-<density>_desc-<method>Denoised_bold.dtseries.nii
      sub-<label>_[specifiers]_space-fsLR_den-<density>_desc-optcom_bold.dtseries.nii
      sub-<label>_[specifiers]_space-fsLR_den-<density>_T2starmap.dscalar.nii
      sub-<label>_[specifiers]_space-fsLR_den-<density>_S0map.dscalar.nii

The optimally combined series (``desc-optcom``) is only written in the spaces it was
generated in: elsewhere, *fMRIPrep*'s preprocessed series is the same data.
The adaptive mask and the ICA component maps are only written in the BOLD reference,
and the tables (the mixing matrix and the component metrics) are always written.
