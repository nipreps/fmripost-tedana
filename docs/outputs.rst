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

2.  **Derivatives (denoised data)**:
    The optimally combined and the denoised BOLD series, in the native BOLD space,
    and the T2* and S0 maps.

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
- *tedana*'s figures: "carpet" plots of the optimally combined data before and after
  denoising, and of the accepted and rejected components, the adaptive mask,
  the T2* and S0 maps and their distributions, the error of the T2* and S0 fit,
  and the selection of the number of PCA components;
- *tedana*'s description of the methods of the run, with its references.
  Unlike the boilerplate of the report, it includes the numbers of components.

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
They are in the native BOLD space of *fMRIPrep*, so they have no ``space`` entity,
and they describe the combined echoes, so they have no ``echo`` entity::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_desc-optcom_bold.nii.gz
      sub-<label>_[specifiers]_desc-denoised_bold.nii.gz
      sub-<label>_[specifiers]_T2starmap.nii.gz
      sub-<label>_[specifiers]_S0map.nii.gz
      sub-<label>_[specifiers]_desc-adaptiveGoodSignal_mask.nii.gz
      sub-<label>_[specifiers]_desc-ICA_components.nii.gz
      sub-<label>_[specifiers]_desc-ICA_mixing.tsv
      sub-<label>_[specifiers]_desc-tedana_metrics.tsv
      sub-<label>_[specifiers]_desc-tedana_metrics.json

- ``desc-optcom_bold``: the echoes, combined with a T2*-weighted average.
- ``desc-denoised_bold``: the optimally combined data, without the ICA components
  that *tedana* rejected.
- ``T2starmap`` and ``S0map``: the T2* (in seconds) and S0 estimated in each voxel.
- ``desc-adaptiveGoodSignal_mask``: the number of echoes with good signal in each voxel.
- ``desc-ICA_components`` and ``desc-ICA_mixing``: the maps and time series of
  the ICA components.
- ``desc-tedana_metrics``: the metrics and classification of each ICA component,
  and a JSON file describing the columns.

The non-steady-state volumes at the beginning of each run are not included in
the BOLD series and component time series.

