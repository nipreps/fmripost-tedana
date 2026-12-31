.. include:: links.rst

.. _Usage :

Usage Notes
===========

.. warning::
   *fMRIPost-tedana* includes a tracking system to report usage statistics and errors
   for debugging and grant reporting purposes.
   Users can opt-out using the ``--notrack`` command line argument.


Execution and the BIDS format
-----------------------------

The *fMRIPost-tedana* workflow takes as principal input the path of the dataset
that is to be processed: *fMRIPrep* derivatives of multi-echo BOLD data,
or a raw :abbr:`BIDS (Brain Imaging Data Structure)` dataset whose *fMRIPrep*
derivatives are given with ``--derivatives``.

.. important::
   *fMRIPost-tedana* denoises the preprocessed echoes of each run in its BOLD reference.
   Make sure you run *fMRIPrep* with ``--me-output-echos``, so that it writes them,
   or give the raw dataset, with *fMRIPrep*'s derivatives in ``--derivatives``,
   for the raw echoes to be generated with *fMRIPrep*'s transforms
   (see workflows_).
   By default, no denoised series is written: request one with ``--denoising-method``.
   In the spaces requested with ``--output-spaces``, *fMRIPrep*'s preprocessed series
   are denoised, and *tedana*'s maps resampled with *fMRIPrep*'s transforms,
   so request the same spaces from *fMRIPrep*.
   For the denoised series to come from data combined as *tedana* combined them,
   run *fMRIPrep* with ``--me-t2s-fit-method`` set to *fMRIPost-tedana*'s ``--fittype``
   (or see ``--force resample``).

We highly recommend that you validate your dataset with the free, online
`BIDS Validator <https://bids-standard.github.io/bids-validator/>`_.

The exact command to run *fMRIPost-tedana* depends on the Installation_ method.
The common parts of the command follow the `BIDS-Apps
<https://github.com/BIDS-Apps>`_ definition.
Example: ::

    fmripost-tedana data/fmriprep/ out/ participant -w work/

Further information about BIDS and BIDS-Apps can be found at the
`NiPreps portal <https://www.nipreps.org/apps/framework/>`__.


Command-Line Arguments
----------------------

.. argparse::
   :ref: fmripost_tedana.cli.parser._build_parser
   :prog: fmripost_tedana
   :nodefault:
   :nodefaultconst:

.. _tedana_inputs:

Files given to *tedana*
-----------------------

Some of *tedana*'s inputs are files, which differ for each run: a T2* map, an ICA mixing
matrix, the external regressors of a decision tree, and the decision tree itself.
They are found with queries, in a YAML file given with ``--tedana-inputs``,
modeled on *XCP-D*'s ``--nuisance-regressors``:

.. code-block:: yaml

    name: aroma-motion
    description: |
        The ICA components of fMRIPost-AROMA were classified by tedana.
    tree: /path/to/tree.json
    mixing:
      dataset: aroma
      query:
        space: MNI152NLin6Asym
        res: "2"
        model: AROMA
        param: mixing
        suffix: timeseries
        extension: .tsv
    external_regressors:
      confounds:
        dataset: preprocessed
        query:
          datatype: func
          space: null
          desc: confounds
          suffix: timeseries
          extension: .tsv
        columns:
        - '^trans_[xyz]$'
        - '^rot_[xyz]$'
        - csf

Each query is a set of BIDS entities, or a list of such sets tried in order, which are
added to the entities that identify the run (subject, session, task, acquisition, run...).
It must match one file. ``null`` requires an entity to be absent.
``dataset: preprocessed`` is *fMRIPrep*'s derivatives; other datasets are named with
``--derivatives NAME=PATH`` (e.g., ``--derivatives aroma=/path/to/fmripost-aroma``), and
are not searched for *fMRIPrep*'s derivatives.

``t2star``
    A T2* map in the BOLD reference, used instead of estimating T2* (and S0).
``mixing``
    An ICA mixing matrix (a TSV with a header row, and a row per volume after the
    non-steady-state volumes), used instead of *tedana*'s PCA and ICA.
    The non-steady-state volumes may also have rows of zeros, as in *fMRIPost-AROMA*'s
    mixing matrix, which are dropped.
    Their number must be the same in both tools (see ``--dummy-scans``).
``tree``
    A decision tree: a tree packaged with *tedana*, a JSON file, or a query.
    It cannot be set with ``--tree`` as well.
``external_regressors``
    TSV files of regressors, by name, given to *tedana* when the decision tree uses
    external regressors.
    ``columns`` selects columns by name, or by regular expression for names starting
    with ``^``; without it, every column is given, and the tree selects them.
    The selected columns of every file are combined into one table.
``name``, ``description``
    The description is added to the description of the methods.

Entries left out keep their default, and entries set to ``null`` are not used.
By default (``fmripost_tedana/data/tedana_inputs.yml``), *tedana* is given
*fMRIPrep*'s T2* map (``space-run_T2starmap`` since *fMRIPrep* 26.0,
``space-boldref_T2starmap`` before) and confounds
(``desc-confounds_timeseries``).

*fMRIPrep*'s T2* map is re-estimated by *tedana* with ``--force t2star``, or when the
T2* settings of *fMRIPost-tedana* differ from those of *fMRIPrep*, which runs *tedana*'s
``t2smap`` with its ``--me-t2s-fit-method``, the ``dropout`` adaptive mask, no
interpolation of the voxels where the fit fails, and its dummy scans excluded:
``--fittype`` (read from *fMRIPrep*'s ``fmriprep.toml``), ``--masktype``,
``--interpolate-failing-voxels`` and ``--dummy-scans``.
These settings default to *fMRIPrep*'s.
With *fMRIPrep*'s T2* map, there is no S0 map: *fMRIPrep* writes none.

With ``--combine-t2star``, the T2* maps of the runs, from either source, are averaged before
they are given to *tedana* (see :ref:`combine_t2star`)::

    $ fmripost_tedana /data/fmriprep /data/out participant \
        --combine-t2star mean --t2star-space session

Selecting sessions
------------------

By default, every BOLD run of the selected participants is processed.
``--session-label`` restricts them to one or more sessions, as ``--task-id`` does to a task::

    $ fmripost_tedana /data/bids /data/out participant \
        --session-label pre post


.. _prev_derivs:

Reusing precomputed derivatives
-------------------------------

Reusing a previous, partial execution of *fMRIPost-tedana*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*fMRIPost-tedana* will pick up where it left off a previous execution, so long as the work directory
points to the same location, and this directory has not been changed/manipulated.
Some workflow nodes will rerun unconditionally, so there will always be some amount of
reprocessing.

Troubleshooting
---------------
Logs and crashfiles are output into the
``<output dir>/fmripost_tedana/sub-<participant_label>/log`` directory.
Information on how to customize and understand these files can be found on the
`Debugging Nipype Workflows <https://miykael.github.io/nipype_tutorial/notebooks/basic_debug.html>`_
page.

**Support and communication**.
The documentation of this project is found here: https://fmripost_tedana.org/en/latest/.

All bugs, concerns and enhancement requests for this software can be submitted here:
https://github.com/nipreps/fmripost_tedana/issues.

If you have a problem or would like to ask a question about how to use *fMRIPost-tedana*,
please submit a question to `NeuroStars.org <https://neurostars.org/tag/fmripost_tedana>`_ with an ``fmripost_tedana`` tag.
NeuroStars.org is a platform similar to StackOverflow but dedicated to neuroinformatics.

Previous questions about *fMRIPost-tedana* are available here:
https://neurostars.org/tag/fmripost_tedana/

To participate in the *fMRIPost-tedana* development-related discussions please use the
following mailing list: https://mail.python.org/mailman/listinfo/neuroimaging
Please add *[fmripost_tedana]* to the subject line when posting on the mailing list.


.. include:: license.rst
