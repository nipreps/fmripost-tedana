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
