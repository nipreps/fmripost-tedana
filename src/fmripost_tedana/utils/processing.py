"""What fMRIPost-tedana processes.

The modules shared by the fMRIPost pipelines (:mod:`~fmripost_tedana.utils.collect`,
:mod:`~fmripost_tedana.utils.planning`, :mod:`~fmripost_tedana.utils.fmriprep_records`,
:mod:`~fmripost_tedana.interfaces.nipost` and :mod:`~fmripost_tedana.workflows.resampling`)
are the same in every pipeline. What differs between pipelines is set here.
"""

#: The output reference the pipeline's processing runs in, as a ``(space, spec)`` pair.
#: tedana denoises the echoes in the run's BOLD reference (fMRIPrep's ``func`` space).
PROCESSING_SPACE = ('func', {})

#: Output references written when ``--output-spaces`` is not given.
#: An empty ``--output-spaces`` writes none.
DEFAULT_OUTPUT_SPACES: tuple[tuple[str, dict], ...] = (('func', {}),)

#: Other output references that are always collected and planned, whether or not
#: they are requested with ``--output-spaces``. fMRIPost-tedana needs none.
REQUIRED_REFERENCES: tuple[tuple[str, dict], ...] = ()
