"""BIDS-related interfaces for fMRIPost-tedana."""

from json import loads

from fmripost.interfaces.bids import DerivativesDataSink as _FMRIPostDataSink

from fmripost_tedana.data import load as load_data

#: fMRIPost-tedana's entities and path patterns
fmripost_tedana_spec = loads(load_data('io_spec.json').read_text())


class DerivativesDataSink(
    _FMRIPostDataSink,
    entities=fmripost_tedana_spec['entities'],
    patterns=fmripost_tedana_spec['default_path_patterns'],
):
    """Store derivative files.

    A child class of fMRIPost's DerivativesDataSink, which names surface and CIFTI
    outputs as fMRIPrep does, using fMRIPost-tedana's entities and path patterns.
    The surface or CIFTI density may be given as ``den`` or ``density``.
    """
