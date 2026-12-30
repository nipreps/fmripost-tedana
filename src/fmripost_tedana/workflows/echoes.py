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
"""Select the echoes tedana denoises, or generate them from the raw data.

fMRIPrep writes the preprocessed BOLD series of each echo, in the run's BOLD reference,
with ``--me-output-echos``. Without them (or with ``--force resample``), each raw echo is
brought into the BOLD reference with the machinery shared by the fMRIPost pipelines:
slice-timing corrected as fMRIPrep did (:func:`~fmripost.workflows.resampling.\
init_bold_minimal_wf`), and resampled in one step with fMRIPrep's head-motion transforms and
fieldmap (:func:`~fmripost.workflows.resampling.init_bold_resample_wf`), as fMRIPrep
resamples the echoes it writes.

.. autofunction:: select_echoes
.. autofunction:: missing_for_echoes
.. autofunction:: init_raw_echoes_wf
.. autofunction:: init_echoes_minimal_wf

"""

from pathlib import Path

from fmripost.utils.planning import SpacePlan, required_for_fieldmap
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

#: The plan of each echo generated from the raw data: resampled into the run's BOLD
#: reference (fMRIPrep's ``func`` space), where tedana runs
ECHO_PLAN = SpacePlan(space='func', spec={}, action='generate', kind='func', internal=True)


def missing_for_echoes(run_inputs) -> list[str]:
    """List what is missing to bring the raw echoes of a run into its BOLD reference.

    Examples
    --------
    >>> from fmripost.utils.collect import RunInputs
    >>> missing_for_echoes(RunInputs(bold_file='bold.nii.gz', entities={}, hmc='hmc.txt'))
    ['boldref-space brain mask', 'coregistration BOLD reference']
    >>> missing_for_echoes(
    ...     RunInputs(
    ...         bold_file='bold.nii.gz',
    ...         entities={},
    ...         hmc='hmc.txt',
    ...         bold_mask='mask.nii.gz',
    ...         boldrefs={'run': 'boldref.nii.gz'},
    ...         fmap_id='auto00000',
    ...     )
    ... )
    ['coefficients of fieldmap auto00000', 'boldref-to-fieldmap auto00000 transform']

    A dynamic fieldmap (MEDIC) has neither, and is applied as it is:

    >>> missing_for_echoes(
    ...     RunInputs(
    ...         bold_file='bold.nii.gz',
    ...         entities={},
    ...         hmc='hmc.txt',
    ...         bold_mask='mask.nii.gz',
    ...         boldrefs={'run': 'boldref.nii.gz'},
    ...         fmap_id='medic',
    ...         dynamic_fmap=True,
    ...         fieldmap={'fieldmap': 'fmap.nii.gz'},
    ...     )
    ... )
    []

    """
    required = [
        ('head-motion transforms', run_inputs.hmc),
        ('boldref-space brain mask', run_inputs.bold_mask),
        ('coregistration BOLD reference', run_inputs.boldrefs.get('run')),
        *required_for_fieldmap(run_inputs),
    ]
    return [name for name, value in required if not value]


def select_echoes(
    bold_file,
    *,
    run_inputs,
    fmriprep_dirs,
    has_raw_bold: bool,
    force_resample: bool = False,
):
    """Select the echoes tedana denoises: fMRIPrep's, or the raw ones to generate.

    fMRIPrep's preprocessed echoes (``--me-output-echos``) are used when they exist.
    Otherwise, or with ``--force resample``, the raw echoes are generated in the run's
    BOLD reference, which needs the raw dataset (``--derivatives``) and fMRIPrep's
    head-motion transforms, BOLD reference and brain mask (and, when fMRIPrep applied a
    fieldmap to the run, the fieldmap).

    Returns
    -------
    echo_files : :obj:`list` of :obj:`str`
        The echoes, in echo order.
    generate : :obj:`bool`
        Whether they are the raw echoes, to generate with :func:`init_raw_echoes_wf`.

    Raises
    ------
    ValueError
        If the echoes can be neither collected nor generated.

    """
    import nibabel as nb
    from fmripost.utils.collect import run_echoes

    from fmripost_tedana.utils.bids import collect_echoes

    run_name = Path(bold_file).name
    collected = collect_echoes(fmriprep_dirs, run_inputs.entities)
    if has_raw_bold and (force_resample or len(collected) < 2):
        raw_echoes = run_echoes(bold_file)
        if len(raw_echoes) < 2:
            raise ValueError(f'tedana needs a multi-echo run, but {run_name} has a single echo.')

        reason = (
            'resampling was forced'
            if force_resample
            else "fMRIPrep's preprocessed echoes (--me-output-echos) were not found"
        )
        missing = missing_for_echoes(run_inputs)
        if missing:
            raise ValueError(
                f'Cannot generate the echoes of {run_name} from the raw data ({reason}): '
                f'missing {", ".join(missing)}.'
            )

        # As fMRIPrep, which refuses echoes of different shapes
        shapes = {Path(echo).name: nb.load(echo).shape for echo in raw_echoes}
        if len(set(shapes.values())) != 1:
            raise ValueError(
                'The raw echoes have different shapes: '
                + ', '.join(f'{name} {shape}' for name, shape in shapes.items())
            )

        return raw_echoes, True

    if force_resample:
        raise ValueError(
            f'Cannot generate the echoes of {run_name} (resampling was forced): the raw '
            "dataset is needed, with fMRIPrep's derivatives given with --derivatives."
        )

    if len(collected) < 2:
        raise ValueError(
            f'tedana needs the preprocessed echoes of a multi-echo run, but {len(collected)} '
            f'were found for {run_name}. Run fMRIPrep with --me-output-echos to write them, '
            "or give the raw dataset and fMRIPrep's derivatives (--derivatives) to generate "
            'them from the raw echoes.'
        )

    return collected, False


def init_raw_echoes_wf(
    *,
    echo_files,
    metadata,
    generation,
    run_inputs,
    omp_nthreads: int = 1,
    reason: str = "*fMRIPrep*'s preprocessed echoes were not available",
    name: str = 'raw_echoes_wf',
):
    """Bring each raw echo of a run into its BOLD reference, as fMRIPrep would have.

    Each echo is validated and slice-timing corrected as fMRIPrep corrected the run
    (:func:`~fmripost.workflows.resampling.init_bold_minimal_wf`), and resampled
    into the run's BOLD reference in one step with *nipost*, with fMRIPrep's head-motion
    transforms and, when fMRIPrep applied a fieldmap to the run, its fieldmap
    (:func:`~fmripost.workflows.resampling.init_bold_resample_wf`).
    How fMRIPrep processed the run (slice timing, Jacobian modulation, readout time) is
    resolved once for all echoes, from the first one
    (:func:`~fmripost_tedana.workflows.runs.resolve_generation`).

    Parameters
    ----------
    echo_files : :obj:`list` of :obj:`str`
        The raw BOLD series of each echo, in echo order.
    metadata : :obj:`list` of :obj:`dict`
        Metadata of each echo.
    generation : :class:`~fmripost_tedana.workflows.runs.Generation`
        How fMRIPrep processed the run.
    run_inputs : :class:`~fmripost.utils.collect.RunInputs`
        The run's collected derivatives.
    omp_nthreads : :obj:`int`
        Threads of each resampling.
    reason : :obj:`str`
        Why the echoes are generated, for the boilerplate.
    name : :obj:`str`
        Name of the workflow.

    Outputs
    -------
    echo_files
        The echoes, in the run's BOLD reference, in echo order.
    bold_minimal
        The validated, slice-timing corrected raw echoes, in echo order (for
        :func:`~fmripost_tedana.workflows.outputs.init_series_to_spaces_wf`).

    """
    import nibabel as nb
    from fmripost.interfaces.nipost import estimate_resample_mem_gb
    from fmripost.workflows.resampling import get_target_grid, init_bold_resample_wf
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_tedana.workflows.runs import target_shape

    workflow = Workflow(name=name)
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['echo_files', 'bold_minimal']),
        name='outputnode',
    )
    merge_echoes = pe.Node(niu.Merge(len(echo_files)), name='merge_echoes')
    merge_minimal = pe.Node(niu.Merge(len(echo_files)), name='merge_minimal')
    workflow.connect([
        (merge_echoes, outputnode, [('out', 'echo_files')]),
        (merge_minimal, outputnode, [('out', 'bold_minimal')]),
    ])  # fmt:skip

    target = get_target_grid(ECHO_PLAN, run_inputs)
    minimal_wfs = _minimal_wfs(echo_files, metadata, generation)
    descs = []
    for echo, (echo_file, echo_metadata, bold_minimal_wf) in enumerate(
        zip(echo_files, metadata, minimal_wfs, strict=True),
        start=1,
    ):
        workflow.connect([
            (bold_minimal_wf, merge_minimal, [('outputnode.bold_minimal', f'in{echo}')]),
        ])  # fmt:skip
        mem_gb = estimate_resample_mem_gb(
            nb.load(echo_file).shape,
            target_shape(target),
            fieldmap=bool(run_inputs.fmap_id),
            jacobian=generation.jacobian,
            dynamic_fmap=run_inputs.dynamic_fmap,
        )
        bold_resample_wf = init_bold_resample_wf(
            metadata=echo_metadata,
            run_inputs=run_inputs,
            plan=ECHO_PLAN,
            target=target,
            jacobian=generation.jacobian,
            fallback_trt=generation.fallback_trt,
            omp_nthreads=omp_nthreads,
            mem_gb=mem_gb,
            name=f'bold_func_echo{echo}_wf',
        )
        workflow.connect([
            (bold_minimal_wf, bold_resample_wf, [
                ('outputnode.bold_minimal', 'inputnode.bold_minimal'),
            ]),
            (bold_resample_wf, merge_echoes, [('outputnode.bold', f'in{echo}')]),
        ])  # fmt:skip

        # Every echo is processed alike, so the boilerplate describes the first one
        for child in (bold_minimal_wf, bold_resample_wf):
            if echo == 1:
                descs.append(child.__desc__ or '')

            child.__desc__ = ''

    workflow.__desc__ = (
        f'The {len(echo_files)} echoes were generated from the raw data ({reason}), '
        f'each as follows. {"".join(descs)}'
    )
    return workflow


def _minimal_wfs(echo_files, metadata, generation):
    """Validate and slice-timing correct each raw echo, as fMRIPrep corrected the run."""
    from fmripost.workflows.resampling import init_bold_minimal_wf

    return [
        init_bold_minimal_wf(
            bold_file=echo_file,
            metadata=echo_metadata,
            stc=generation.stc,
            stc_skip_vols=generation.stc_skip_vols,
            name=f'bold_minimal_echo{echo}_wf',
        )
        for echo, (echo_file, echo_metadata) in enumerate(
            zip(echo_files, metadata, strict=True),
            start=1,
        )
    ]


def init_echoes_minimal_wf(*, echo_files, metadata, generation, name='echoes_minimal_wf'):
    """Validate and slice-timing correct each raw echo, without resampling it.

    For a run whose echoes tedana takes from fMRIPrep, when the output spaces fMRIPrep
    did not write are generated from the raw echoes
    (:func:`~fmripost_tedana.workflows.outputs.init_series_to_spaces_wf`).

    Outputs
    -------
    bold_minimal
        The validated, slice-timing corrected raw echoes, in echo order.

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    workflow = Workflow(name=name)
    outputnode = pe.Node(niu.IdentityInterface(fields=['bold_minimal']), name='outputnode')
    merge_minimal = pe.Node(niu.Merge(len(echo_files)), name='merge_minimal')
    workflow.connect([(merge_minimal, outputnode, [('out', 'bold_minimal')])])
    minimal_wfs = _minimal_wfs(echo_files, metadata, generation)
    for echo, bold_minimal_wf in enumerate(minimal_wfs, start=1):
        workflow.connect([
            (bold_minimal_wf, merge_minimal, [('outputnode.bold_minimal', f'in{echo}')]),
        ])  # fmt:skip

    # Every echo is processed alike, so the boilerplate describes the first one
    workflow.__desc__ = minimal_wfs[0].__desc__ or ''
    for bold_minimal_wf in minimal_wfs:
        bold_minimal_wf.__desc__ = ''

    return workflow
