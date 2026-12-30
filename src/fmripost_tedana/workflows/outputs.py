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
"""Write tedana's outputs in the output spaces other than the BOLD reference.

tedana runs in the run's BOLD reference (``func``), where its outputs are written as they
are. Every other output space is planned with
:func:`~fmripost.utils.planning.plan_run`, as made from the BOLD reference
(``from_boldref=True``), so it is reached through fMRIPrep's coregistration and a chain
of its (and TemplateFlow's) anatomical transforms. In each output space, either

- fMRIPrep's preprocessed (optimally combined) BOLD series in that space is *collected*
  and denoised with tedana's ICA components, as fMRIPost-AROMA denoises its series: a
  volume, the GIFTI series of a surface space, or the CIFTI dense time series; or
- with ``--force resample``, or where fMRIPrep wrote no series, tedana's own optimally
  combined series (and fMRIPrep's brain mask) is *generated* in that space, and denoised
  there. In a volume, it is resampled from the BOLD reference, where tedana combined
  the echoes, as fMRIPrep resamples a multi-echo series; its data are then interpolated
  twice. (Rebuilding it from the raw echoes instead, each resampled to the volume in one
  step and combined there with tedana's echo-combination weights, is turned off: see
  :data:`REBUILD_FROM_RAW_ECHOES`.) A surface is sampled from the
  series in the anatomical reference, and the CIFTI file from it and the series in
  MNI152NLin6Asym, as fMRIPrep samples its own (:mod:`fmripost.workflows.surfaces`).

tedana's T2* and S0 maps are written in every output space, generated from the BOLD
reference (:func:`fmripost.workflows.maps.init_map_to_spaces_wf`).

.. autodata:: REBUILD_FROM_RAW_ECHOES
.. autofunction:: plan_outputs
.. autoclass:: OutputPlan
.. autoclass:: RawEchoes
.. autofunction:: init_series_to_spaces_wf
.. autofunction:: init_space_outputs_wf

"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING

from fmripost.workflows.runs import estimate_datasink_mem_gb
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from fmripost_tedana import config

if TYPE_CHECKING:
    from fmripost.utils.planning import RunPlan, SpacePlan

#: The brain mask written in each output space, named as fMRIPrep names its own
BOLD_MASK_ENTITIES = {'desc': 'brain', 'suffix': 'mask', 'compress': True}

#: Whether a generated volume is rebuilt from the raw echoes (each resampled to the volume
#: in one step, and combined there with tedana's weights, resampled to it) when they are
#: available, rather than resampled from tedana's combined series in the BOLD reference.
#: Off: a series combined in an output space differs from the one tedana combined in the
#: BOLD reference where the weights change from voxel to voxel (the edge of the brain,
#: and where the adaptive mask drops echoes), so the series is resampled, as fMRIPrep
#: resamples a multi-echo series, until the weights can be made to resample well.
REBUILD_FROM_RAW_ECHOES = False

#: Interpolation order and data type of each image resampled from the BOLD reference
RESAMPLED_IMAGES = {
    'optcom': (3, 'float32'),
    't2star': (1, 'float32'),
    's0': (1, 'float32'),
    'bold_mask': (0, 'uint8'),
}


@dataclasses.dataclass(frozen=True)
class OutputPlan:
    """How tedana's outputs are obtained in each output space."""

    #: Every space, as generated from the BOLD reference (``plan_run(from_boldref=True)``),
    #: with the internal spaces that surfaces and CIFTI files are sampled from
    run_plan: RunPlan
    #: The output spaces whose series is fMRIPrep's, by key, as collected plans
    collected: Mapping[str, SpacePlan]

    @property
    def native(self) -> bool:
        """Whether the BOLD reference (``func``) is an output space."""
        return any(plan.kind == 'func' for plan in self.run_plan.outputs)

    @property
    def outputs(self) -> tuple:
        """The plans of the output spaces other than the BOLD reference."""
        return tuple(
            self.collected.get(plan.key, plan)
            for plan in self.run_plan.outputs
            if plan.kind != 'func'
        )

    @property
    def generated(self) -> tuple:
        """The plans of the output spaces where tedana's series is generated."""
        return tuple(plan for plan in self.outputs if plan.action == 'generate')


def plan_outputs(
    run_inputs,
    spaces,
    *,
    cifti_density: str | None = None,
    force_resample: bool = False,
    ignore_goodvoxels: bool = False,
) -> OutputPlan:
    """Decide how tedana's outputs are obtained in each output space.

    Every space is planned as generated from the BOLD reference
    (:func:`~fmripost.utils.planning.plan_run` with ``from_boldref=True``), which is
    how tedana's series is generated there and how its T2* and S0 maps always are.
    Then each output space other than the BOLD reference is collected instead, when
    fMRIPrep wrote its preprocessed series there (unless ``force_resample``): a volume
    with its brain mask, the GIFTI series of both hemispheres of a surface space, or the
    CIFTI dense time series.

    Parameters
    ----------
    run_inputs : :class:`~fmripost.utils.collect.RunInputs`
        The run's collected derivatives.
    spaces : :obj:`list` of :obj:`tuple`
        Requested output spaces, as ``(space, spec)`` pairs
        (see :func:`~fmripost.utils.planning.get_output_spaces`).
    cifti_density : :obj:`str` or :obj:`None`
        The grayordinate density of the CIFTI output (``--cifti-output``), if any.
    force_resample : :obj:`bool`
        Generate every space, even those fMRIPrep wrote.
    ignore_goodvoxels : :obj:`bool`
        Sample onto surfaces without fMRIPrep's good-voxels mask (``--ignore goodvoxels``).
        It has no effect on the series fMRIPrep wrote, which is logged as a warning.

    Raises
    ------
    ValueError
        If tedana's outputs cannot be written in some space. The message lists every
        such space and what it misses.

    """
    from fmripost.utils.planning import plan_run

    run_plan = plan_run(
        run_inputs,
        spaces,
        processing_space=('func', {}),
        required_references=(),
        has_raw_bold=False,
        multi_echo=False,
        from_boldref=True,
        ignore_goodvoxels=ignore_goodvoxels,
        cifti_density=cifti_density,
    )
    collected = {}
    if not force_resample:
        for plan in run_plan.outputs:
            fmriprep = _collected_plan(plan, run_inputs)
            if fmriprep is not None:
                collected[plan.key] = fmriprep

    sampled = [key for key, plan in collected.items() if plan.kind in ('surface', 'cifti')]
    if ignore_goodvoxels and sampled:
        config.loggers.workflow.warning(
            "--ignore goodvoxels has no effect on fMRIPrep's preprocessed series "
            f"({', '.join(sampled)}), only on tedana's maps there; use --force resample to "
            "generate tedana's series."
        )

    return OutputPlan(run_plan=run_plan, collected=collected)


def _collected_plan(plan, run_inputs):
    """Return the plan of fMRIPrep's series in an output space, or ``None`` if it has none."""
    if plan.kind == 'func':
        return None

    if plan.kind == 'cifti':
        if not run_inputs.cifti:
            return None

        return dataclasses.replace(plan, action='collect', bold=run_inputs.cifti, depends_on=())

    found = run_inputs.preproc.get(plan.key, {})
    if plan.kind == 'surface':
        bold = found.get('bold')
        if not bold:
            return None

        return dataclasses.replace(plan, action='collect', bold=bold, depends_on=())

    if not (found.get('bold') and found.get('mask')):
        return None

    return dataclasses.replace(plan, action='collect', bold=found['bold'], mask=found['mask'])


def series_kind(plan) -> str:
    """Return the kind of a space's series: ``'volume'``, ``'surface'`` or ``'cifti'``.

    Examples
    --------
    >>> from fmripost.utils.planning import SpacePlan
    >>> series_kind(SpacePlan('fsnative', {}, 'collect', 'surface'))
    'surface'
    >>> series_kind(SpacePlan('fsLR', {'den': '91k'}, 'collect', 'cifti'))
    'cifti'
    >>> series_kind(SpacePlan('T1w', {}, 'collect', 'anat'))
    'volume'

    """
    return plan.kind if plan.kind in ('surface', 'cifti') else 'volume'


def _volume_sources(output_plan) -> list[str]:
    """Keys of the volumes tedana's series is resampled to, in the order planned.

    These are the generated volumes, and the volumes the generated surfaces and CIFTI
    files are sampled from.
    """
    plans = {plan.key: plan for plan in output_plan.run_plan.spaces}
    needed = set()
    for plan in output_plan.generated:
        if plan.kind == 'surface':
            needed.update(plan.depends_on)
        elif plan.kind == 'cifti':
            surface_key, volume_key = plan.depends_on
            needed.update(plans[surface_key].depends_on)
            needed.add(volume_key)
        else:
            needed.add(plan.key)

    return [plan.key for plan in output_plan.run_plan.topological() if plan.key in needed]


def _sub_plan(run_plan, keys):
    """A run plan whose outputs are the given spaces, and only them."""
    from fmripost.utils.planning import RunPlan

    return RunPlan(
        spaces=tuple(
            dataclasses.replace(plan, internal=plan.key not in keys) for plan in run_plan.spaces
        ),
        processing_key=run_plan.processing_key,
    )


def map_plan(output_plan):
    """The run plan tedana's maps are written with: every output space but ``func``.

    tedana writes its maps in the BOLD reference itself. In a volume where fMRIPrep's
    series is collected, the maps are resampled to the grid of its brain mask, so they
    match the denoised series voxel for voxel.
    """
    from fmripost.utils.planning import RunPlan

    def _for_maps(plan):
        if plan.kind == 'func':
            return dataclasses.replace(plan, internal=True)

        collected = output_plan.collected.get(plan.key)
        if collected is not None and series_kind(plan) == 'volume' and not plan.target_image:
            return dataclasses.replace(plan, target_image=collected.mask)

        return plan

    run_plan = output_plan.run_plan
    return RunPlan(
        spaces=tuple(_for_maps(plan) for plan in run_plan.spaces),
        processing_key=run_plan.processing_key,
    )


@dataclasses.dataclass(frozen=True)
class RawEchoes:
    """The raw echoes of a run, which the generated output spaces are made from."""

    #: The raw BOLD series of each echo, in echo order
    echo_files: tuple[str, ...]
    #: Metadata of each echo
    metadata: tuple[dict, ...]
    #: How fMRIPrep processed the run (:class:`~fmripost.workflows.runs.Generation`)
    generation: object
    #: The echo times, in echo order
    echo_times: tuple[float, ...]


def init_series_to_spaces_wf(
    *,
    output_plan,
    run_inputs,
    repetition_time: float,
    raw_echoes: RawEchoes | None = None,
    skip_vols: int = 0,
    omp_nthreads: int = 1,
    mem_gb: float = 1.0,
    name: str = 'optcom_to_spaces_wf',
):
    """Generate tedana's optimally combined series in the output spaces fMRIPrep didn't.

    By default (without ``raw_echoes``), tedana's combined series is resampled from the
    BOLD reference in one step, with cubic B-splines, as fMRIPrep resamples a multi-echo
    series, so it is interpolated twice.

    With the raw echoes (``raw_echoes``, which :data:`REBUILD_FROM_RAW_ECHOES` turns
    off), each volume is made as tedana makes its
    combined series, without resampling that series: each raw echo is resampled to the
    volume in one step, as fMRIPrep resamples a series
    (:func:`~fmripost.workflows.resampling.init_bold_resample_wf`), and the echoes are
    combined there with tedana's echo-combination weights
    (:class:`~fmripost_tedana.interfaces.tedana.TedanaEchoWeights`, from its T2* map and
    adaptive mask), resampled to the volume with linear interpolation. The
    non-steady-state volumes, which tedana removed, are removed afterwards.

    fMRIPrep's brain mask is resampled with nearest neighbors
    (:func:`~fmripost.workflows.maps.init_map_to_spaces_wf`). A surface is sampled from
    the series resampled to the anatomical reference, and the CIFTI file from it and
    the series resampled to MNI152NLin6Asym, as fMRIPrep samples its own
    (:mod:`fmripost.workflows.surfaces`). Volumes that only surfaces and CIFTI files
    need are computed, and not written.

    Parameters
    ----------
    output_plan : :class:`OutputPlan`
        The run's output spaces (see :func:`plan_outputs`).
    run_inputs : :class:`~fmripost.utils.collect.RunInputs`
        The run's collected derivatives.
    repetition_time : :obj:`float`
        Repetition time of the series, for the CIFTI dense time series.
    raw_echoes : :class:`RawEchoes` or :obj:`None`
        The raw echoes, to make the volumes from; ``None`` to resample tedana's
        combined series.
    skip_vols : :obj:`int`
        Number of non-steady-state volumes, which tedana removed from its combined series.
        They are removed from the series made from the raw echoes.
    mem_gb : :obj:`float`
        Memory estimate of a BOLD series in an output space, in GB.

    Inputs
    ------
    optcom
        tedana's optimally combined series, in the BOLD reference (without
        ``raw_echoes``).
    t2star, adaptive_mask
        tedana's T2* map and adaptive mask, in the BOLD reference (with ``raw_echoes``).
    bold_minimal
        The validated, slice-timing corrected raw echoes, in echo order (with
        ``raw_echoes``; see :func:`~fmripost_tedana.workflows.echoes.init_echoes_minimal_wf`).

    Outputs
    -------
    One field per generated output space, named by
    :func:`~fmripost.workflows.runs.space_slug`: a volume, an ``[L, R]`` pair of GIFTI
    series, or a CIFTI dense time series. A volume also has its brain mask in
    ``<slug>_mask``, and a CIFTI file its metadata in ``<slug>_metadata``.

    """
    from fmripost.workflows.maps import init_map_to_spaces_wf
    from fmripost.workflows.surfaces import init_bold_cifti_wf, init_bold_surface_wf
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_tedana.workflows.runs import space_slug

    run_plan = output_plan.run_plan
    plans = {plan.key: plan for plan in run_plan.spaces}
    generated = output_plan.generated
    volumes = [plan for plan in generated if series_kind(plan) == 'volume']
    fields = [space_slug(plan) for plan in generated]
    fields += [f'{space_slug(plan)}_mask' for plan in volumes]
    fields += [f'{space_slug(plan)}_metadata' for plan in generated if plan.kind == 'cifti']

    workflow = Workflow(name=name)
    workflow.__desc__ = ''
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['optcom', 't2star', 'adaptive_mask', 'bold_minimal']),
        name='inputnode',
    )
    outputnode = pe.Node(niu.IdentityInterface(fields=fields), name='outputnode')

    sources = _volume_sources(output_plan)
    if raw_echoes is None:
        series = _resample_optcom(
            workflow,
            inputnode,
            run_plan=_sub_plan(run_plan, sources),
            run_inputs=run_inputs,
            omp_nthreads=omp_nthreads,
            mem_gb=mem_gb,
        )
    else:
        series = _combine_raw_echoes(
            workflow,
            inputnode,
            raw_echoes=raw_echoes,
            run_plan=_sub_plan(run_plan, sources),
            run_inputs=run_inputs,
            skip_vols=skip_vols,
            omp_nthreads=omp_nthreads,
        )

    for plan in volumes:
        node, field = series[plan.key]
        workflow.connect([(node, outputnode, [(field, space_slug(plan))])])

    if volumes:
        order, dtype = RESAMPLED_IMAGES['bold_mask']
        mask_wf = init_map_to_spaces_wf(
            run_plan=_sub_plan(run_plan, [plan.key for plan in volumes]),
            run_inputs=run_inputs,
            order=order,
            output_dtype=dtype,
            data="fMRIPrep's brain mask",
            omp_nthreads=omp_nthreads,
            name='resample_mask_wf',
        )
        mask_wf.__desc__ = None
        mask_wf.inputs.inputnode.in_file = run_inputs.bold_mask
        workflow.connect([
            (mask_wf, outputnode, [
                (f'outputnode.{space_slug(plan)}', f'{space_slug(plan)}_mask')
                for plan in volumes
            ]),
        ])  # fmt:skip

    for plan in generated:
        slug = space_slug(plan)
        if plan.kind == 'surface':
            [anat_key] = plan.depends_on
            surface_wf = init_bold_surface_wf(
                plan=plan,
                run_inputs=run_inputs,
                omp_nthreads=omp_nthreads,
                mem_gb=mem_gb,
                name=f'surf_{slug}_wf',
                data="tedana's optimally combined series",
            )
            node, field = series[anat_key]
            workflow.connect([
                (node, surface_wf, [(field, 'inputnode.bold_anat')]),
                (surface_wf, outputnode, [('outputnode.bold_gifti', slug)]),
            ])  # fmt:skip
            workflow.__desc__ += surface_wf.__desc__
            surface_wf.__desc__ = None
        elif plan.kind == 'cifti':
            surface_key, volume_key = plan.depends_on
            surface_plan = plans[surface_key]
            [anat_key] = surface_plan.depends_on
            cifti_wf = init_bold_cifti_wf(
                plan=plan,
                surface_plan=surface_plan,
                run_inputs=run_inputs,
                repetition_time=repetition_time,
                omp_nthreads=omp_nthreads,
                mem_gb=mem_gb,
                name=f'cifti_{slug}_wf',
                data="tedana's optimally combined series",
            )
            anat_node, anat_field = series[anat_key]
            std_node, std_field = series[volume_key]
            workflow.connect([
                (anat_node, cifti_wf, [(anat_field, 'inputnode.bold_anat')]),
                (std_node, cifti_wf, [(std_field, 'inputnode.bold_std')]),
                (cifti_wf, outputnode, [
                    ('outputnode.bold_cifti', slug),
                    ('outputnode.cifti_metadata', f'{slug}_metadata'),
                ]),
            ])  # fmt:skip
            workflow.__desc__ += cifti_wf.__desc__
            cifti_wf.__desc__ = None

    return workflow


def _resample_optcom(workflow, inputnode, *, run_plan, run_inputs, omp_nthreads, mem_gb):
    """Resample tedana's combined series to each output volume of ``run_plan``.

    Returns the node and field of the series in each volume, by key.
    """
    from fmripost.workflows.maps import init_map_to_spaces_wf

    from fmripost_tedana.workflows.runs import space_slug

    order, dtype = RESAMPLED_IMAGES['optcom']
    resample_wf = init_map_to_spaces_wf(
        run_plan=run_plan,
        run_inputs=run_inputs,
        order=order,
        output_dtype=dtype,
        data="tedana's optimally combined series",
        omp_nthreads=omp_nthreads,
        mem_gb=mem_gb,
        name='resample_optcom_wf',
    )
    # The methods text of the volumes is in fMRIPost-tedana's own description
    resample_wf.__desc__ = None
    workflow.connect([(inputnode, resample_wf, [('optcom', 'inputnode.in_file')])])
    return {plan.key: (resample_wf, f'outputnode.{space_slug(plan)}') for plan in run_plan.outputs}


def _combine_raw_echoes(
    workflow,
    inputnode,
    *,
    raw_echoes,
    run_plan,
    run_inputs,
    skip_vols,
    omp_nthreads,
):
    """Resample each raw echo to each output volume of ``run_plan``, and combine them there.

    The echoes are combined with tedana's weights, resampled to each volume with linear
    interpolation and renormalized there (:class:`~fmripost.interfaces.echoes.CombineEchoes`).
    The first ``skip_vols`` volumes, which tedana removed from its own series, are removed
    last: fMRIPrep's head-motion transforms have one per volume of the raw series.
    Returns the node and field of the series in each volume, by key.
    """
    import nibabel as nb
    from fmripost.interfaces.echoes import CombineEchoes
    from fmripost.interfaces.nipost import estimate_resample_mem_gb
    from fmripost.workflows.maps import init_map_to_spaces_wf
    from fmripost.workflows.resampling import get_target_grid, init_bold_resample_wf

    from fmripost_tedana.interfaces.tedana import TedanaEchoWeights
    from fmripost_tedana.workflows.runs import space_slug, target_shape

    n_echoes = len(raw_echoes.echo_files)
    generation = raw_echoes.generation
    weights = pe.Node(
        TedanaEchoWeights(echo_times=list(raw_echoes.echo_times)),
        name='echo_weights',
    )
    # Linear, so that the weights of a voxel stay between those of its neighbors
    weights_wf = init_map_to_spaces_wf(
        run_plan=run_plan,
        run_inputs=run_inputs,
        order=1,
        output_dtype='float32',
        data="tedana's echo-combination weights",
        omp_nthreads=omp_nthreads,
        name='resample_weights_wf',
    )
    weights_wf.__desc__ = None
    workflow.connect([
        (inputnode, weights, [
            ('t2star', 't2star'),
            ('adaptive_mask', 'adaptive_mask'),
        ]),
        (weights, weights_wf, [('out_file', 'inputnode.in_file')]),
    ])  # fmt:skip

    select = [
        pe.Node(niu.Select(index=[index]), name=f'select_echo{index + 1}')
        for index in range(n_echoes)
    ]
    for node in select:
        workflow.connect([(inputnode, node, [('bold_minimal', 'inlist')])])

    shape = nb.load(raw_echoes.echo_files[0]).shape
    series = {}
    for plan in run_plan.outputs:
        slug = space_slug(plan)
        target = get_target_grid(plan, run_inputs)
        resample_mem_gb = estimate_resample_mem_gb(
            shape,
            target_shape(target, run_inputs.boldrefs.get('run')),
            fieldmap=bool(run_inputs.fmap_id),
            jacobian=generation.jacobian,
            dynamic_fmap=run_inputs.dynamic_fmap,
        )
        merge = pe.Node(niu.Merge(n_echoes), name=f'merge_echoes_{slug}')
        for echo, (select_echo, echo_metadata) in enumerate(
            zip(select, raw_echoes.metadata, strict=True),
            start=1,
        ):
            echo_wf = init_bold_resample_wf(
                metadata=echo_metadata,
                run_inputs=run_inputs,
                plan=plan,
                target=target,
                jacobian=generation.jacobian,
                fallback_trt=generation.fallback_trt,
                omp_nthreads=omp_nthreads,
                mem_gb=resample_mem_gb,
                name=f'bold_{slug}_echo{echo}_wf',
            )
            # The methods text is in fMRIPost-tedana's own description
            echo_wf.__desc__ = None
            workflow.connect([
                (select_echo, echo_wf, [('out', 'inputnode.bold_minimal')]),
                (echo_wf, merge, [('outputnode.bold', f'in{echo}')]),
            ])  # fmt:skip

        combine = pe.Node(
            CombineEchoes(weight_volumes=list(range(n_echoes))),
            name=f'combine_echoes_{slug}',
            mem_gb=resample_mem_gb,
        )
        workflow.connect([
            (merge, combine, [('out', 'in_files')]),
            (weights_wf, combine, [(f'outputnode.{slug}', 'weights')]),
        ])  # fmt:skip
        series[plan.key] = (combine, 'out_file')
        if skip_vols:
            drop_nss = pe.Node(
                niu.Function(function=_drop_volumes, output_names=['out_file']),
                name=f'drop_nss_{slug}',
                mem_gb=resample_mem_gb,
            )
            drop_nss.inputs.skip_vols = skip_vols
            workflow.connect([(combine, drop_nss, [('out_file', 'in_file')])])
            series[plan.key] = (drop_nss, 'out_file')

    return series


def init_space_outputs_wf(
    *,
    plan,
    run_inputs,
    skip_vols: int,
    mem_gb: float,
    has_s0: bool = True,
    bold_shape: tuple | None = None,
    name: str | None = None,
):
    """Write tedana's outputs in one output space other than the BOLD reference.

    In a collected space, fMRIPrep's preprocessed BOLD series (a volume, the GIFTI
    series of both hemispheres, or the CIFTI dense time series) is denoised with tedana's
    ICA components, with each method of ``--denoising-method``. A volume is denoised
    within fMRIPrep's brain mask, which is written as well.

    In a generated space, tedana's optimally combined series, generated from the BOLD
    reference (see :func:`init_series_to_spaces_wf`), is written and denoised there,
    with the brain mask of a volume.

    tedana's T2* and S0 maps, generated in the space, are written in either case.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost.utils.collect import RunInputs
            from fmripost_tedana.utils.docs import mock_config
            from fmripost.utils.planning import SpacePlan
            from fmripost_tedana.workflows.outputs import init_space_outputs_wf

            with mock_config():
                wf = init_space_outputs_wf(
                    plan=SpacePlan(
                        space='T1w',
                        spec={},
                        action='collect',
                        kind='anat',
                        bold='bold.nii.gz',
                        mask='mask.nii.gz',
                    ),
                    run_inputs=RunInputs(
                        bold_file='bold.nii.gz',
                        entities={},
                        coreg_chain=('boldref2anat.txt',),
                    ),
                    skip_vols=0,
                    mem_gb=1,
                )

    Parameters
    ----------
    plan : :class:`~fmripost.utils.planning.SpacePlan`
        The plan of the space (see :func:`plan_outputs`).
    run_inputs : :class:`~fmripost.utils.collect.RunInputs`
        The run's collected derivatives.
    skip_vols : :obj:`int`
        Number of non-steady-state volumes, which tedana removed. They are removed from
        fMRIPrep's series before it is denoised.
    mem_gb : :obj:`float`
        Memory estimate of a BOLD series in the space, in GB.
    has_s0 : :obj:`bool`
        Whether there is an S0 map (tedana estimates none when it is given a T2* map).
    bold_shape : :obj:`tuple` or None
        Shape of the series (see :func:`fmripost.workflows.runs.output_shape`), to
        estimate the memory that writing it out needs.
    name : :obj:`str`
        Name of the workflow.

    Inputs
    ------
    bold, bold_mask, metadata
        tedana's optimally combined series generated in the space, the brain mask of a
        volume, and the metadata of a CIFTI file (a JSON file). Unused in a collected
        space.
    t2star, s0, t2star_metadata, s0_metadata
        tedana's T2* and S0 maps in the space, and the metadata of CIFTI maps.
    ica_mixing, metrics
        tedana's ICA mixing matrix, and the metrics and classification of its components.

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_tedana.interfaces.bids import DerivativesDataSink
    from fmripost_tedana.interfaces.tedana import TedanaDenoise
    from fmripost_tedana.workflows.runs import space_slug
    from fmripost_tedana.workflows.tedana import (
        NATIVE_DERIVATIVES,
        denoised_outputs,
        denoising_methods,
    )

    if plan.kind == 'func':
        raise ValueError("tedana's outputs in the BOLD reference are written as they are.")

    kind = series_kind(plan)
    surface = kind == 'surface'
    collected = plan.action == 'collect'
    workflow = Workflow(name=name or f'outputs_{space_slug(plan)}_wf')
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'bold',
                'bold_mask',
                'metadata',
                't2star',
                's0',
                't2star_metadata',
                's0_metadata',
                'ica_mixing',
                'metrics',
            ],
        ),
        name='inputnode',
    )
    entities = {
        **dict(NATIVE_DERIVATIVES),
        **dict(denoised_outputs()),
        'bold_mask': BOLD_MASK_ENTITIES,
    }

    def _node(interface, node_name, iterfield, **kwargs):
        # Each hemisphere of a surface space is processed, and written, on its own
        if surface:
            return pe.MapNode(interface, iterfield=iterfield, name=node_name, **kwargs)

        return pe.Node(interface, name=node_name, **kwargs)

    def _sink(output, metadata=None, shape=None):
        output_entities = dict(entities[output])
        if kind != 'volume':
            # GIFTI and CIFTI files keep their extensions
            output_entities.pop('compress', None)

        ds_output = _node(
            DerivativesDataSink(
                base_directory=config.execution.output_dir,
                source_file=run_inputs.bold_file,
                **output_entities,
                **plan.entities,
            ),
            f'ds_{output}',
            ['in_file', 'hemi'],
            mem_gb=estimate_datasink_mem_gb(shape),
        )
        if surface:
            ds_output.inputs.hemi = ['L', 'R']

        if metadata is not None:
            # The description of a CIFTI file's grayordinates
            read_metadata = pe.Node(
                niu.Function(function=_read_json, output_names=['metadata']),
                name=f'metadata_{output}',
                run_without_submitting=True,
            )
            workflow.connect([
                (inputnode, read_metadata, [(metadata, 'in_file')]),
                (read_metadata, ds_output, [('metadata', 'meta_dict')]),
            ])  # fmt:skip

        return ds_output

    if collected:
        inputnode.inputs.bold = [plan.bold['L'], plan.bold['R']] if surface else plan.bold
        if kind == 'volume':
            inputnode.inputs.bold_mask = plan.mask
    else:
        ds_optcom = _sink('optcom', 'metadata' if kind == 'cifti' else None, bold_shape)
        workflow.connect([(inputnode, ds_optcom, [('bold', 'in_file')])])

    if kind == 'volume':
        ds_mask = _sink('bold_mask')
        workflow.connect([(inputnode, ds_mask, [('bold_mask', 'in_file')])])

    for image in ('t2star', 's0') if has_s0 else ('t2star',):
        ds_image = _sink(image, f'{image}_metadata' if kind == 'cifti' else None)
        workflow.connect([(inputnode, ds_image, [(image, 'in_file')])])

    for method, (output, _) in zip(denoising_methods(), denoised_outputs(), strict=True):
        denoise = _node(
            # tedana already removed the non-steady-state volumes from its series
            TedanaDenoise(method=method, skip_vols=skip_vols if collected else 0),
            f'denoise_{method}',
            ['bold_file'],
            mem_gb=mem_gb,
        )
        ds_denoised = _sink(
            output,
            'metadata' if kind == 'cifti' and not collected else None,
            bold_shape,
        )
        workflow.connect([
            (inputnode, denoise, [
                ('bold', 'bold_file'),
                ('ica_mixing', 'mixing'),
                ('metrics', 'metrics'),
            ]),
            (denoise, ds_denoised, [('denoised_file', 'in_file')]),
        ])  # fmt:skip
        if kind == 'volume':
            workflow.connect([(inputnode, denoise, [('bold_mask', 'mask_file')])])

    return workflow


def _drop_volumes(in_file, skip_vols):
    """Remove the first ``skip_vols`` volumes of a BOLD series."""
    from pathlib import Path

    import nibabel as nb

    out_file = Path(Path(in_file).name).absolute()
    nb.load(in_file).slicer[..., skip_vols:].to_filename(out_file)
    return str(out_file)


def _read_json(in_file):
    """Read a JSON file into a dictionary."""
    import json
    from pathlib import Path

    return json.loads(Path(in_file).read_text())
