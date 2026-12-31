"""Workflows to combine T2* maps across runs (``--combine-t2star``).

.. autofunction:: init_run_t2star_wf
.. autofunction:: init_combine_t2star_wf

"""

from fmripost.workflows.runs import estimate_datasink_mem_gb
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from fmripost_tedana import config


def init_run_t2star_wf(*, setup, name: str):
    """Estimate the T2* map of a run, before the maps of the runs are combined.

    T2* is estimated with tedana's ``t2smap``, with the settings tedana would estimate it
    with when it denoises the run. Only runs whose T2* map is not collected (e.g., with
    ``--force t2star``) need it. The echoes are generated here if they are not fMRIPrep's.

    Parameters
    ----------
    setup : :class:`~fmripost_tedana.workflows.base.RunSetup`
        The run's inputs.
    name : :obj:`str`
        Name of the workflow.

    Outputs
    -------
    t2star
        T2* map of the run (``desc-run_T2starmap``), in its BOLD reference.
    echo_files
        The echoes, in the run's BOLD reference, in echo order.
    bold_minimal
        The validated, slice-timing corrected raw echoes (only for generated echoes).

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_tedana.interfaces.bids import DerivativesDataSink
    from fmripost_tedana.interfaces.tedana import T2SMap
    from fmripost_tedana.workflows.base import _tedana_mem_gb, init_setup_echoes_wf
    from fmripost_tedana.workflows.runs import absorb_desc, clean_datasinks

    workflow = Workflow(name=name)
    workflow.__desc__ = ''
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['t2star', 'echo_files', 'bold_minimal']),
        name='outputnode',
    )

    omp_nthreads = config.nipype.omp_nthreads
    n_threads = min(omp_nthreads, config.nipype.nprocs or omp_nthreads)
    t2smap = pe.Node(
        T2SMap(
            echo_times=setup.echo_times,
            mask=setup.run_inputs.bold_mask,
            dummy_scans=setup.skip_vols,
            masktype=list(config.workflow.masktype),
            fittype=config.workflow.fittype,
            interpolate_failing_voxels=config.workflow.interpolate_failing_voxels,
            n_threads=n_threads,
            backend=config.workflow.backend,
        ),
        name='t2smap',
        mem_gb=_tedana_mem_gb(setup.echo_files),
        n_procs=n_threads,
    )
    if setup.generation is not None:
        raw_echoes_wf = init_setup_echoes_wf(setup)
        absorb_desc(workflow, raw_echoes_wf)
        workflow.connect([
            (raw_echoes_wf, t2smap, [('outputnode.echo_files', 'in_files')]),
            (raw_echoes_wf, outputnode, [
                ('outputnode.echo_files', 'echo_files'),
                ('outputnode.bold_minimal', 'bold_minimal'),
            ]),
        ])  # fmt:skip
    else:
        t2smap.inputs.in_files = list(setup.echo_files)
        outputnode.inputs.echo_files = list(setup.echo_files)

    ds_run_t2star = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            source_file=setup.name_source,
            desc='run',
            suffix='T2starmap',
            compress=True,
        ),
        name='ds_run_t2star',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([
        (t2smap, ds_run_t2star, [('t2star', 'in_file')]),
        (ds_run_t2star, outputnode, [('out_file', 't2star')]),
    ])  # fmt:skip

    fit_desc = 'log-linear' if config.workflow.fittype == 'loglin' else 'monoexponential'
    workflow.__desc__ += (
        f"T2* was estimated in each voxel with a {fit_desc} fit to the run's echoes, with "
        "*tedana*'s `t2smap`.\n"
    )
    if config.workflow.fittype == 'curvefit' and config.workflow.interpolate_failing_voxels:
        workflow.__desc__ += (
            'In the voxels where the fit failed, T2* was interpolated from their nearest '
            'neighbors where it did not.\n'
        )

    return clean_datasinks(workflow)


def init_combine_t2star_wf(*, group, space: str, spec: dict, method: str, name: str):
    """Combine the T2* maps of a group of runs, and resample the result to each run.

    #. Each run's T2* map is zeroed outside the brain and where the fit failed, and
       resampled, with its valid voxels, to the T2* space (linear interpolation).
    #. The maps are combined (see
       :func:`~fmripost_tedana.utils.t2star.combine_t2star_maps`), and the combined map is
       written in the T2* space.
    #. The combined map is resampled, with its mask, back to each run's BOLD reference.
       Voxels the combined map does not cover keep the run's own T2*.

    The report shows the combined map, and how similar the runs' maps are in the T2*
    space: the correlation and median absolute difference of each pair of runs
    (``desc-t2starSimilarity``), the standard deviation of T2* across runs
    (``desc-t2starSpread``), and the number of runs valid in each voxel
    (``desc-t2starCoverage``).

    Parameters
    ----------
    group : :class:`~fmripost.utils.groups.RunGroup`
        The runs and their transforms.
    space, spec
        The T2* space (``--t2star-space``).
    method
        ``mean`` or ``weighted-mean`` (``--combine-t2star``).
    name
        Name of the workflow.

    Inputs
    ------
    t2star_<i>
        T2* map of the ``i``-th run of the group, in its BOLD reference.
    bold_mask_<i>
        Brain mask of the ``i``-th run, in its BOLD reference.

    Outputs
    -------
    t2star_<i>
        Combined T2* map, in the BOLD reference of the ``i``-th run.

    """
    from fmripost.interfaces.nipost import NiPostResampleImage
    from fmripost.utils.groups import group_name_source, run_labels, shared_space_entities
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.nibabel import GenerateSamplingReference

    from fmripost_tedana.interfaces.bids import DerivativesDataSink
    from fmripost_tedana.interfaces.t2star import (
        CombineT2StarMaps,
        FillT2StarMap,
        MapRPT,
        MaskT2StarMap,
        T2StarSimilarityRPT,
        T2StarSpread,
    )
    from fmripost_tedana.utils.t2star import GROUP_ENTITIES
    from fmripost_tedana.workflows.runs import clean_datasinks

    n_runs = len(group.runs)
    workflow = Workflow(name=name)
    workflow.__desc__ = describe_t2star_combination(method, space, spec)

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[f'{field}_{i}' for i in range(n_runs) for field in ('t2star', 'bold_mask')],
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=[f't2star_{i}' for i in range(n_runs)]),
        name='outputnode',
    )

    # The grid of the T2* space
    grid = group.grid
    if grid.keep_native:
        t2star_ref = pe.Node(
            GenerateSamplingReference(
                fixed_image=grid.fixed_image,
                moving_image=group.moving_image,
                keep_native=True,
            ),
            name='t2star_ref',
            mem_gb=0.3,
        )
        if grid.fov_mask:
            t2star_ref.inputs.fov_mask = grid.fov_mask
    else:
        t2star_ref = pe.Node(niu.IdentityInterface(fields=['out_file']), name='t2star_ref')
        t2star_ref.inputs.out_file = grid.fixed_image

    merge_maps = pe.Node(niu.Merge(n_runs), name='merge_maps', run_without_submitting=True)
    merge_weights = pe.Node(niu.Merge(n_runs), name='merge_weights', run_without_submitting=True)
    combine = pe.Node(CombineT2StarMaps(method=method), name='combine')
    if method == 'weighted-mean':
        # T2* is fit without the non-steady-state volumes
        combine.inputs.n_volumes = [run.n_volumes - run.skip_vols for run in group.runs]

    workflow.connect([
        (merge_maps, combine, [('out', 't2star_maps')]),
        (merge_weights, combine, [('out', 'weights')]),
    ])  # fmt:skip

    for i_run, (run, transforms) in enumerate(zip(group.runs, group.transforms, strict=True)):
        mask_t2star = pe.Node(MaskT2StarMap(), name=f'mask_t2star_{i_run}')
        workflow.connect([
            (inputnode, mask_t2star, [
                (f't2star_{i_run}', 't2star_map'),
                (f'bold_mask_{i_run}', 'mask'),
            ]),
        ])  # fmt:skip

        # To the T2* space
        for label, image, merge in (
            ('map', 'out_file', merge_maps),
            ('weight', 'out_weight', merge_weights),
        ):
            to_space = pe.Node(
                NiPostResampleImage(
                    transforms=list(transforms.to_space),
                    inverse=list(transforms.to_space_inverse),
                    order=1,
                    output_dtype='float32',
                ),
                name=f'{label}_to_space_{i_run}',
                mem_gb=run.mem_gb['filesize'],
            )
            workflow.connect([
                (mask_t2star, to_space, [(image, 'in_file')]),
                (t2star_ref, to_space, [('out_file', 'target_ref')]),
                (to_space, merge, [('out_file', f'in{i_run + 1}')]),
            ])  # fmt:skip

        # Back to the run's BOLD reference, on the grid of its T2* map
        fill_t2star = pe.Node(FillT2StarMap(), name=f'fill_t2star_{i_run}')
        for label, image, field in (
            ('map', 'out_file', 'combined'),
            ('weight', 'out_weight', 'weight'),
        ):
            to_run = pe.Node(
                NiPostResampleImage(
                    transforms=list(transforms.from_space),
                    inverse=list(transforms.from_space_inverse),
                    order=1,
                    output_dtype='float32',
                ),
                name=f'combined_{label}_to_run_{i_run}',
                mem_gb=run.mem_gb['filesize'],
            )
            workflow.connect([
                (combine, to_run, [(image, 'in_file')]),
                (inputnode, to_run, [(f't2star_{i_run}', 'target_ref')]),
                (to_run, fill_t2star, [('out_file', field)]),
            ])  # fmt:skip

        workflow.connect([
            (inputnode, fill_t2star, [
                (f't2star_{i_run}', 'run_t2star'),
                (f'bold_mask_{i_run}', 'mask'),
            ]),
            (fill_t2star, outputnode, [('out_file', f't2star_{i_run}')]),
        ])  # fmt:skip

    # The combined map, in the T2* space
    name_source = group_name_source([run.name_source for run in group.runs], GROUP_ENTITIES)
    entities = shared_space_entities(space, spec)
    merge_sources = pe.Node(niu.Merge(n_runs), name='merge_sources', run_without_submitting=True)
    sources = pe.Node(
        niu.Function(function=_add_sources, output_names=['metadata']),
        name='sources',
        run_without_submitting=True,
    )
    links = config.execution.dataset_links or {}
    sources.inputs.datasets = {
        '': str(config.execution.output_dir),
        **{key: str(path) for key, path in links.items()},
    }
    workflow.connect([
        (inputnode, merge_sources, [(f't2star_{i}', f'in{i + 1}') for i in range(n_runs)]),
        (merge_sources, sources, [('out', 'sources')]),
        (combine, sources, [('metadata', 'metadata')]),
    ])  # fmt:skip

    ds_combined = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            source_file=name_source,
            compress=True,
            desc='combined',
            suffix='T2starmap',
            **entities,
        ),
        name='ds_combined',
        mem_gb=estimate_datasink_mem_gb(),
    )
    ds_combined_mask = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            source_file=name_source,
            compress=True,
            desc='combinedT2star',
            suffix='mask',
            **entities,
        ),
        name='ds_combined_mask',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([
        (combine, ds_combined, [('out_file', 'in_file')]),
        (sources, ds_combined, [('metadata', 'meta_dict')]),
        (combine, ds_combined_mask, [('out_mask', 'in_file')]),
    ])  # fmt:skip

    # Reports: the combined map, and how similar the runs' maps are
    similarity = pe.Node(
        T2StarSimilarityRPT(run_labels=run_labels([run.name_source for run in group.runs])),
        name='similarity',
    )
    spread = pe.Node(T2StarSpread(), name='spread')
    workflow.connect([
        (merge_maps, similarity, [('out', 't2star_maps')]),
        (merge_weights, similarity, [('out', 'weights')]),
        (merge_maps, spread, [('out', 't2star_maps')]),
        (merge_weights, spread, [('out', 'weights')]),
    ])  # fmt:skip

    reports = [('t2starSimilarity', similarity)]
    for desc, source, image, mask in (
        ('t2starCombined', combine, 'out_file', 'out_mask'),
        ('t2starSpread', spread, 'out_spread', 'out_spread_mask'),
        ('t2starCoverage', spread, 'out_coverage', 'out_coverage_mask'),
    ):
        plot = pe.Node(MapRPT(), name=f'plot_{desc}', mem_gb=0.5)
        workflow.connect([
            (source, plot, [(image, 'in_file'), (mask, 'mask')]),
            (t2star_ref, plot, [('out_file', 'underlay')]),
        ])  # fmt:skip
        reports.append((desc, plot))

    for desc, report in reports:
        ds_report = pe.Node(
            DerivativesDataSink(
                base_directory=config.execution.output_dir,
                source_file=name_source,
                datatype='figures',
                desc=desc,
                suffix='T2starmap',
                extension='.svg',
                **entities,
            ),
            name=f'ds_report_{desc}',
            mem_gb=estimate_datasink_mem_gb(),
        )
        workflow.connect([(report, ds_report, [('out_report', 'in_file')])])

    return clean_datasinks(workflow)


def _add_sources(metadata, sources, datasets):
    """Add the runs' T2* maps, in order, to the combined map's metadata, as BIDS URIs.

    >>> metadata = _add_sources(
    ...     {'NumberOfRuns': 3},
    ...     ['/out/sub-01/a.nii.gz', '/fmriprep/sub-01/b.nii.gz', '/c.nii.gz'],
    ...     {'': '/out', 'fmriprep': '/fmriprep'},
    ... )
    >>> metadata['Sources']
    ['bids::sub-01/a.nii.gz', 'bids:fmriprep:sub-01/b.nii.gz', '/c.nii.gz']

    """
    from pathlib import Path

    uris = []
    for source in sources:
        # The innermost dataset: derivatives may be inside of the raw dataset
        parents = [
            (len(Path(root).parts), name, root)
            for name, root in datasets.items()
            if Path(source).is_relative_to(root)
        ]
        if parents:
            _, name, root = max(parents)
            uris.append(f'bids:{name}:{Path(source).relative_to(root).as_posix()}')
        else:
            uris.append(str(source))

    return {**metadata, 'Sources': uris}


def describe_t2star_combination(method: str, space: str, spec: dict) -> str:
    """Describe the combination of the T2* maps, for the boilerplate.

    Examples
    --------
    >>> print(describe_t2star_combination('mean', 'T1w', {}))  # doctest: +ELLIPSIS
    The T2* maps of the runs were then combined...
    >>> 'number of volumes' in describe_t2star_combination('weighted-mean', 'session', {})
    True

    """
    from fmripost.utils.groups import SHARED_BOLD_REFERENCES, shared_space_entities

    if space in SHARED_BOLD_REFERENCES:
        where = f'the {space}-level BOLD reference of *fMRIPrep* (`--bold-coreg-level {space}`)'
    else:
        entities = shared_space_entities(space, spec)
        where = ', '.join(f'{key}-{value}' for key, value in entities.items())

    weighted = ''
    if method == 'weighted-mean':
        weighted = ', weighted by the number of volumes of each run'

    return f"""\
The T2* maps of the runs were then combined, among runs with the same echo times, voxel size
and readout time.
Each run's T2* map was resampled, within the voxels of the brain mask where the fit succeeded,
to {where}, with linear interpolation, and the maps were averaged across the runs that were
valid in each voxel{weighted} (voxels valid in fewer than half of the runs were excluded).
The combined T2* map was resampled back to the BOLD reference of each run,
where it replaced the run's own T2* in the voxels it covered.
"""
