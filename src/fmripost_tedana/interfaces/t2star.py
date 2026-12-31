"""Interfaces to combine T2* maps across runs (``--combine-t2star``)."""

from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    InputMultiObject,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)
from nipype.utils.filemanip import fname_presuffix


def _save_like(data, reference, in_file, suffix, newpath, dtype='float32'):
    import nibabel as nb
    import numpy as np

    img = nb.Nifti1Image(
        np.asarray(data, dtype=dtype).reshape(reference.shape[:3]),
        reference.affine,
        reference.header,
    )
    img.set_data_dtype(dtype)
    out_file = fname_presuffix(in_file, suffix=suffix, newpath=newpath)
    img.to_filename(out_file)
    return out_file


def _check_grid(path, img, reference_path, reference):
    """Raise an error if an image is not on the grid (shape and affine) of a reference.

    The affines may differ by rounding errors (up to 0.001 mm).
    """
    import numpy as np

    same_shape = img.shape[:3] == reference.shape[:3]
    if not same_shape or not np.allclose(img.affine, reference.affine, atol=1e-3):
        raise ValueError(f'{path} is not on the grid of {reference_path}.')


def _load_t2star(t2star_file, mask_file):
    """Load a T2* map in seconds, with zeros where it is not finite, and its brain mask.

    tedana tells whether a map is in seconds or milliseconds from its median. Only the
    voxels of the brain mask are used here, as the values outside of it are arbitrary.
    """
    import nibabel as nb
    import numpy as np
    from tedana.utils import check_t2s_values

    img = nb.load(t2star_file)
    mask_img = nb.load(mask_file)
    _check_grid(mask_file, mask_img, t2star_file, img)

    t2star = np.nan_to_num(img.get_fdata(), posinf=0, neginf=0)
    mask = (np.asanyarray(mask_img.dataobj) > 0).reshape(t2star.shape)
    in_brain = t2star[mask]
    if not np.array_equal(check_t2s_values(in_brain), in_brain):
        t2star = t2star / 1000

    return img, t2star, mask


def _load_runs(t2star_maps, weight_files):
    """Load the runs' T2* maps and weights in the T2* space, as (voxels, runs) arrays.

    Returns the first map's image too, whose grid the outputs are written on.
    """
    import nibabel as nb
    import numpy as np

    if len(t2star_maps) != len(weight_files):
        raise ValueError('Each T2* map needs one weight map.')

    images = [nb.load(path) for path in t2star_maps]
    reference = images[0]
    for path, img in zip(t2star_maps, images, strict=True):
        _check_grid(path, img, t2star_maps[0], reference)

    maps = np.stack([img.get_fdata().ravel() for img in images], axis=1)
    weights = np.stack([nb.load(path).get_fdata().ravel() for path in weight_files], axis=1)
    return reference, maps, weights


class _MaskT2StarMapInputSpec(BaseInterfaceInputSpec):
    t2star_map = File(exists=True, mandatory=True, desc="A run's T2* map")
    mask = File(exists=True, mandatory=True, desc='Brain mask, on the grid of the map')


class _MaskT2StarMapOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='The T2* map, in seconds, zero where it is not valid')
    out_weight = File(exists=True, desc='The valid voxels, as floats, to be resampled as the map')


class MaskT2StarMap(SimpleInterface):
    """Zero a T2* map outside the brain and where the fit failed, before it is resampled.

    The masked map and its mask are resampled with the same interpolation, so dividing
    one by the other averages only the T2* of valid voxels
    (see :func:`~fmripost_tedana.utils.t2star.valid_t2star`).
    """

    input_spec = _MaskT2StarMapInputSpec
    output_spec = _MaskT2StarMapOutputSpec

    def _run_interface(self, runtime):
        import numpy as np

        from fmripost_tedana.utils.t2star import valid_t2star

        img, t2star, mask = _load_t2star(self.inputs.t2star_map, self.inputs.mask)
        valid = valid_t2star(t2star) & mask
        outputs = (
            ('out_file', np.where(valid, t2star, 0), '_masked'),
            ('out_weight', valid, '_weight'),
        )
        for output, data, suffix in outputs:
            self._results[output] = _save_like(
                data,
                img,
                self.inputs.t2star_map,
                suffix,
                runtime.cwd,
            )

        return runtime


class _RunMapsInputSpec(BaseInterfaceInputSpec):
    t2star_maps = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='Masked T2* maps of the runs, resampled to the T2* space',
    )
    weights = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='Valid voxels of the T2* maps, resampled as the maps',
    )


class _CombineT2StarMapsInputSpec(_RunMapsInputSpec):
    method = traits.Enum('mean', 'weighted-mean', mandatory=True, desc='How to combine the maps')
    n_volumes = traits.List(
        traits.Int,
        desc='Number of volumes T2* was fit to in each run (needed by weighted-mean)',
    )


class _CombineT2StarMapsOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Combined T2* map, zero outside its mask')
    out_weight = File(exists=True, desc='Mask of the combined map, as floats')
    out_mask = File(exists=True, desc='Mask of the combined map')
    metadata = traits.Dict(desc='Metadata of the combined map')


class CombineT2StarMaps(SimpleInterface):
    """Combine the T2* maps of several runs (see :func:`~.utils.t2star.combine_t2star_maps`)."""

    input_spec = _CombineT2StarMapsInputSpec
    output_spec = _CombineT2StarMapsOutputSpec

    def _run_interface(self, runtime):
        from fmripost_tedana.utils.t2star import combine_t2star_maps

        reference, maps, weights = _load_runs(self.inputs.t2star_maps, self.inputs.weights)
        combined, mask, metadata = combine_t2star_maps(
            maps,
            weights,
            self.inputs.method,
            n_volumes=self.inputs.n_volumes if isdefined(self.inputs.n_volumes) else None,
        )
        metadata['Units'] = 's'
        outputs = (
            ('out_file', combined, '_combined', 'float32'),
            ('out_weight', mask, '_combinedweight', 'float32'),
            ('out_mask', mask, '_combinedmask', 'uint8'),
        )
        for output, data, suffix, dtype in outputs:
            self._results[output] = _save_like(
                data,
                reference,
                self.inputs.t2star_maps[0],
                suffix,
                runtime.cwd,
                dtype=dtype,
            )

        self._results['metadata'] = metadata
        return runtime


class _FillT2StarMapInputSpec(BaseInterfaceInputSpec):
    combined = File(
        exists=True,
        mandatory=True,
        desc="Combined T2* map, resampled to the run's BOLD reference",
    )
    weight = File(exists=True, mandatory=True, desc='Mask of the combined map, resampled as it')
    run_t2star = File(exists=True, mandatory=True, desc="The run's own T2* map")
    mask = File(exists=True, mandatory=True, desc="The run's brain mask, on the grid of its map")


class _FillT2StarMapOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='The T2* map to give to tedana, in seconds')


class FillT2StarMap(SimpleInterface):
    """Use the combined T2* where it is defined, and the run's own elsewhere.

    The output is written on the grid of the run's T2* map, which is the grid of the
    echoes tedana denoises.
    """

    input_spec = _FillT2StarMapInputSpec
    output_spec = _FillT2StarMapOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb

        from fmripost_tedana.utils.t2star import fill_t2star_map

        run_img, run_t2star, _ = _load_t2star(self.inputs.run_t2star, self.inputs.mask)
        images = []
        for path in (self.inputs.combined, self.inputs.weight):
            images.append(nb.load(path))
            _check_grid(path, images[-1], self.inputs.run_t2star, run_img)

        t2star, _ = fill_t2star_map(
            *(img.get_fdata().ravel() for img in images),
            run_t2star.ravel(),
        )
        self._results['out_file'] = _save_like(
            t2star,
            run_img,
            self.inputs.run_t2star,
            '_combined',
            runtime.cwd,
        )
        return runtime


class _T2StarSpreadOutputSpec(TraitedSpec):
    out_spread = File(exists=True, desc="Standard deviation of the runs' T2*, in ms")
    out_spread_mask = File(exists=True, desc='Voxels valid in at least two runs')
    out_coverage = File(exists=True, desc='Number of runs valid in each voxel')
    out_coverage_mask = File(exists=True, desc='Voxels valid in at least one run')


class T2StarSpread(SimpleInterface):
    """Map how much the runs' T2* varies, and how many runs are valid, in each voxel.

    See :func:`~fmripost_tedana.utils.t2star.t2star_spread`.
    """

    input_spec = _RunMapsInputSpec
    output_spec = _T2StarSpreadOutputSpec

    def _run_interface(self, runtime):
        import numpy as np

        from fmripost_tedana.utils.t2star import t2star_spread

        reference, maps, weights = _load_runs(self.inputs.t2star_maps, self.inputs.weights)
        spread, coverage = t2star_spread(maps, weights)
        outputs = (
            ('out_spread', 1000 * np.nan_to_num(spread), '_spread', 'float32'),
            ('out_spread_mask', coverage >= 2, '_spreadmask', 'uint8'),
            ('out_coverage', coverage, '_coverage', 'float32'),
            ('out_coverage_mask', coverage >= 1, '_coveragemask', 'uint8'),
        )
        for output, data, suffix, dtype in outputs:
            self._results[output] = _save_like(
                data,
                reference,
                self.inputs.t2star_maps[0],
                suffix,
                runtime.cwd,
                dtype=dtype,
            )

        return runtime


class _T2StarSimilarityInputSpecRPT(_RunMapsInputSpec):
    run_labels = traits.List(
        traits.Str,
        mandatory=True,
        desc='Label of each run, in the order of the T2* maps',
    )
    out_report = File('t2star_similarity.svg', usedefault=True, desc='Reportlet file name')


class _T2StarSimilarityOutputSpecRPT(TraitedSpec):
    out_report = File(exists=True, desc='The reportlet')


class T2StarSimilarityRPT(SimpleInterface):
    """Plot how similar the T2* maps of each pair of runs are, in the T2* space.

    Left, the spatial correlation of T2* in the voxels valid in both runs; right,
    the median absolute difference, in milliseconds (see
    :func:`~fmripost_tedana.utils.t2star.t2star_agreement`).
    """

    input_spec = _T2StarSimilarityInputSpecRPT
    output_spec = _T2StarSimilarityOutputSpecRPT

    def _run_interface(self, runtime):
        import os

        from matplotlib import style
        from matplotlib.figure import Figure

        from fmripost_tedana.utils.t2star import t2star_agreement

        labels = self.inputs.run_labels
        if len(labels) != len(self.inputs.t2star_maps):
            raise ValueError('Each T2* map needs one run label.')

        _, maps, weights = _load_runs(self.inputs.t2star_maps, self.inputs.weights)
        agreement = t2star_agreement(maps, weights)

        out_file = os.path.join(runtime.cwd, self.inputs.out_report)
        size = min(4 + 0.5 * len(labels), 9)
        # Other reportlets change matplotlib's style in the worker process
        with style.context('default'):
            fig = Figure(figsize=(2 * size + 1, size), layout='constrained')
            _plot_agreement(fig, agreement, labels)
            fig.savefig(out_file)

        self._results['out_report'] = out_file
        return runtime


def _plot_agreement(fig, agreement, labels):
    """Draw the correlation and difference matrices of the runs' T2* maps."""
    import numpy as np

    difference = 1000 * agreement['difference']
    max_difference = 0.0
    if np.isfinite(difference).any():
        max_difference = float(np.nanmax(difference))

    panels = (
        (agreement['correlation'], 'Spatial correlation', 'RdBu_r', -1.0, 1.0),
        (difference, 'Median absolute difference (ms)', 'viridis', 0.0, max_difference),
    )
    n_runs = len(labels)
    for ax, (values, title, cmap, vmin, vmax) in zip(fig.subplots(1, 2), panels, strict=True):
        image = ax.imshow(
            np.ma.masked_invalid(values),
            cmap=cmap,
            vmin=vmin,
            vmax=max(vmax, vmin + 1e-3),
        )
        fig.colorbar(image, ax=ax, shrink=0.8)
        ax.set_title(title)
        ax.set_xticks(range(n_runs), labels, rotation=45, ha='right')
        ax.set_yticks(range(n_runs), labels)

        # Print the values in the cells, while they fit
        if n_runs > 12:
            continue

        for (row, column), value in np.ndenumerate(values):
            if not np.isfinite(value):
                continue

            # Light text on dark cells
            red, green, blue, _ = image.cmap(image.norm(value))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            ax.text(
                column,
                row,
                f'{value:.2f}',
                ha='center',
                va='center',
                fontsize=8,
                color='white' if luminance < 0.5 else 'black',
            )


class _MapRPTInputSpec(BaseInterfaceInputSpec):
    in_file = File(exists=True, mandatory=True, desc='Map to plot, which is not negative')
    mask = File(exists=True, mandatory=True, desc='Voxels to plot')
    underlay = File(exists=True, mandatory=True, desc='Image to plot the map over')
    out_report = File('map.svg', usedefault=True, desc='Reportlet file name')


class _MapRPTOutputSpec(TraitedSpec):
    out_report = File(exists=True, desc='The reportlet')


class MapRPT(SimpleInterface):
    """Plot a map over an image, in slices along each axis.

    The color scale ends at the 99th percentile of the map, so that a few extreme voxels
    do not wash out the rest.
    """

    input_spec = _MapRPTInputSpec
    output_spec = _MapRPTOutputSpec

    def _run_interface(self, runtime):
        import os
        from uuid import uuid4

        import nibabel as nb
        import numpy as np
        from nilearn import plotting
        from nireports._vendored.svgutils.transform import fromstring
        from nireports.reportlets.utils import compose_view, cuts_from_bbox, extract_svg

        img = nb.load(self.inputs.in_file)
        mask_img = nb.load(self.inputs.mask)
        mask = np.asanyarray(mask_img.dataobj) > 0
        data = np.where(mask, img.get_fdata(), 0)
        overlay_img = nb.Nifti1Image(data.astype('float32'), img.affine)
        vmax = float(np.percentile(data[mask], 99)) if mask.any() else 0.0

        # Without any voxel to plot, only show the underlay
        if not mask.any():
            mask_img = nb.Nifti1Image(np.ones(mask.shape, dtype='uint8'), img.affine)

        cuts = cuts_from_bbox(mask_img, cuts=7)
        views = []
        for mode in ('z', 'x', 'y'):
            display = plotting.plot_stat_map(
                overlay_img,
                bg_img=self.inputs.underlay,
                display_mode=mode,
                cut_coords=cuts[mode],
                cmap='viridis',
                symmetric_cbar=False,
                vmin=0,
                vmax=vmax if vmax > 0 else 1.0,
                # The default interpolation spreads small values around the mask
                resampling_interpolation='nearest',
            )
            svg = extract_svg(display, compress=False)
            display.close()
            views.append(fromstring(svg.replace('figure_1', f'{mode}-{uuid4()}', 1)))

        out_file = os.path.join(runtime.cwd, self.inputs.out_report)
        compose_view(bg_svgs=views, fg_svgs=None, out_file=out_file)
        self._results['out_report'] = out_file
        return runtime
