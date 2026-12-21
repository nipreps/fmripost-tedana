"""Tests for fmripost_tedana.interfaces.tedana."""

from pathlib import Path

import pandas as pd

from fmripost_tedana.interfaces.tedana import TedanaSummary


def test_tedana_summary(tmp_path):
    metrics = tmp_path / 'desc-tedana_metrics.tsv'
    pd.DataFrame(
        {
            'Component': ['ICA_00', 'ICA_01', 'ICA_02'],
            'classification': ['accepted', 'rejected', 'accepted'],
            'variance explained': [30.0, 12.5, 20.0],
        },
    ).to_csv(metrics, sep='\t', index=False)

    summary = TedanaSummary(metrics=str(metrics), echo_times=[0.0118, 0.0284], dummy_scans=3)
    result = summary.run(cwd=tmp_path)
    report = open(result.outputs.out_report).read()

    assert 'Echo times: 11.8, 28.4 ms' in report
    assert 'Non-steady-state volumes removed: 3' in report
    assert 'ICA components: 3' in report
    assert 'Accepted: 2 components, 50.0% of the variance' in report
    assert 'Rejected: 1 component, 12.5% of the variance' in report


def test_tedana_outputs(tmp_path, monkeypatch):
    """Tedana finds its outputs through tedana's registry and limits tedana's threads."""
    import json

    import tedana.workflows
    from threadpoolctl import threadpool_info

    from fmripost_tedana.interfaces.tedana import TEDANA_OUTPUTS, Tedana

    echo_files = []
    for echo in (1, 2, 3):
        echo_file = tmp_path / f'echo-{echo}_bold.nii.gz'
        echo_file.touch()
        echo_files.append(str(echo_file))

    calls = []

    def fake_tedana_workflow(**kwargs):
        calls.append({**kwargs, 'threads': [pool['num_threads'] for pool in threadpool_info()]})
        out_dir = kwargs['out_dir']
        (tmp_path / 'tedana').mkdir(exist_ok=True)
        registry = {}
        for description in TEDANA_OUTPUTS.values():
            fname = description.replace(' ', '_') + '.out'
            (tmp_path / 'tedana' / fname).touch()
            registry[description] = fname

        (tmp_path / 'tedana' / 'desc-tedana_registry.json').write_text(json.dumps(registry))
        for fname in ('tedana_report.html', 'report.txt', 'references.bib'):
            (tmp_path / 'tedana' / fname).touch()

        (tmp_path / 'tedana' / 'figures').mkdir()
        # tedana makes some figures only with some options (e.g., no S0 map here)
        for name in ('carpet_optcom', 'adaptive_mask', 't2star_brain', 'comp_000'):
            (tmp_path / 'tedana' / 'figures' / f'{name}.svg').touch()

        assert out_dir == str(tmp_path / 'tedana')

    monkeypatch.setattr(tedana.workflows, 'tedana_workflow', fake_tedana_workflow)

    result = Tedana(
        in_files=echo_files,
        echo_times=[0.015, 0.03, 0.045],
        dummy_scans=2,
        tedpca=0.95,
        n_threads=1,
    ).run(cwd=tmp_path)

    (call,) = calls
    assert call['data'] == echo_files
    assert call['tes'] == [0.015, 0.03, 0.045]
    assert call['dummy_scans'] == 2
    assert call['tedpca'] == 0.95
    assert call['mask'] is None
    # Options left to tedana's defaults
    assert call['masktype'] == ['dropout']
    assert call['interpolate_failing_voxels'] is False
    assert call['n_independent_echos'] is None
    assert call['external_regressors'] is None
    assert call['ica_method'] == 'fastica'
    assert call['n_robust_runs'] == 30
    assert call['backend'] == 'cpu'
    assert all(threads == 1 for threads in call['threads'])
    assert result.outputs.denoised == str(tmp_path / 'tedana' / 'denoised_ts_img.out')
    assert result.outputs.report_txt == str(tmp_path / 'tedana' / 'report.txt')
    assert result.outputs.references == str(tmp_path / 'tedana' / 'references.bib')
    # The figures of the visual report that tedana made, in the order of TEDANA_FIGURES
    # (its carpet plots are replaced by fMRIPrep's)
    assert result.outputs.figure_descs == ['adaptiveMask', 't2starMap']
    assert result.outputs.figures == [
        str(tmp_path / 'tedana' / 'figures' / f'{name}.svg')
        for name in ('adaptive_mask', 't2star_brain')
    ]


def test_tedana_options_passed(tmp_path, monkeypatch):
    """Tedana passes its options on to tedana's workflow."""
    import tedana.workflows

    from fmripost_tedana.interfaces.tedana import Tedana

    echo_file = tmp_path / 'echo-1_bold.nii.gz'
    echo_file.touch()
    confounds = tmp_path / 'desc-confounds_timeseries.tsv'
    confounds.write_text('trans_x\n0\n')

    calls = []
    monkeypatch.setattr(tedana.workflows, 'tedana_workflow', lambda **kw: calls.append(kw))
    Tedana(
        in_files=[str(echo_file)],
        echo_times=[0.015],
        masktype=['dropout', 'decay'],
        fittype='curvefit',
        interpolate_failing_voxels=True,
        n_independent_echos=2,
        external_regressors=str(confounds),
        ica_method='robustica',
        n_robust_runs=50,
        backend='auto',
    )._run_tedana(str(tmp_path / 'tedana'))

    (call,) = calls
    assert call['masktype'] == ['dropout', 'decay']
    assert call['interpolate_failing_voxels'] is True
    assert call['n_independent_echos'] == 2
    assert call['external_regressors'] == str(confounds)
    assert call['ica_method'] == 'robustica'
    assert call['n_robust_runs'] == 50
    assert call['backend'] == 'auto'


def test_tedana_given_t2star(tmp_path, monkeypatch):
    """Given a T2* map, tedana estimates no S0, and its T2* output is the given map."""
    import json

    import tedana.workflows

    from fmripost_tedana.interfaces.tedana import TEDANA_OUTPUTS, Tedana

    echo_file = tmp_path / 'echo-1_bold.nii.gz'
    echo_file.touch()
    t2star = tmp_path / 'space-boldref_T2starmap.nii.gz'
    t2star.touch()

    def fake_tedana_workflow(**kwargs):
        assert kwargs['t2smap'] == str(t2star)
        out_dir = tmp_path / 'tedana'
        out_dir.mkdir(exist_ok=True)
        registry = {}
        for description in TEDANA_OUTPUTS.values():
            if description in ('t2star img', 's0 img'):
                continue

            fname = description.replace(' ', '_') + '.out'
            (out_dir / fname).touch()
            registry[description] = fname

        (out_dir / 'desc-tedana_registry.json').write_text(json.dumps(registry))
        for fname in ('tedana_report.html', 'report.txt', 'references.bib'):
            (out_dir / fname).touch()

    monkeypatch.setattr(tedana.workflows, 'tedana_workflow', fake_tedana_workflow)
    result = Tedana(
        in_files=[str(echo_file)],
        echo_times=[0.015],
        t2smap=str(t2star),
    ).run(cwd=tmp_path)
    assert result.outputs.t2star == str(t2star)
    assert not result.outputs.s0


def test_tree_uses_external_regressors():
    """Trees with an external_regressor_config use external regressors."""
    from pathlib import Path

    from tedana.utils import get_resource_path

    from fmripost_tedana.workflows.tedana import tree_uses_external_regressors

    assert not tree_uses_external_regressors('meica')
    tree = Path(
        get_resource_path(),
        'decision_trees',
        'demo_external_regressors_single_model.json',
    )
    assert tree_uses_external_regressors(str(tree))


def test_tedana_summary_links_report(tmp_path):
    from fmripost_tedana.interfaces.tedana import TedanaSummary

    metrics = tmp_path / 'desc-tedana_metrics.tsv'
    pd.DataFrame(
        {
            'Component': ['ICA_00'],
            'classification': ['accepted'],
            'variance explained': [30.0],
        },
    ).to_csv(metrics, sep='\t', index=False)

    result = TedanaSummary(
        metrics=str(metrics),
        echo_times=[0.0118, 0.0284],
        report_link='sub-01/figures/sub-01_task-rest_tedana/tedana_report.html',
    ).run(cwd=tmp_path)
    report = open(result.outputs.out_report).read()

    assert '<a href="sub-01/figures/sub-01_task-rest_tedana/tedana_report.html"' in report


def test_tedana_methods(tmp_path):
    """tedana's methods are shown with their citations formatted, and HTML escaped."""
    from fmripost_tedana.interfaces.tedana import TedanaMethods

    report_txt = tmp_path / 'report.txt'
    report_txt.write_text(
        'TE-dependence analysis was performed \\citep{kundu2012,dupre2021}.\n\n'
        'Components with p < 0.05 were kept.',
    )
    references = tmp_path / 'references.bib'
    references.write_text(
        '@article{kundu2012,\n'
        '  author = {Kundu, Prantik and Inati, Souheil J},\n'
        '  title = {Differentiating BOLD and non-BOLD signals},\n'
        '  journal = {Neuroimage},\n'
        '  year = {2012}\n'
        '}\n'
        '@article{dupre2021,\n'
        '  author = {DuPre, Elizabeth and Salo, Taylor},\n'
        '  title = {TE-dependent analysis of multi-echo fMRI with tedana},\n'
        '  journal = {Journal of Open Source Software},\n'
        '  year = {2021}\n'
        '}\n',
    )

    result = TedanaMethods(
        report_txt=str(report_txt),
        references=str(references),
    ).run(cwd=tmp_path)
    report = open(result.outputs.out_report).read()

    assert '(Kundu et al. 2012, DuPre et al. 2021)' in report
    assert 'citep' not in report
    assert '<p>Components with p &lt; 0.05 were kept.</p>' in report
    assert 'Differentiating bold and non-bold signals' in report


def test_copy_tedana_report(tmp_path):
    """tedana's report is copied with its figures, next to the run's reportlets."""
    from fmripost_tedana.interfaces.tedana import CopyTedanaReport

    out_dir = tmp_path / 'tedana'
    (out_dir / 'figures').mkdir(parents=True)
    for fname in ('tedana_report.html', 'report.txt', 'references.bib', 'desc-optcom_bold.nii.gz'):
        (out_dir / fname).write_text(fname)

    (out_dir / 'figures' / 'comp_000.png').write_text('png')
    output_dir = tmp_path / 'out'
    output_dir.mkdir()

    result = CopyTedanaReport(
        out_dir=str(out_dir),
        output_dir=str(output_dir),
        source_file='/data/sub-01_ses-1_task-rest_run-1_part-mag_bold.nii.gz',
    ).run(cwd=tmp_path)

    report_dir = (
        output_dir
        / 'sub-01'
        / 'ses-1'
        / 'figures'
        / 'sub-01_ses-1_task-rest_run-1_part-mag_tedana'
    )
    assert result.outputs.report_dir == str(report_dir)
    assert result.outputs.report_link == (
        'sub-01/ses-1/figures/sub-01_ses-1_task-rest_run-1_part-mag_tedana/tedana_report.html'
    )
    assert sorted(p.relative_to(report_dir).as_posix() for p in report_dir.rglob('*')) == [
        'figures',
        'figures/comp_000.png',
        'references.bib',
        'report.txt',
        'tedana_report.html',
    ]


def test_tedana_denoise(tmp_path):
    """Denoising drops the non-steady-state volumes, and stays within the mask."""
    import nibabel as nb
    import numpy as np
    import pandas as pd

    from fmripost_tedana.interfaces.tedana import TedanaDenoise, denoise_timeseries

    rng = np.random.default_rng(0)
    n_vols, skip_vols = 40, 2
    mixing = rng.standard_normal((n_vols, 3))
    data = rng.standard_normal((2, 2, 2, n_vols + skip_vols)) + 100
    mask = np.ones((2, 2, 2), dtype=np.uint8)
    mask[0, 0, 0] = 0
    nb.Nifti1Image(data, np.eye(4)).to_filename(tmp_path / 'bold.nii.gz')
    nb.Nifti1Image(mask, np.eye(4)).to_filename(tmp_path / 'mask.nii.gz')
    columns = ['ICA_00', 'ICA_01', 'ICA_02']
    pd.DataFrame(mixing, columns=columns).to_csv(tmp_path / 'mixing.tsv', sep='\t', index=False)
    # The metrics are not in the order of the mixing matrix
    pd.DataFrame(
        {'Component': columns[::-1], 'classification': ['rejected', 'accepted', 'rejected']},
    ).to_csv(tmp_path / 'metrics.tsv', sep='\t', index=False)

    result = TedanaDenoise(
        method='aggr',
        bold_file=str(tmp_path / 'bold.nii.gz'),
        mask_file=str(tmp_path / 'mask.nii.gz'),
        mixing=str(tmp_path / 'mixing.tsv'),
        metrics=str(tmp_path / 'metrics.tsv'),
        skip_vols=skip_vols,
    ).run(cwd=tmp_path)

    denoised = nb.load(result.outputs.denoised_file).get_fdata()
    assert denoised.shape == (2, 2, 2, n_vols)
    assert np.all(denoised[0, 0, 0] == 0)
    expected = denoise_timeseries(
        data[mask > 0][:, skip_vols:].T,
        mixing,
        rejected=np.array([True, False, True]),
        accepted=np.array([False, True, False]),
        method='aggr',
    ).T
    assert np.allclose(denoised[mask > 0], expected, atol=1e-4)


def test_tedana_denoise_cifti(tmp_path):
    """A CIFTI dense time series is denoised at every grayordinate, as a NIfTI series."""
    import nibabel as nb
    import numpy as np
    import pandas as pd
    import pytest

    from fmripost_tedana.interfaces.tedana import TedanaDenoise
    from fmripost_tedana.utils.cifti import is_cifti

    rng = np.random.default_rng(0)
    n_vols, skip_vols, tr = 30, 2, 2.0
    mixing = rng.standard_normal((n_vols, 3))
    columns = ['ICA_00', 'ICA_01', 'ICA_02']
    pd.DataFrame(mixing, columns=columns).to_csv(tmp_path / 'mixing.tsv', sep='\t', index=False)
    pd.DataFrame(
        {'Component': columns, 'classification': ['rejected', 'accepted', 'rejected']},
    ).to_csv(tmp_path / 'metrics.tsv', sep='\t', index=False)

    # 10 vertices of each cortex and 8 voxels: the voxels are also a NIfTI series
    volume_mask = np.zeros((2, 2, 3), bool)
    volume_mask[:, :, :2] = True
    brain_models = (
        nb.cifti2.BrainModelAxis.from_mask(np.ones(10, bool), name='cortex_left')
        + nb.cifti2.BrainModelAxis.from_mask(np.ones(10, bool), name='cortex_right')
        + nb.cifti2.BrainModelAxis.from_mask(volume_mask, affine=np.eye(4), name='thalamus_left')
    )
    data = (rng.standard_normal((n_vols + skip_vols, 28)) + 100).astype(np.float32)
    series = nb.cifti2.SeriesAxis(start=0, step=tr, size=data.shape[0], unit='SECOND')
    cifti = nb.Cifti2Image(data, header=(series, brain_models))
    cifti.nifti_header.set_intent('ConnDenseSeries')
    cifti.to_filename(tmp_path / 'bold.dtseries.nii')

    volume = np.zeros((*volume_mask.shape, data.shape[0]), np.float32)
    volume[volume_mask] = data[:, 20:].T
    nb.Nifti1Image(volume, np.eye(4)).to_filename(tmp_path / 'bold.nii.gz')
    nb.Nifti1Image(volume_mask.astype(np.uint8), np.eye(4)).to_filename(tmp_path / 'mask.nii.gz')

    inputs = {
        'method': 'nonaggr',
        'mixing': str(tmp_path / 'mixing.tsv'),
        'metrics': str(tmp_path / 'metrics.tsv'),
        'skip_vols': skip_vols,
    }
    denoised = nb.load(
        TedanaDenoise(bold_file=str(tmp_path / 'bold.dtseries.nii'), **inputs)
        .run(cwd=tmp_path)
        .outputs.denoised_file
    )
    assert is_cifti(denoised)
    assert denoised.shape == (n_vols, 28)
    assert denoised.header.get_axis(1) == brain_models
    # The timing of the series starts after the non-steady-state volumes
    assert denoised.header.get_axis(0).start == skip_vols * tr

    (tmp_path / 'nifti').mkdir()
    nifti = nb.load(
        TedanaDenoise(
            bold_file=str(tmp_path / 'bold.nii.gz'),
            mask_file=str(tmp_path / 'mask.nii.gz'),
            **inputs,
        )
        .run(cwd=tmp_path / 'nifti')
        .outputs.denoised_file
    )
    assert np.allclose(
        denoised.get_fdata()[:, 20:],
        nifti.get_fdata()[volume_mask].T,
        atol=1e-4,
    )

    # A NIfTI series needs a mask
    with pytest.raises(ValueError, match='needs a mask'):
        TedanaDenoise(bold_file=str(tmp_path / 'bold.nii.gz'), **inputs).run(cwd=tmp_path)


def test_tedana_denoise_gifti(tmp_path):
    """The GIFTI series of a hemisphere is denoised at every vertex, as a NIfTI series."""
    import nibabel as nb
    import numpy as np
    import pandas as pd

    from fmripost_tedana.interfaces.tedana import TedanaDenoise

    rng = np.random.default_rng(0)
    n_vols, skip_vols, n_vertices = 30, 2, 8
    mixing = rng.standard_normal((n_vols, 3))
    columns = ['ICA_00', 'ICA_01', 'ICA_02']
    pd.DataFrame(mixing, columns=columns).to_csv(tmp_path / 'mixing.tsv', sep='\t', index=False)
    pd.DataFrame(
        {'Component': columns, 'classification': ['rejected', 'accepted', 'rejected']},
    ).to_csv(tmp_path / 'metrics.tsv', sep='\t', index=False)

    # One data array per volume, each with its own metadata
    data = (rng.standard_normal((n_vols + skip_vols, n_vertices)) + 100).astype(np.float32)
    darrays = [
        nb.gifti.GiftiDataArray(
            row,
            intent='NIFTI_INTENT_TIME_SERIES',
            datatype='NIFTI_TYPE_FLOAT32',
            meta=nb.gifti.GiftiMetaData({'volume': str(volume)}),
        )
        for volume, row in enumerate(data)
    ]
    meta = nb.gifti.GiftiMetaData({'AnatomicalStructurePrimary': 'CortexLeft'})
    nb.GiftiImage(meta=meta, darrays=darrays).to_filename(tmp_path / 'bold.func.gii')

    mask = np.ones((2, 2, 2), np.uint8)
    nb.Nifti1Image(data.T.reshape(2, 2, 2, -1), np.eye(4)).to_filename(tmp_path / 'bold.nii.gz')
    nb.Nifti1Image(mask, np.eye(4)).to_filename(tmp_path / 'mask.nii.gz')

    inputs = {
        'method': 'orthaggr',
        'mixing': str(tmp_path / 'mixing.tsv'),
        'metrics': str(tmp_path / 'metrics.tsv'),
        'skip_vols': skip_vols,
    }
    out_file = (
        TedanaDenoise(bold_file=str(tmp_path / 'bold.func.gii'), **inputs)
        .run(cwd=tmp_path)
        .outputs.denoised_file
    )
    assert out_file.endswith('orthaggrDenoised_bold.func.gii')
    denoised = nb.load(out_file)
    assert len(denoised.darrays) == n_vols
    assert denoised.meta['AnatomicalStructurePrimary'] == 'CortexLeft'
    # The data arrays keep the metadata of the volumes they come from
    assert denoised.darrays[0].meta['volume'] == str(skip_vols)

    (tmp_path / 'nifti').mkdir()
    nifti = nb.load(
        TedanaDenoise(
            bold_file=str(tmp_path / 'bold.nii.gz'),
            mask_file=str(tmp_path / 'mask.nii.gz'),
            **inputs,
        )
        .run(cwd=tmp_path / 'nifti')
        .outputs.denoised_file
    )
    assert np.allclose(
        np.vstack([darray.data for darray in denoised.darrays]),
        nifti.get_fdata().reshape(n_vertices, -1).T,
        atol=1e-4,
    )


def test_tedana_denoise_volume_mismatch(tmp_path):
    import nibabel as nb
    import numpy as np
    import pandas as pd
    import pytest

    from fmripost_tedana.interfaces.tedana import TedanaDenoise

    nb.Nifti1Image(np.ones((2, 2, 2, 5)), np.eye(4)).to_filename(tmp_path / 'bold.nii.gz')
    nb.Nifti1Image(np.ones((2, 2, 2), dtype=np.uint8), np.eye(4)).to_filename(
        tmp_path / 'mask.nii.gz',
    )
    pd.DataFrame({'ICA_00': np.arange(4.0)}).to_csv(tmp_path / 'mixing.tsv', sep='\t', index=False)
    pd.DataFrame({'Component': ['ICA_00'], 'classification': ['rejected']}).to_csv(
        tmp_path / 'metrics.tsv',
        sep='\t',
        index=False,
    )
    with pytest.raises(ValueError, match='5 volumes after the 0 non-steady-state'):
        TedanaDenoise(
            method='nonaggr',
            bold_file=str(tmp_path / 'bold.nii.gz'),
            mask_file=str(tmp_path / 'mask.nii.gz'),
            mixing=str(tmp_path / 'mixing.tsv'),
            metrics=str(tmp_path / 'metrics.tsv'),
        ).run(cwd=tmp_path)


def test_denoise_timeseries_matches_tedana():
    """nonaggr is tedana's denoising, and orthaggr tedana's with --tedort."""
    import numpy as np
    import pandas as pd
    from tedana.io import denoise_ts

    from fmripost_tedana.interfaces.tedana import denoise_timeseries

    rng = np.random.default_rng(1)
    n_vols, n_voxels = 60, 50
    mixing = rng.standard_normal((n_vols, 4))
    mixing[:, 3] += mixing[:, 0]  # a rejected component that shares variance
    data = 100 + rng.standard_normal((n_voxels, 4)) @ mixing.T
    data += 0.1 * rng.standard_normal(data.shape)
    classification = ['accepted', 'accepted', 'rejected', 'rejected']
    component_table = pd.DataFrame({'classification': classification})
    accepted = np.array([c == 'accepted' for c in classification])
    rejected = ~accepted
    mask = np.ones(n_voxels, dtype=bool)

    expected = denoise_ts(data, mixing, mask, component_table)[0]
    denoised = denoise_timeseries(
        data.T,
        mixing,
        rejected=rejected,
        accepted=accepted,
        method='nonaggr',
    )
    assert np.allclose(denoised.T, expected)

    # tedana --tedort orthogonalizes the rejected components, then denoises as usual
    orthogonalized = mixing.copy()
    betas = np.linalg.lstsq(mixing[:, accepted], mixing[:, rejected], rcond=None)[0]
    orthogonalized[:, rejected] -= mixing[:, accepted] @ betas
    expected = denoise_ts(data, orthogonalized, mask, component_table)[0]
    denoised = denoise_timeseries(
        data.T,
        mixing,
        rejected=rejected,
        accepted=accepted,
        method='orthaggr',
    )
    assert np.allclose(denoised.T, expected)

    # aggr removes more of the signal of the accepted component the rejected one shares
    aggr = denoise_timeseries(data.T, mixing, rejected=rejected, accepted=accepted, method='aggr')
    nonaggr = denoise_timeseries(
        data.T,
        mixing,
        rejected=rejected,
        accepted=accepted,
        method='nonaggr',
    )
    centered = mixing[:, 0] - mixing[:, 0].mean()
    assert (
        np.abs(centered @ (aggr - aggr.mean(0))).sum()
        < np.abs(centered @ (nonaggr - nonaggr.mean(0))).sum()
    )


def test_tedana_component_reportlets(tmp_path):
    """tedana's components are plotted as fMRIPost-AROMA's, and their kappa and rho."""
    import nibabel as nb
    import numpy as np
    import pandas as pd

    from fmripost_tedana.interfaces.tedana import KappaRhoRPT, TedanaComponentsRPT

    rng = np.random.default_rng(0)
    affine = np.diag([3.0, 3.0, 3.0, 1.0])
    bold = nb.Nifti1Image(rng.standard_normal((6, 6, 6, 20)).astype(np.float32), affine)
    bold.header.set_zooms((3.0, 3.0, 3.0, 2.0))
    bold.to_filename(tmp_path / 'optcom.nii.gz')
    nb.Nifti1Image(rng.standard_normal((6, 6, 6, 3)).astype(np.float32), affine).to_filename(
        tmp_path / 'zmaps.nii.gz',
    )
    nb.Nifti1Image(np.ones((6, 6, 6), dtype=np.uint8), affine).to_filename(
        tmp_path / 'mask.nii.gz',
    )
    columns = ['ICA_00', 'ICA_01', 'ICA_02']
    pd.DataFrame(rng.standard_normal((20, 3)), columns=columns).to_csv(
        tmp_path / 'mixing.tsv',
        sep='\t',
        index=False,
    )
    pd.DataFrame(
        {
            'Component': columns,
            'kappa': [80.0, 20.0, 15.0],
            'rho': [10.0, 40.0, 12.0],
            'variance explained': [30.0, 50.0, 20.0],
            'classification': ['accepted', 'rejected', 'accepted'],
        },
    ).to_csv(tmp_path / 'metrics.tsv', sep='\t', index=False)

    result = TedanaComponentsRPT(
        in_file=str(tmp_path / 'optcom.nii.gz'),
        zmaps=str(tmp_path / 'zmaps.nii.gz'),
        mixing=str(tmp_path / 'mixing.tsv'),
        metrics=str(tmp_path / 'metrics.tsv'),
        report_mask=str(tmp_path / 'mask.nii.gz'),
    ).run(cwd=tmp_path)
    svg = Path(result.outputs.out_report).read_text()
    # Only the rejected component (C2) is marked
    assert svg.count('[rejected]') == 1

    result = KappaRhoRPT(metrics=str(tmp_path / 'metrics.tsv')).run(cwd=tmp_path)
    svg = Path(result.outputs.out_report).read_text()
    assert 'Accepted (2)' in svg
    assert 'Rejected (1)' in svg


def test_echo_weights_match_tedana(tmp_path):
    """Echoes combined with the weights give tedana's optimally combined series."""
    import nibabel as nb
    import numpy as np
    import pytest
    from fmripost.interfaces.echoes import CombineEchoes
    from tedana.combine import make_optcom

    from fmripost_tedana.interfaces.tedana import TedanaEchoWeights

    rng = np.random.default_rng(0)
    shape, n_vols = (4, 3, 2), 6
    echo_times = [0.012, 0.028, 0.044, 0.060]
    n_echoes = len(echo_times)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    data = rng.normal(100, 10, size=(*shape, n_echoes, n_vols))
    t2star = rng.uniform(0.01, 0.08, size=shape)
    # Every number of good echoes, including none, one and two
    adaptive_mask = rng.integers(0, n_echoes + 1, size=shape)
    adaptive_mask.flat[: n_echoes + 1] = np.arange(n_echoes + 1)

    nb.Nifti1Image(t2star, affine).to_filename(tmp_path / 't2star.nii.gz')
    nb.Nifti1Image(adaptive_mask.astype('uint8'), affine).to_filename(tmp_path / 'mask.nii.gz')
    echoes = []
    for echo in range(n_echoes):
        echoes.append(str(tmp_path / f'echo{echo}.nii.gz'))
        nb.Nifti1Image(data[..., echo, :].astype('float32'), affine).to_filename(echoes[-1])

    result = TedanaEchoWeights(
        t2star=str(tmp_path / 't2star.nii.gz'),
        adaptive_mask=str(tmp_path / 'mask.nii.gz'),
        echo_times=echo_times,
    ).run(cwd=str(tmp_path))
    # Named as tedana names it
    assert Path(result.outputs.out_file).name == 'desc-optcomWeights_statmap.nii.gz'
    weights = nb.load(result.outputs.out_file)
    assert weights.shape == (*shape, n_echoes)
    sums = weights.get_fdata().sum(-1)
    np.testing.assert_allclose(sums[adaptive_mask > 0], 1, atol=1e-5)
    assert not sums[adaptive_mask == 0].any()

    combined = CombineEchoes(
        in_files=echoes,
        weights=result.outputs.out_file,
        weight_volumes=list(range(n_echoes)),
    ).run(cwd=str(tmp_path))
    good = adaptive_mask > 0
    expected = make_optcom(
        data[good],
        echo_times,
        adaptive_mask[good],
        t2s=t2star[good],
        combmode='t2s',
    )
    actual = nb.load(combined.outputs.out_file).get_fdata()
    np.testing.assert_allclose(actual[good], expected, rtol=1e-5)

    # Maps on different grids are refused
    nb.Nifti1Image(adaptive_mask[:3].astype('uint8'), affine).to_filename(tmp_path / 'bad.nii.gz')
    with pytest.raises(ValueError, match='not on the same grid'):
        TedanaEchoWeights(
            t2star=str(tmp_path / 't2star.nii.gz'),
            adaptive_mask=str(tmp_path / 'bad.nii.gz'),
            echo_times=echo_times,
        ).run(cwd=str(tmp_path))


def test_optcom_weights_match_tedana():
    """The ported weights are the ones tedana combines the echoes with."""
    import inspect

    import numpy as np
    import pytest
    from tedana.combine import make_optcom

    from fmripost_tedana.utils.combine import optcom_weights

    rng = np.random.default_rng(0)
    echo_times = np.array([0.012, 0.028, 0.044, 0.060])
    n_echoes = len(echo_times)
    adaptive_mask = np.tile(np.arange(n_echoes + 1), 20)
    t2star = rng.uniform(0.005, 0.1, size=adaptive_mask.size)
    data = rng.normal(100, 10, size=(adaptive_mask.size, n_echoes, 6))
    weights = optcom_weights(echo_times, adaptive_mask, t2star)

    combined = make_optcom(data, echo_times, adaptive_mask, t2s=t2star)
    np.testing.assert_allclose(np.einsum('me,met->mt', weights, data), combined, rtol=1e-12)
    # Releases of tedana after 26.1.0 return the weights
    if 'return_weights' in inspect.signature(make_optcom).parameters:
        _, expected = make_optcom(
            data,
            echo_times,
            adaptive_mask,
            t2s=t2star,
            return_weights=True,
        )
        np.testing.assert_array_equal(weights, expected)

    # As in tedana, weights that can't be normalized are an error
    with pytest.raises(ZeroDivisionError, match='sum to zero'):
        optcom_weights(echo_times, np.array([4]), np.array([1e-6]))
