"""Tests for fmripost_tedana.interfaces.tedana."""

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
        for name in ('carpet_optcom', 'carpet_denoised', 'adaptive_mask', 'comp_000'):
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
    assert all(threads == 1 for threads in call['threads'])
    assert result.outputs.denoised == str(tmp_path / 'tedana' / 'denoised_ts_img.out')
    assert result.outputs.report_txt == str(tmp_path / 'tedana' / 'report.txt')
    assert result.outputs.references == str(tmp_path / 'tedana' / 'references.bib')
    # The figures of the visual report that tedana made, in the order of TEDANA_FIGURES
    assert result.outputs.figure_descs == ['carpetOptcom', 'carpetDenoised', 'adaptiveMask']
    assert result.outputs.figures == [
        str(tmp_path / 'tedana' / 'figures' / f'{name}.svg')
        for name in ('carpet_optcom', 'carpet_denoised', 'adaptive_mask')
    ]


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
