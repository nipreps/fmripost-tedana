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
        (tmp_path / 'tedana' / 'tedana_report.html').touch()
        (tmp_path / 'tedana' / 'figures').mkdir()
        for name in ('carpet_optcom', 'carpet_denoised'):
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
    assert result.outputs.carpet_optcom == str(
        tmp_path / 'tedana' / 'figures' / 'carpet_optcom.svg'
    )
