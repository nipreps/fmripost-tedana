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
