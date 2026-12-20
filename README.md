# fMRIPost-tedana

[![PyPI - Version](https://img.shields.io/pypi/v/fmripost-tedana.svg)](https://pypi.org/project/fmripost-tedana/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/fmripost-tedana.svg)](https://pypi.org/project/fmripost-tedana/)
[![Docker Image](https://img.shields.io/badge/docker-nipreps/fmripost--tedana-brightgreen.svg?logo=docker&style=flat)](https://hub.docker.com/r/nipreps/fmripost-tedana/tags)
[![Documentation](https://readthedocs.org/projects/fmripost-tedana/badge/?version=latest)](https://fmripost-tedana.readthedocs.io/en/latest/)
[![Test Status](https://github.com/nipreps/fmripost-tedana/actions/workflows/test.yml/badge.svg)](https://github.com/nipreps/fmripost-tedana/actions/workflows/test.yml)
[![Codecov](https://codecov.io/gh/nipreps/fmripost-tedana/branch/main/graph/badge.svg)](https://app.codecov.io/gh/nipreps/fmripost-tedana)
[![License](https://img.shields.io/github/license/nipreps/fmripost-tedana)](https://github.com/nipreps/fmripost-tedana/blob/main/LICENSE)

fMRIPost-tedana is a BIDS App that denoises multi-echo fMRI data preprocessed with
[fMRIPrep](https://fmriprep.org), using [tedana](https://tedana.readthedocs.io).

## What it does

For each multi-echo BOLD run, fMRIPost-tedana combines the echoes with a T2\*-weighted
average, decomposes the combined data with independent component analysis,
and classifies each component as signal or noise with tedana's decision tree.
It writes the optimally combined series, the T2\* and S0 maps, the component maps,
mixing matrix and classifications, and an HTML report.
With `--denoising-method`, it also writes the denoised BOLD series,
in each space requested with `--output-spaces` (volumes or surfaces),
and as CIFTI files with `--cifti-output`.

## Inputs

fMRIPost-tedana runs on fMRIPrep derivatives, in one of two ways:

- **Derivatives only.** Give the fMRIPrep derivatives as the BIDS directory.
  They must include the preprocessed BOLD series of each echo in the BOLD reference space,
  which fMRIPrep writes when it is run with `--me-output-echos`,
  along with the brain mask in that space and the confounds of each run.
- **Raw data and derivatives.** Give the raw BIDS dataset as the BIDS directory and the
  fMRIPrep derivatives with `--derivatives fmriprep=<path>`.
  fMRIPost-tedana then generates any echoes it needs from the raw BOLD data,
  with the transforms fMRIPrep estimated.

The echo times are read from the JSON sidecars of the echoes.

## Installation

The Docker image includes every external tool fMRIPost-tedana needs:

```console
docker pull nipreps/fmripost-tedana:main
```

The Python package is on PyPI, but the external tools it runs (such as ANTs and AFNI)
must be installed separately:

```console
pip install fmripost-tedana
```

See the [installation guide](https://fmripost-tedana.readthedocs.io/en/latest/installation.html)
for details.

## Usage

fMRIPost-tedana follows the [BIDS Apps](https://bids-apps.neuroimaging.io) command line:

```console
# Derivatives only
fmripost-tedana /data/derivatives/fmriprep /data/derivatives/fmripost-tedana participant

# Raw data and derivatives
fmripost-tedana /data/bids /data/derivatives/fmripost-tedana participant \
    --derivatives fmriprep=/data/derivatives/fmriprep
```

With Docker, mount the data folders into the container and pass the same arguments
after the image name.
See the [usage notes](https://fmripost-tedana.readthedocs.io/en/latest/usage.html)
for every option.

## Documentation

The documentation is at <https://fmripost-tedana.readthedocs.io>.

## Support

Report bugs and ask for features on the
[issue tracker](https://github.com/nipreps/fmripost-tedana/issues).
Ask questions about using fMRIPost-tedana on [NeuroStars](https://neurostars.org).

## License

fMRIPost-tedana is distributed under the terms of the
[MIT License](https://github.com/nipreps/fmripost-tedana/blob/main/LICENSE).
