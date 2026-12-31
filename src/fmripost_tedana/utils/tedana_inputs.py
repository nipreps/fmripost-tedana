"""Files given to tedana, found per run with queries from a YAML file.

The file (``--tedana-inputs``) is modeled on XCP-D's ``--nuisance-regressors``. Each
entry names a dataset (``preprocessed`` for fMRIPrep's derivatives, or a name given with
``--derivatives NAME=PATH``) and a query of BIDS entities, which are added to the
entities that identify the run:

.. code-block:: yaml

    name: aroma-motion
    description: |
        Added to the description of the methods.
    tree: /path/to/tree.json  # or a query, as below
    t2star:
      dataset: preprocessed
      query: {datatype: func, space: boldref, suffix: T2starmap, extension: .nii.gz}
    mixing:
      dataset: aroma
      query: {model: AROMA, param: mixing, suffix: timeseries, extension: .tsv}
    external_regressors:
      confounds:
        dataset: preprocessed
        query: {datatype: func, space: null, desc: confounds, suffix: timeseries}
        columns: ['^trans_[xyz]$', '^rot_[xyz]$', csf]

Entries left out keep their values in fMRIPost-tedana's default file
(``data/tedana_inputs.yml``), and entries set to ``null`` are not used.

.. autofunction:: load_tedana_inputs
.. autofunction:: input_datasets
.. autofunction:: collect_tedana_inputs
.. autofunction:: count_mixing_rows
.. autofunction:: drop_padded_rows
.. autoclass:: TedanaRunInputs

"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

import msgspec
from msgspec import UNSET, UnsetType

from fmripost_tedana.data import load as load_data

#: The dataset of fMRIPrep's derivatives, in queries
PREPROCESSED = 'preprocessed'

#: Short entity names, as in file names and XCP-D's queries, and the names of
#: niworkflows' ``nipreps.json``, which the queries use
ENTITY_ALIASES = {
    'sub': 'subject',
    'ses': 'session',
    'acq': 'acquisition',
    'ce': 'ceagent',
    'rec': 'reconstruction',
    'dir': 'direction',
    'res': 'resolution',
    'den': 'density',
}

#: Entities beyond ``nipreps.json`` that queries of the other datasets may use
#: (e.g., ``param-mixing`` of fMRIPost-AROMA's mixing matrix, from BEP039)
EXTRA_ENTITIES = {
    'name': 'fmripost_tedana_inputs',
    'entities': [{'name': 'param', 'pattern': '[_/\\\\]+param-([a-zA-Z0-9]+)'}],
}


class FileQuery(msgspec.Struct, forbid_unknown_fields=True):
    """A file of a run, found with a query in a dataset."""

    dataset: str
    query: dict[str, Any] | list[dict[str, Any]]

    def alternatives(self) -> list[dict]:
        """The query's sets of entities, tried in order, with full entity names."""
        queries = self.query if isinstance(self.query, list) else [self.query]
        return [
            {ENTITY_ALIASES.get(key, key): value for key, value in query.items()}
            for query in queries
        ]


class RegressorsQuery(FileQuery, forbid_unknown_fields=True):
    """A TSV of external regressors, and its columns (regular expressions start with ``^``)."""

    columns: list[str] | None = None


class TedanaInputs(msgspec.Struct, forbid_unknown_fields=True):
    """The contents of a ``--tedana-inputs`` file."""

    name: str | None | UnsetType = UNSET
    description: str | None | UnsetType = UNSET
    tree: str | FileQuery | None | UnsetType = UNSET
    t2star: FileQuery | None | UnsetType = UNSET
    mixing: FileQuery | None | UnsetType = UNSET
    external_regressors: dict[str, RegressorsQuery] | None | UnsetType = UNSET


def _decode(text: bytes | str, source: str) -> TedanaInputs:
    try:
        return msgspec.yaml.decode(text, type=TedanaInputs)
    # A ValidationError (invalid entries) is a DecodeError (invalid YAML)
    except msgspec.DecodeError as err:
        raise ValueError(f'Invalid tedana inputs file {source}: {err}') from None


def load_tedana_inputs(path: str | Path | None = None) -> TedanaInputs:
    """Load fMRIPost-tedana's default inputs, overridden by the entries of ``path``.

    Examples
    --------
    >>> inputs = load_tedana_inputs()
    >>> inputs.t2star.dataset, inputs.mixing, inputs.tree
    ('preprocessed', None, None)

    """
    default = _decode(Path(load_data('tedana_inputs.yml')).read_bytes(), 'tedana_inputs.yml')
    if path is None:
        user = TedanaInputs()
    else:
        user = _decode(Path(path).read_bytes(), str(path))

    merged = {}
    for field in TedanaInputs.__struct_fields__:
        value = getattr(user, field)
        if value is UNSET:
            value = getattr(default, field)

        merged[field] = None if value is UNSET else value

    return TedanaInputs(**merged)


def _queries(inputs: TedanaInputs) -> list[FileQuery]:
    queries = [query for query in (inputs.t2star, inputs.mixing) if query]
    if isinstance(inputs.tree, FileQuery):
        queries.append(inputs.tree)

    queries.extend((inputs.external_regressors or {}).values())
    return queries


def input_datasets(inputs: TedanaInputs) -> list[str]:
    """The datasets the inputs are found in, other than fMRIPrep's derivatives.

    >>> input_datasets(load_tedana_inputs())
    []

    """
    return sorted({query.dataset for query in _queries(inputs)} - {PREPROCESSED})


@dataclasses.dataclass(frozen=True)
class TedanaRunInputs:
    """The inputs to tedana found for one run."""

    #: T2* map, if one was found
    t2star: str | None = None
    #: Dataset of the T2* map
    t2star_dataset: str | None = None
    #: ICA mixing matrix, if one was requested
    mixing: str | None = None
    #: Decision tree file, if it was found with a query
    tree: str | None = None
    #: External regressors, as ``(TSV, columns or None)``, by entry name
    external_regressors: dict = dataclasses.field(default_factory=dict)
    #: Entries of external regressors whose file was not found
    missing_regressors: tuple[str, ...] = ()


def collect_tedana_inputs(
    inputs: TedanaInputs,
    entities: Mapping[str, Any],
    *,
    fmriprep_dirs: Sequence[Path],
    datasets: Mapping[str, Path],
) -> TedanaRunInputs:
    """Find the files of ``inputs`` for the run identified by ``entities``.

    A T2* map or external regressors that are not found are left out (tedana then
    estimates T2*, and the caller decides whether the regressors are needed); a mixing
    matrix or a decision tree that is not found is an error.

    Raises
    ------
    ValueError
        If a query matches more than one file, fMRIPrep's derivatives datasets hold
        different files for the same query, a requested mixing matrix or tree is not
        found, or a column of the external regressors is not in their file.
    """

    def find(query: FileQuery) -> str | None:
        return _find(query, entities, fmriprep_dirs=fmriprep_dirs, datasets=datasets)

    found = {}
    if inputs.t2star:
        found['t2star'] = find(inputs.t2star)
        if found['t2star']:
            found['t2star_dataset'] = inputs.t2star.dataset

    for name, query in (('mixing', inputs.mixing), ('tree', inputs.tree)):
        if not isinstance(query, FileQuery):
            continue

        found[name] = find(query)
        if not found[name]:
            raise ValueError(
                f'No {name} file was found in the "{query.dataset}" dataset for {_run(entities)} '
                f'(query: {query.query}).'
            )

    regressors, missing = {}, []
    for name, query in (inputs.external_regressors or {}).items():
        regressors_file = find(query)
        if not regressors_file:
            missing.append(name)
            continue

        if query.columns:
            select_columns(_read_columns(regressors_file), query.columns, source=regressors_file)

        regressors[name] = (regressors_file, query.columns)

    return TedanaRunInputs(
        **found,
        external_regressors=regressors,
        missing_regressors=tuple(missing),
    )


def _run(entities: Mapping[str, Any]) -> str:
    return '_'.join(f'{key}-{value}' for key, value in entities.items() if value is not None)


def _find(
    query: FileQuery,
    entities: Mapping[str, Any],
    *,
    fmriprep_dirs: Sequence[Path],
    datasets: Mapping[str, Path],
) -> str | None:
    if query.dataset == PREPROCESSED:
        found = {
            found
            for fmriprep_dir in fmriprep_dirs
            if (found := _find_nipost(Path(fmriprep_dir), entities, query))
        }
        if len(found) > 1:
            raise ValueError(
                f"fMRIPrep's derivatives datasets hold different files for {_run(entities)} "
                f'(query: {query.query}): {sorted(found)}'
            )

        return found.pop() if found else None

    if query.dataset not in datasets:
        raise ValueError(
            f'The dataset "{query.dataset}" of the tedana inputs was not given '
            f'(--derivatives {query.dataset}=PATH).'
        )

    layout = _layout(Path(datasets[query.dataset]))
    for alternative in query.alternatives():
        files = layout.get(return_type='file', **{**entities, **alternative})
        if len(files) > 1:
            raise ValueError(
                f'More than one file matches {alternative} for {_run(entities)} in '
                f'{datasets[query.dataset]}: {sorted(files)}'
            )

        if files:
            return files[0]

    return None


def _find_nipost(fmriprep_dir: Path, entities: Mapping[str, Any], query: FileQuery) -> str | None:
    from nipost.bids import collect_derivatives
    from nipost.bids.spec import Group, Query

    group = Group(queries={'file': Query(entities=query.alternatives())})
    found = collect_derivatives(fmriprep_dir, spec={'inputs': group}, entities=dict(entities))
    return found['inputs'].get('file')


@cache
def _layout(root: Path):
    from bids.layout import BIDSLayout
    from niworkflows.data import load as load_niworkflows

    return BIDSLayout(
        root,
        validate=False,
        config=[str(load_niworkflows('nipreps.json')), EXTRA_ENTITIES],
    )


def _read_columns(tsv_file: str) -> list[str]:
    with open(tsv_file, encoding='utf-8') as fobj:
        return fobj.readline().rstrip('\r\n').split('\t')


def select_columns(available: Sequence[str], columns: Sequence[str], *, source: str) -> list[str]:
    """Select columns by name, or by regular expression for names starting with ``^``.

    >>> select_columns(['trans_x', 'trans_y', 'csf'], ['^trans_.*$', 'csf'], source='x.tsv')
    ['trans_x', 'trans_y', 'csf']

    """
    selected = []
    for column in columns:
        if column.startswith('^'):
            matches = [name for name in available if re.match(column, name)]
            if not matches:
                raise ValueError(f'No column of {source} matches "{column}".')
        elif column in available:
            matches = [column]
        else:
            raise ValueError(f'Column "{column}" is not in {source}.')

        selected.extend(name for name in matches if name not in selected)

    return selected


def count_mixing_rows(mixing_file: str | Path) -> tuple[int, int]:
    """Count the rows of an ICA mixing matrix, and those that pad its beginning.

    fMRIPost-AROMA's mixing matrix has a row for every volume of the run: the rows of the
    non-steady-state volumes, which were removed before the ICA, are zeros.

    Returns
    -------
    n_rows : :obj:`int`
        Number of rows after the header, with the padding.
    n_padded : :obj:`int`
        Number of rows of zeros before the first row with another value.
    """
    with open(mixing_file, encoding='utf-8') as fobj:
        rows = [line.split('\t') for line in fobj if line.strip()][1:]

    n_padded = 0
    for row in rows:
        if any(float(value) != 0 for value in row):
            break

        n_padded += 1

    return len(rows), n_padded


def drop_padded_rows(mixing_file: str) -> str:
    """Write an ICA mixing matrix without the rows of zeros that pad its beginning.

    The other rows are copied as they are. The file keeps its name, in the current
    directory. See :func:`count_mixing_rows`.
    """
    from pathlib import Path

    from fmripost_tedana.utils.tedana_inputs import count_mixing_rows

    _, n_padded = count_mixing_rows(mixing_file)
    lines = Path(mixing_file).read_text(encoding='utf-8').splitlines()
    header, *rows = [line for line in lines if line.strip()]
    out_file = Path(Path(mixing_file).name).absolute()
    out_file.write_text('\n'.join([header, *rows[n_padded:]]) + '\n', encoding='utf-8')
    return str(out_file)


def combine_regressors(regressors_files: list, columns: list, names: list) -> str:
    """Write the selected columns of each TSV of external regressors into one TSV.

    ``columns`` holds, for each file, its columns (``None`` for all of them).
    The files must have the same number of rows, and the selected columns different names.
    """
    import os

    import pandas as pd

    from fmripost_tedana.utils.tedana_inputs import select_columns

    tables = []
    for regressors_file, file_columns, name in zip(regressors_files, columns, names, strict=True):
        table = pd.read_table(regressors_file)
        if file_columns:
            table = table[select_columns(list(table.columns), file_columns, source=name)]

        tables.append(table)

    lengths = {len(table) for table in tables}
    if len(lengths) > 1:
        raise ValueError(
            f'The external regressors ({", ".join(names)}) have different numbers of rows.'
        )

    combined = pd.concat(tables, axis=1)
    duplicated = sorted(set(combined.columns[combined.columns.duplicated()]))
    if duplicated:
        raise ValueError(f'Columns selected from more than one file: {duplicated}.')

    out_file = os.path.abspath('external_regressors.tsv')
    combined.to_csv(out_file, sep='\t', index=False, na_rep='n/a')
    return out_file
