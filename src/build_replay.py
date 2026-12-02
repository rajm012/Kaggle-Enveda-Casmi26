"""Labelled stand-in for the hidden test, for running public notebooks locally ("Enveda replay").

test.parquet   timsTOF spectra of the enveda-np-examples molecules, in the competition test schema, with
               anonymous molecule / spectrum ids
train.parquet  the competition train file minus *every* spectrum of those structures (no reference spectra:
               class 2; the structures stay in the candidate pools)
answers.csv    molecule_id -> inchikey14 / smiles (kept outside the competition folder)

Public pretrained models have seen these molecules, so absolute scores are optimistic; compare variants only.

python -m src.build_replay [--n 250] [--out data/replay]
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

TEST_COLS = ['molecule_id', 'spectrum_id', 'ms2_mzs', 'ms2_normalized_intensities', 'base_peak_intensity', 'adduct',
             'ionization_mode', 'instrument_type', 'precursor_mz', 'collision_energy_orig', 'collision_energy_ev',
             'collision_energy_orig_units']


def anon(prefix, value):
    return f'{prefix}_{hashlib.sha1(("replay:" + value).encode()).hexdigest()[:6]}'


def main(n, out):
    out = Path(out)
    comp = out / 'competition'
    comp.mkdir(parents=True, exist_ok=True)
    src = pq.ParquetFile('data/raw/train.parquet')
    keys = pd.read_parquet('data/raw/train.parquet', columns=['ingest_lib', 'inchikey14', 'instrument_type'])
    np_rows = keys[(keys.ingest_lib == 'enveda-np-examples') & (keys.instrument_type == 'timsTOF')]
    mols = sorted(np_rows.inchikey14.unique())[:n]
    held = set(mols)
    print(f'{len(mols)} molecules, {len(np_rows[np_rows.inchikey14.isin(held)])} timsTOF query spectra')

    test_parts, writer = [], None
    for i in range(src.num_row_groups):
        t = src.read_row_group(i).to_pandas()
        is_held = t.inchikey14.isin(held)
        q = t[is_held & (t.ingest_lib == 'enveda-np-examples') & (t.instrument_type == 'timsTOF')]
        if len(q):
            test_parts.append(q)
        keep = t[~is_held]
        import pyarrow as pa
        tbl = pa.Table.from_pandas(keep, preserve_index=False).cast(src.schema_arrow)
        if writer is None:
            writer = pq.ParquetWriter(comp / 'train.parquet', src.schema_arrow)
        writer.write_table(tbl)
    writer.close()

    q = pd.concat(test_parts, ignore_index=True)
    q['molecule_id'] = q.inchikey14.map(lambda k: anon('m', k))
    q['spectrum_id'] = [anon('s', f'{k}:{j}') for j, k in enumerate(q.inchikey14)]
    answers = q.drop_duplicates('molecule_id')[['molecule_id', 'inchikey14', 'normalized_smiles']]
    q[TEST_COLS].to_parquet(comp / 'test.parquet', index=False)
    pd.DataFrame({'molecule_id': answers.molecule_id, 'smiles': 'CCO'}).to_csv(comp / 'sample_submission.csv', index=False)
    answers.to_csv(out / 'answers.csv', index=False)
    print(f'wrote {comp}: test {len(q)} spectra / {len(answers)} molecules; answers -> {out / "answers.csv"}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=250)
    ap.add_argument('--out', default='data/replay')
    a = ap.parse_args()
    main(a.n, a.out)
