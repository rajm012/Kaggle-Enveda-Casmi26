"""Compact ISDB v5 (CFM-ID 4.4.7 in-silico spectra of LOTUS NPs, Zenodo 14887271, CC BY 4.0) into parquet.

python src/analysis/isdb_build.py data/external/isdb/isdb_lotus_pos_energySum.mgf data/interim/isdb_pos.parquet
One row per spectrum: inchikey14, formula, smiles, precursor_mz, mz (float32 list), it (float32 list, max 1).
Peaks are capped to the TOP most intense. Pure text parsing; nothing from the file is executed.
"""
import sys

import numpy as np
import pandas as pd

TOP = 64


def parse(path):
    rows, meta, mz, it = [], {}, [], []
    with open(path, 'r', errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line == 'BEGIN IONS':
                meta, mz, it = {}, [], []
            elif line == 'END IONS':
                if not mz or 'INCHIKEY' not in meta:
                    continue
                a = np.asarray(mz, np.float32)
                b = np.asarray(it, np.float32)
                if len(a) > TOP:
                    k = np.argsort(-b)[:TOP]
                    k.sort()
                    a, b = a[k], b[k]
                b = b / max(float(b.max()), 1e-9)
                rows.append((meta['INCHIKEY'][:14], meta.get('MOLECULAR_FORMULA', ''), meta.get('SMILES', ''),
                             float(meta.get('PRECURSOR_MZ', 'nan')), meta.get('ADDUCT', ''), a, b))
            elif '=' in line and not line[0].isdigit():
                k, v = line.split('=', 1)
                meta[k] = v
            else:
                p = line.split()
                if len(p) >= 2:
                    try:
                        mz.append(float(p[0]))
                        it.append(float(p[1]))
                    except ValueError:
                        pass
    return pd.DataFrame(rows, columns=['inchikey14', 'formula', 'smiles', 'precursor_mz', 'adduct', 'mz', 'it'])


if __name__ == '__main__':
    df = parse(sys.argv[1])
    df = df.drop_duplicates('inchikey14').reset_index(drop=True)
    df.to_parquet(sys.argv[2], index=False)
    print(sys.argv[2], len(df), df.adduct.value_counts().to_dict(), 'median peaks', df.mz.map(len).median())
