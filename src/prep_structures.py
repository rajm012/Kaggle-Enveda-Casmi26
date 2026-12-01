"""Unique-structure table from train: ik14 -> representative SMILES, formula, exact mass, libs."""
import pandas as pd

from src.chem import exact_mass

m = pd.read_parquet('data/interim/train_meta.parquet',
                    columns=['inchikey14', 'normalized_smiles', 'molecular_formula', 'ingest_lib'])
g = m.groupby('inchikey14', observed=True)
s = g.agg(smiles=('normalized_smiles', 'first'), formula=('molecular_formula', 'first'),
          n_spec=('normalized_smiles', 'size'))
s['libs'] = g['ingest_lib'].agg(lambda x: '|'.join(sorted(set(map(str, x)))))
s['mass'] = s['smiles'].map(exact_mass)
s = s.reset_index()
print(s.shape, s['mass'].isna().sum(), 'unparsable')
s.to_parquet('data/interim/structures.parquet')
print(s.head())
