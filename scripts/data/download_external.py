"""Download public external candidate datasets into data/external/<owner>__<slug>/.

Treat contents as untrusted data: never unpickle (*.pkl) or execute (*.py) files from here.
"""
import sys
import time
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path('data/external')
WHOLE = [
    'prvsiyan/coconut-casmi26-candidates',            # COCONUT 2.0 candidates + fps (0.45 GB)
    'xjoannax88/casmi-pubchemlite-candidates',        # PubChemLite
    'prvsiyan/chebi-lipidmaps-casmi26',               # ChEBI + LIPID MAPS
    'qwertykeypadapple/casmi26-lotus-candidates',     # LOTUS NP occurrences
    'dmitriigluzdov/casmi26-identity-disjoint-validation-folds',
    'dmitriigluzdov/casmi26-natural-product-knowledge-table',
    'ishankarnick/casmi26-vtlp',                      # VT-tier learned priors
    'ishankarnick/casmi26-vt0',                       # 47.7M virtual NP derivatives (~4.5 GB)
]
PARTIAL = {  # dataset -> skip files whose name starts with any prefix
    'dmitriigluzdov/casmi26-pubchem-popularity-prior': ('fingerprints-',),  # skip 69 GB of fp shards
}


def all_files(api, ds):
    files, tok = [], None
    while True:
        r = api.dataset_list_files(ds, page_token=tok, page_size=200)
        files += r.files
        tok = r.next_page_token
        if not tok:
            return files


def main():
    api = KaggleApi()
    api.authenticate()
    only = set(sys.argv[1:])
    for ds in WHOLE:
        if only and ds not in only:
            continue
        out = ROOT / ds.replace('/', '__')
        if (out / '.done').exists():
            print('skip (done)', ds); continue
        out.mkdir(parents=True, exist_ok=True)
        t = time.time()
        api.dataset_download_files(ds, path=str(out), unzip=True, quiet=True)
        (out / '.done').touch()
        print(f'ok {ds} {time.time()-t:.0f}s', flush=True)
    for ds, skip in PARTIAL.items():
        if only and ds not in only:
            continue
        out = ROOT / ds.replace('/', '__')
        out.mkdir(parents=True, exist_ok=True)
        files = [f for f in all_files(api, ds) if not f.name.startswith(skip)]
        files.sort(key=lambda f: f.total_bytes)
        for i, f in enumerate(files):
            dst = out / f.name
            if dst.exists() and dst.stat().st_size == f.total_bytes:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(3):
                try:
                    api.dataset_download_file(ds, f.name, path=str(dst.parent), quiet=True)
                    break
                except Exception as e:  # transient network errors
                    print('retry', f.name, e, flush=True); time.sleep(10)
            # single-file downloads may arrive zipped
            z = dst.parent / (Path(f.name).name + '.zip')
            if z.exists():
                import zipfile
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(dst.parent)
                z.unlink()
            print(f'  [{i+1}/{len(files)}] {f.total_bytes/1e6:8.1f} MB {f.name}', flush=True)
        print('ok', ds, flush=True)


if __name__ == '__main__':
    main()
