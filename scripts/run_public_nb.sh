#!/usr/bin/env bash
# Run a public Kaggle notebook locally inside a bubblewrap sandbox that recreates /kaggle/input and /kaggle/working.
# Each dataset / kernel source of the kernel-metadata.json is bind-mounted (real dirs, so pathlib.rglob finds files);
# the competition folder is a replay set (labelled stand-in for the hidden test) or data/raw.
#
# usage: scripts/run_public_nb.sh <kernel_dir> <competition_dir> <work_dir>
#   e.g. scripts/run_public_nb.sh kaggle/repro_0517 data/replay/competition data/replay/work_0517
# The executed notebook is written to <work_dir>/executed.ipynb; progress goes to <work_dir>/run.log.
set -eu
KDIR=$(realpath "$1"); COMPDIR=$(realpath "$2"); WORK=$3
mkdir -p "$WORK"; WORK=$(realpath "$WORK")
ROOT=$(realpath "$(dirname "$0")/..")
EXT=$ROOT/data/external
META=$KDIR/kernel-metadata.json
NB=$KDIR/$(python3 -c "import json;print(json.load(open('$META'))['code_file'])")

args=()
for d in /usr /etc /home /opt /var /run /sys /tmp /srv /snap /mnt /media /root; do [ -e $d ] && args+=(--bind $d $d); done
for l in bin lib lib64 sbin; do [ -L /$l ] && args+=(--symlink "$(readlink /$l)" /$l); done
args+=(--dir /kaggle --dir /kaggle/input --bind "$WORK" /kaggle/working)
args+=(--ro-bind "$COMPDIR" /kaggle/input/enveda-CASMI26-molecule-id-mass-spectra)
for ds in $(python3 -c "import json;print(' '.join(json.load(open('$META'))['dataset_sources']))"); do
  src=$EXT/${ds/\//__}
  [ -d "$src" ] || { echo "missing dataset $ds ($src)"; exit 1; }
  args+=(--ro-bind "$src" "/kaggle/input/${ds#*/}")
done
for kr in $(python3 -c "import json;print(' '.join(json.load(open('$META')).get('kernel_sources',[])))"); do
  src=$EXT/kernel__${kr/\//__}
  [ -d "$src" ] || { echo "missing kernel output $kr ($src)"; exit 1; }
  args+=(--ro-bind "$src" "/kaggle/input/${kr#*/}")
done

cp "$NB" "$WORK/source.ipynb"
exec bwrap --tmpfs / "${args[@]}" --dev-bind /dev /dev --proc /proc --chdir /kaggle/working \
  --setenv KAGGLE_IS_COMPETITION_RERUN 1 --setenv KAGGLE_KERNEL_RUN_TYPE Batch \
  nice -n 10 "$ROOT/.venv/bin/python" - <<'EOF'
import sys, time, nbformat
from nbclient import NotebookClient
nb = nbformat.read('/kaggle/working/source.ipynb', as_version=4)
log = open('/kaggle/working/run.log', 'a', buffering=1)
t0 = time.time()

class Client(NotebookClient):
    async def async_execute_cell(self, cell, cell_index, *a, **k):
        log.write(f'[{time.time() - t0:7.0f}s] cell {cell_index} start\n')
        try:
            return await super().async_execute_cell(cell, cell_index, *a, **k)
        finally:
            for o in cell.get('outputs', []):
                txt = o.get('text') or ''.join(o.get('data', {}).get('text/plain', ''))
                if txt:
                    log.write(txt[-3000:] + ('\n' if not txt.endswith('\n') else ''))
            log.write(f'[{time.time() - t0:7.0f}s] cell {cell_index} done\n')

c = Client(nb, timeout=None, kernel_name='python3', allow_errors=True,
           resources={'metadata': {'path': '/kaggle/working'}})
try:
    c.execute()
finally:
    nbformat.write(nb, '/kaggle/working/executed.ipynb')
    log.write(f'finished {time.time() - t0:.0f}s\n')
EOF
