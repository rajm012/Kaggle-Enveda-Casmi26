#!/usr/bin/env bash
# Run a public Kaggle notebook locally inside a locked-down bubblewrap sandbox that recreates /kaggle/input and
# /kaggle/working. Public notebooks exec code from many anonymous authors, so the sandbox gives them:
#   - no network (--unshare-all), a fresh PID/IPC namespace, killed with the parent;
#   - NO home directory: credentials (~/.kaggle, ~/.config, browser profiles, ssh keys) and other projects are
#     invisible; only the Python install (miniconda + this repo's .venv) is mounted, read-only;
#   - read-only datasets under /kaggle/input (bind mounts, so pathlib.rglob finds files);
#   - one writable folder, mounted at /kaggle/working;
#   - the GPU device nodes, /sys read-only, an empty /tmp, a cleared environment;
#   - os.cpu_count() = 4 like a Kaggle GPU box (CPUS=n to change): notebooks size fork pools by it, and 16
#     forked workers holding copies of million-string lists overrun this 15 GB machine.
#
# usage: scripts/sandbox/run_public_nb.sh <kernel_dir> <competition_dir> <work_dir>
#   e.g. scripts/sandbox/run_public_nb.sh kaggle/repro/repro_0517 data/replay/competition data/replay/work_0517
# The executed notebook goes to <work_dir>/executed.ipynb; progress to <work_dir>/run.log.
set -eu
KDIR=$(realpath "$1"); COMPDIR=$(realpath "$2"); WORK=$3
mkdir -p "$WORK"; WORK=$(realpath "$WORK")
ROOT=$(realpath "$(dirname "$0")/../..")
EXT=$ROOT/data/external
VENV=$ROOT/.venv
BASE=$(sed -n 's/^home = //p' "$VENV/pyvenv.cfg"); BASE=$(dirname "$BASE")      # e.g. /home/user/miniconda3
META=$KDIR/kernel-metadata.json
NB=$KDIR/$(python3 -c "import json;print(json.load(open('$META'))['code_file'])")

args=(--unshare-all --die-with-parent --new-session --tmpfs /)
for d in /usr /etc /opt /sys; do [ -e $d ] && args+=(--ro-bind $d $d); done
for l in bin lib lib64 sbin; do [ -L /$l ] && args+=(--symlink "$(readlink /$l)" /$l); done
args+=(--dev /dev --proc /proc --tmpfs /tmp)
for g in /dev/nvidia*; do [ -e "$g" ] && args+=(--dev-bind "$g" "$g"); done
args+=(--ro-bind "$BASE" "$BASE" --ro-bind "$VENV" "$VENV")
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

[ -z "${SCRIPT:-}" ] && cp "$NB" "$WORK/source.ipynb"
cat > "$WORK/.runner.py" <<'EOF'
import time, nbformat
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
                txt = txt or '\n'.join(o.get('traceback', []))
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
CMD=(nice -n 10 "$VENV/bin/python" /kaggle/working/.runner.py)
# SCRIPT=path: run that script (copied to /kaggle/working/.script.py) against an existing work dir instead
if [ -n "${SCRIPT:-}" ]; then cp "$SCRIPT" "$WORK/.script.py"; CMD=(nice -n 10 "$VENV/bin/python" /kaggle/working/.script.py); fi
# PROBE=1: run an isolation check (our own code) instead of the notebook
[ -n "${PROBE:-}" ] && CMD=("$VENV/bin/python" -c "
import os, socket, torch
print('home dirs visible:', [d for d in os.listdir('/home')] if os.path.exists('/home') else 'no /home')
print('miniconda readable, writable:', os.access('$BASE', os.R_OK), os.access('$BASE', os.W_OK))
print('kaggle creds visible:', os.path.exists('$HOME/.kaggle/kaggle.json'), '| gh config:', os.path.exists('$HOME/.config/gh'))
try:
    socket.create_connection(('8.8.8.8', 53), timeout=3); print('network: OPEN')
except OSError as e: print('network: blocked', e)
print('inputs:', len(os.listdir('/kaggle/input')), 'mounts; working writable:', os.access('/kaggle/working', os.W_OK))
print('dataset dir writable:', os.access('/kaggle/input/casmi26-vt0', os.W_OK))
print('cuda:', torch.cuda.is_available())
")
exec bwrap "${args[@]}" --chdir /kaggle/working --clearenv \
  --setenv PATH "$VENV/bin:/usr/bin:/bin" --setenv HOME /kaggle/working --setenv TMPDIR /tmp \
  --setenv JUPYTER_RUNTIME_DIR /kaggle/working/.jupyter --setenv MPLCONFIGDIR /kaggle/working/.mpl \
  --setenv KAGGLE_IS_COMPETITION_RERUN 1 --setenv KAGGLE_KERNEL_RUN_TYPE Batch \
  --setenv PIP_TARGET /kaggle/working/.pip_target --setenv PYTHONPATH /kaggle/working/.pip_target \
  --setenv PIP_DISABLE_PIP_VERSION_CHECK 1 \
  --setenv PYTHON_CPU_COUNT "${CPUS:-4}" \
  "${CMD[@]}"
