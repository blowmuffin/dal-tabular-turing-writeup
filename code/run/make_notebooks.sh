#!/usr/bin/env bash
# Builds the Kaggle notebooks of the route from src/ (nothing is sent anywhere). Each notebook is one script, run.py, that carries src/ inside.
#   KAGGLE_OWNER=<your account> bash run/make_notebooks.sh [weights]      PY=<python 3.11 or newer>, default: python
#   WEIGHTS=notebook:<account>/<slug>  or  WEIGHTS=dataset:<account>/<slug>   where rbv, rbw, sdv, sdw find ft_g0.ckpt and ft_g1.ckpt; without it: the output of your own notebook dal-gen2-ft (README.md, section 6).
#     The dataset must hold these two files only. The notebooks unpack every gen2_out.zip that they find in their inputs; with our stored parts beside the weights they would read finished files of ours, or skip the step that makes them, without an error.
# Without an argument: the 13 notebooks from the competition files and the two weight files to the final csv. weights: the two notebooks that train new weights.
cd "$(dirname "$0")/.." || exit 1; : "${KAGGLE_OWNER:?set KAGGLE_OWNER}"; PY=${PY:-python}; bad=0
g() { "$PY" -P kernels/gen2_kernel/make.py "$@" > /dev/null || { echo "FAILED: $*"; bad=1; }; }
r() { "$PY" -P kernels/rebuild_kernel/"$@" > /dev/null || { echo "FAILED: $*"; bad=1; }; }
thirds() { local o=""; for s in "$@"; do for k in 0 1 2; do o="$o,test:$s:$k"; done; done; echo "${o#,}"; }
A=test:0,test:1,test:2,test:3; B=test:4,test:5,test:6,test:7
if [ "$1" = weights ]; then
  g name=nn jobs=cv:2,test:0,test:1,cv:1,test:2,test:3 only=nn n=2000
  g name=ft jobs=cv:1,cv:2 only=ft nn=dal-gen2-nn "x=minutes=90 lr=6e-5 more=1"
  [ $bad = 0 ] && echo "made: nn ft"; exit $bad
fi
case ${WEIGHTS:-} in ''|notebook:?*/?*|dataset:?*/?*) ;; *) echo "WEIGHTS must be notebook:<account>/<slug> or dataset:<account>/<slug>"; exit 1;; esac
r make.py name=cpu
g name=rbnn jobs=$A only=nn n=2000
g name=rbself jobs=$A only=self nn=dal-gen2-rbnn
g name=rbicl jobs=$A only=icl first=dal-rebuild-cpu
g name=rbv jobs=$A only=self x=more=1 ftw=dal-gen2-ft nn=dal-gen2-rbnn rep=1
g name=rbn jobs=$(thirds 0 1 2 3) only=aug x=more=1 nn=dal-gen2-rbnn first=dal-gen2-rbself rep=1
g name=rbw jobs=$(thirds 0 1 2 3) only=aug x=more=1 nn=dal-gen2-rbnn first=dal-gen2-rbself ftw=dal-gen2-ft rep=1
g name=sdnn jobs=$B only=nn n=2000
g name=sdself jobs=$B only=self nn=dal-gen2-sdnn
g name=sdv jobs=$B only=self x=more=1 ftw=dal-gen2-ft nn=dal-gen2-sdnn rep=1
g name=sdw jobs=$(thirds 4 5 6 7) only=aug x=more=1 nn=dal-gen2-sdnn first=dal-gen2-sdself ftw=dal-gen2-ft rep=1
if [ -n "${WEIGHTS:-}" ]; then "$PY" -P - "$KAGGLE_OWNER" "$WEIGHTS" <<'P' || { echo "FAILED: WEIGHTS"; bad=1; }
import json, sys
own, (kind, slug) = sys.argv[1] + '/dal-gen2-ft', sys.argv[2].split(':', 1)
for n in ('rbv', 'rbw', 'sdv', 'sdw'):
    f = f'kernels/gen2_kernel/{n}/kernel-metadata.json'; m = json.load(open(f, encoding='utf-8')); m['kernel_sources'].remove(own); m[('kernel' if kind == 'notebook' else 'dataset') + '_sources'].append(slug); json.dump(m, open(f, 'w', encoding='utf-8'), indent=1)
P
fi
r make_end.py rep=1
r make_end.py name=end8 rep=1 s8=1
[ $bad = 0 ] && echo "made: cpu rbnn rbself rbicl rbv rbn rbw sdnn sdself sdv sdw end end8"; exit $bad
