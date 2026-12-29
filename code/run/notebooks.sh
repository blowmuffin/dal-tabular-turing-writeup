#!/usr/bin/env bash
# Runs the notebooks of run/make_notebooks.sh on Kaggle and fetches their output. Needs the Kaggle command line tool with your own access data (we used version 2.2.5; `kernels push` must know --accelerator).
#   KAGGLE_OWNER=<your account> bash run/notebooks.sh push <name> ..      starts them (two GPU notebooks at a time is the usual limit of an account)
#   KAGGLE_OWNER=<your account> bash run/notebooks.sh wait <name> ..      waits for each one, then fetches its output to out/<name>/ and prints the lines to check
# wait looks every EVERY seconds (180) and gives up after LIMIT minutes per notebook (900: a queue of some hours and the longest notebook) with exit code 2; the notebook itself goes on, so just call wait again.
# Order: README.md, table of steps. A notebook reads the finished output of the ones before it, so wait before you push the next.
cd "$(dirname "$0")/.." || exit 1; : "${KAGGLE_OWNER:?set KAGGLE_OWNER}"; K=${KAGGLE:-kaggle}; EVERY=${EVERY:-180}; LIMIT=${LIMIT:-900}
slug() { case $1 in cpu|end|end8) echo "dal-rebuild-$1";; *) echo "dal-gen2-$1";; esac; }
dir() { case $1 in cpu|end|end8) echo "kernels/rebuild_kernel/$1";; *) echo "kernels/gen2_kernel/$1";; esac; }
c=$1; shift
case $c in
push) for n in "$@"; do [ -f "$(dir "$n")/run.py" ] || { echo "no $(dir "$n")/run.py: run/make_notebooks.sh first"; exit 1; }
  case $n in cpu|end|end8) $K kernels push -p "$(dir "$n")";; *) $K kernels push -p "$(dir "$n")" --accelerator NvidiaTeslaT4;; esac || exit 1; done;;
wait) for n in "$@"; do t0=$(date +%s); odd=0; s=
  while :; do
    all=$($K kernels status "$KAGGLE_OWNER/$(slug "$n")" 2>&1); s=$(echo "$all" | grep -oE 'has status "[^"]+"' | tail -n 1)  # the tool may print warnings before or after this line
    if [ -z "$s" ]; then odd=$((odd + 1)); [ $odd -ge 5 ] && { echo "$n: no status five times in a row, last answer:"; echo "$all"; exit 1; }; else odd=0; fi
    echo "$s" | grep -qiE 'complete|error|cancel' && break
    [ $(($(date +%s) - t0)) -ge $((LIMIT * 60)) ] && { echo "$n: still ${s:-without a status} after $LIMIT minutes, call wait again"; exit 2; }
    sleep "$EVERY"; done
  echo "$n: $s"; mkdir -p "out/$n"; $K kernels output "$KAGGLE_OWNER/$(slug "$n")" -p "out/$n" || { echo "$n: output not fetched"; exit 1; }
  echo "$s" | grep -qi complete || { echo "$n did not finish: read out/$n/$(slug "$n").log"; exit 1; }
  if grep -hoE '(R:)?test:[0-9:]+ exit [1-9-][0-9]*|INCOMPLETE[^"]*' "out/$n"/*.log 2> /dev/null; then echo "$n: a job failed, see the lines above"; exit 1; fi
  grep -hoE 'files in the output \{[^}]*\}' "out/$n"/*.log 2> /dev/null || true; done;;  # compare with the table in README.md, section 4
*) echo "push <names> | wait <names>";;
esac
