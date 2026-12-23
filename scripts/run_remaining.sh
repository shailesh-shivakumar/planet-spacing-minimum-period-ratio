#!/bin/zsh
# Unattended driver: finish TESS search, run Kepler search, injections, vetting. Resumable (jobs skip done targets).
# Start: cd scripts && nohup ./run_remaining.sh > ../logs/run_remaining.log 2>&1 &
cd "$(dirname "$0")"
PY=../.venv/bin/python
waitfor() { while pgrep -f "$1" > /dev/null; do sleep 60; done; }
echo "$(date) waiting for TESS search shards"; waitfor "w11_search.py TESS"
# rerun TESS once more for targets skipped because their light curve was not cached yet
for sh in 0 1 2; do $PY -u w11_search.py TESS $sh 3 >> ../logs/w11_search_tess_final_s$sh.log 2>&1 & done; wait
echo "$(date) waiting for prefetch"; waitfor "w11_prefetch.py"
echo "$(date) Kepler search"
for sh in 0 1 2; do $PY -u w11_search.py Kepler $sh 3 >> ../logs/w11_search_kepler_s$sh.log 2>&1 & done; wait
echo "$(date) injections"
for sh in 0 1 2; do $PY -u w22_inject.py TESS $sh 3 >> ../logs/w22_inject_tess_s$sh.log 2>&1 & done; wait
for sh in 0 1 2; do $PY -u w22_inject.py Kepler $sh 3 >> ../logs/w22_inject_kepler_s$sh.log 2>&1 & done; wait
echo "$(date) vetting"
$PY w18_vet.py TESS > ../logs/w18_vet_tess.log 2>&1
$PY w18_vet.py Kepler > ../logs/w18_vet_kepler.log 2>&1
echo "$(date) ALL DONE"
