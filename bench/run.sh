#!/bin/bash
# Runs one engine over all datasets: one thread per job, each job pinned to its own core.
# Usage: run.sh <name> <engine binary> <dir with loco.c lme.c ja.c squad.c> <output dir>
# Set PYTHON to an interpreter that has tiktoken.
set -eu
name=$1 engine=$2 data=$3 out=$4 here=$(dirname "$0")
job() { # core, then dataset:excerpt...
  local core=$1 j
  shift
  for j in "$@"; do
    taskset -c "$core" "$engine" "$data/${j%:*}.c" "$out/$name.$j" "${j#*:}" 1 2> "$out/$name.$j.log"
  done
}
job 1 squad:160 &
job 2 lme:8 &
job 3 lme:160 &
job 4 loco:8 loco:160 ja:160 &
wait
for j in loco:8 loco:160 lme:8 lme:160 ja:160 squad:160; do
  echo "$name $j $("${PYTHON:-python3}" "$here/score.py" "$data/${j%:*}.c" "$out/$name.$j") | $(cut -d'(' -f1 "$out/$name.$j.log")" &
done | sort
wait
