#!/bin/sh
set -euo pipefail
mkdir -p data corpus/pdf corpus/chunks corpus/index runs
printf '%s\n' \
'{"id":"q1","question":"What is Orion'\''s heat shield diameter?","answer":"5 m"}' \
'{"id":"q2","question":"Which launch vehicle supports Artemis II?","answer":"SLS"}' \
'{"id":"q3","question":"Gateway will operate in what lunar orbit?","answer":"Near Rectilinear Halo Orbit"}' \
> data/spaceqa_artemis.jsonl
