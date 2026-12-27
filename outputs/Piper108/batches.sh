#!/bin/bash
set -eu
cd "$(dirname "$0")"
while ! test -f complete;do
 n=$(ls run???.json|wc -l)
 log="batch_${n}_$(date +%s).log"
 echo "$log"
 touch go
 bash parallel.sh >"$log" 2>&1
 test "$(ls run???.json|wc -l)" -gt "$n"
done
/opt/isaacsim/current/python.sh audit.py
