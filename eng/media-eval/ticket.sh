#!/bin/bash
# ticket.sh <wrap command, quoted> <budget seconds> <media_eval.py arguments...>
# Runs a media_eval.py command in tickets of the machine's job lock: each ticket runs requests for <budget> seconds
# (media_eval.py --no-wrap --budget), and the command is queued again while requests are left (exit 75).
WRAP=$1; BUDGET=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
while :; do
  $WRAP python3 "$HERE/media_eval.py" "$@" --no-wrap --budget "$BUDGET"; rc=$?
  [ $rc -eq 75 ] || exit $rc
done
