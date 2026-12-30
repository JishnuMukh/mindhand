#!/usr/bin/env bash
# Double-click in Finder to start Mindhand in Terminal.
cd "$(dirname "$0")"
./run.sh "$@"
status=$?
echo
read -n 1 -s -r -p "Mindhand exited (status $status). Press any key to close."
