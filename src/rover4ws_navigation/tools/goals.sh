#!/bin/bash
# Send several goals in a row through a chosen action, e.g.
#   ./goals.sh safe_navigate_to_pose test_yard 120 "12 0" "1.0 2.5"
#   ROBOT=pvc ./goals.sh safe_navigate_to_pose stone_yard 150 "14 0"
cd "$(dirname "$0")"
ACTION=$1; WORLD=$2; TIMEOUT=$3; shift 3
for g in "$@"; do
  set -- $g
  python3 nav_test.py --action "$ACTION" --world "$WORLD" --robot "${ROBOT:-4ws}" --x "$1" --y "$2" \
    --timeout "$TIMEOUT" \
    | grep -E "t=|====|result|time |final|revol|COLLISION|CONTACT|gravel|crate|rock|wall |person|walker|cart"
done
