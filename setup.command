#!/bin/sh
set -u
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
status=0
/bin/sh "$root/setup.sh" "$@" || status=$?
if [ "$status" -ne 0 ] && [ -t 0 ]; then
    printf '\nSetup did not finish. Read the error above. Press Return to close. '
    read -r answer || :
fi
exit "$status"
