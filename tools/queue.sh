#!/bin/sh
# File d'attente des calculs lourds : un seul à la fois sur la machine.
exec flock /tmp/krut-queue.lock nice -n 5 "$@"
