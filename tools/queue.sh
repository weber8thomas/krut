#!/bin/sh
# File d'attente des calculs lourds : deux à la fois sur la machine (4 cœurs, 15 Go).
while :; do
  for f in /tmp/krut-queue.lock /tmp/krut-queue2.lock; do
    flock -n -E 199 "$f" nice -n 5 "$@"
    r=$?
    [ $r -ne 199 ] && exit $r
  done
  sleep 1
done
