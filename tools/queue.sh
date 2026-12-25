#!/bin/sh
# File d'attente des calculs lourds : deux à la fois sur la machine (4 cœurs, 15 Go), dans l'ordre d'arrivée.
# Un seul candidat à la fois, celui qui tient le tourniquet, guette une place libre.
exec 9> /tmp/krut-queue.turn
flock 9
while :; do
  for f in /tmp/krut-queue.lock /tmp/krut-queue2.lock; do
    exec 8> "$f"
    if flock -n 8; then
      exec 9>&-
      nice -n 5 "$@"
      exit $?
    fi
  done
  sleep 1
done
