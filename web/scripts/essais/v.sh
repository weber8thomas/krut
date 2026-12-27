#!/bin/bash
# PUB=<dossier public> v.sh <taille> <vues...> : lance vue.mjs, journal abrégé. Une carte absente fait attendre 25 min sans rien dire : passer alors à diag.mjs.
D=$(cd "$(dirname "$0")" && pwd); mkdir -p "${TMP_ESSAI:-/tmp/essais-rue}"
timeout 6000 nice -n 5 node "$D/vue.mjs" "$PUB" "$@" 2>&1 | grep -v "\[vite\]\|^$\|^    at" | cut -c1-${C:-160} | head -${L:-30}
