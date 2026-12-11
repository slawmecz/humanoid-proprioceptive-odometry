#!/usr/bin/env bash
# kills one api pod every few seconds, to show that the service keeps answering (kubernetes
# starts a new pod and the other replica takes the requests meanwhile)
# usage: sh scripts/chaos_monkey.sh [namespace] [seconds between kills]
# ${1:-prod} = the first argument, or prod when it is not given
NAMESPACE=${1:-prod}
EVERY=${2:-10}
while true; do
  # the newest pod in the list, any pod would do
  # -l = only pods with this label, sorted oldest first, -o name prints pod/<name>, tail keeps the last
  pod=$(kubectl -n "$NAMESPACE" get pods -l app=speed-api --sort-by=.metadata.creationTimestamp -o name | tail -n 1)
  # date +%T = the time as hh:mm:ss
  echo "$(date +%T) killing $pod"
  # --wait=false: do not wait until the pod is really gone, >/dev/null hides kubectl's output
  kubectl -n "$NAMESPACE" delete "$pod" --wait=false >/dev/null
  sleep "$EVERY"
done
