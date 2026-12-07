#!/usr/bin/env bash
# kills one api pod every few seconds, to show that the service keeps answering (kubernetes
# starts a new pod and the other replica takes the requests meanwhile)
# usage: sh scripts/chaos_monkey.sh [namespace] [seconds between kills]
NAMESPACE=${1:-prod}
EVERY=${2:-10}
while true; do
  # the newest pod in the list, any pod would do
  pod=$(kubectl -n "$NAMESPACE" get pods -l app=speed-api --sort-by=.metadata.creationTimestamp -o name | tail -n 1)
  echo "$(date +%T) killing $pod"
  kubectl -n "$NAMESPACE" delete "$pod" --wait=false >/dev/null
  sleep "$EVERY"
done
