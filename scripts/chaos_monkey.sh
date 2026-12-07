#!/usr/bin/env bash
# kills a random api pod every few seconds, to show that the service keeps answering (kubernetes
# starts a new pod and the second replica takes the requests meanwhile)
# usage: sh scripts/chaos_monkey.sh [namespace] [seconds between kills]
NAMESPACE=${1:-prod}
EVERY=${2:-10}
while true; do
  pod=$(kubectl -n "$NAMESPACE" get pods -l app=speed-api -o name | shuf -n 1)
  echo "$(date +%T) killing $pod"
  kubectl -n "$NAMESPACE" delete "$pod" --wait=false >/dev/null
  sleep "$EVERY"
done
