#!/bin/bash
# capture.sh - the M5.3 scaling demo's log: what the API on GKE looks like every 10 seconds
#
# Purpose: one timestamped snapshot every 10 s of the api-service Deployment (ready / wanted
#          pods), its autoscaler (CPU reading / target, replicas), each pod's CPU and memory
#          (`kubectl top`) and the pods themselves, for docs/ms5/scaling/README.md and
#          plot_timeline.py. Runs until stopped (Ctrl-C).
# Inputs:  env KUBECTL (default: kubectl on the GKE context from `make k8s-cluster`),
#          env NS (default scriptcue = k8s.namespace in config/pipeline.yaml)
# Outputs: the snapshots on stdout, e.g. into timeline.log
# Run:     docs/ms5/scaling/capture.sh > docs/ms5/scaling/timeline.log
KUBECTL="${KUBECTL:-kubectl --context=gke_scriptcue-ac215_us-central1_scriptcue}"
NS="${NS:-scriptcue}"
K="$KUBECTL -n $NS"

while true; do
  echo "=== $(date +%H:%M:%S)"
  $K get deployment api-service --no-headers 2>&1        # NAME READY UP-TO-DATE AVAILABLE AGE
  $K get hpa api-service --no-headers 2>/dev/null         # absent until hpa.yaml is applied
  $K top pods -l app=api-service --no-headers 2>&1        # NAME CPU(millicores) MEMORY
  $K get pods -l app=api-service --no-headers 2>&1        # NAME READY STATUS RESTARTS AGE
  sleep 10
done
