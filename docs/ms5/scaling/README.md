# M5.3 Scaling demo: the API on GKE, by hand and by the autoscaler

Run on 2026-12-08, 15:21–15:40 ET, against the GKE deploy of `main` at 3e61e42, made by the CD
workflow (cluster `scriptcue`, namespace `scriptcue`, public address `http://34.8.220.108`). API
image `api_service:3e61e42`, scorer `v1-vertex`. Each API pod requests 1 CPU and 3 GiB. How the cluster is set up:
[docs/deploy.md](../../deploy.md), "Kubernetes on GKE".

![API pods and their CPU during the demo](timeline.png)

## What was done

1. **Load on 1 pod (load A).** `make k8s-load C=16 T=120`: 16 parallel clients POST one real
   script ([`k8s/load/score.json`](../../../k8s/load/score.json)) to `/v1/score` for 2 minutes,
   through the Ingress, with `ab` (ApacheBench) from a laptop.
2. **Scale to 5 by hand.** `make k8s-scale N=5` ([scale_to_5.txt](scale_to_5.txt): the pods
   before, `kubectl scale`, the pods after).
3. **The same load on 5 pods (load B).**
4. **Scale back to 1 by hand.** `make k8s-scale N=1` ([scale_to_1.txt](scale_to_1.txt)).
5. **Autoscaler.** Applied [`k8s/overlays/gke/hpa.yaml`](../../../k8s/overlays/gke/hpa.yaml)
   (1–5 pods, target 60% average CPU of the request, 2-minute scale-down window), then 10 minutes of
   the same load (load C, `T=600`), then no load until it was back at 1 pod.

All along, [capture.sh](capture.sh) logged the Deployment, the autoscaler, `kubectl top` and
the pods every 10 seconds ([timeline.log](timeline.log)); [plot_timeline.py](plot_timeline.py)
draws the chart above from it. The autoscaler's own events are in
[hpa_events.txt](hpa_events.txt).

**Why `/v1/score`:** scoring (MiniLM + ridge) is the API's own CPU work, about 200 ms per script
on one CPU (one request alone: 0.3 s end to end). It has no per-IP limit and does not call the
model server. `/v1/generate` allows 10 calls a minute per IP and mostly waits on the model server,
so a load test on it would mostly measure 429s and the model server.

## Results

| Run | API pods | Requests | Requests/s | Median | p95 | p99 | Non-2xx |
|---|---|---|---|---|---|---|---|
| A ([load_1pod.txt](load_1pod.txt)) | 1 | 535 | 4.46 | 3.46 s | 4.10 s | 4.53 s | 0 |
| B ([load_5pods.txt](load_5pods.txt)) | 5, by hand | 1,466 | 12.21 | 1.11 s | 2.76 s | 3.32 s | 0 |
| C ([load_hpa.txt](load_hpa.txt)) | 1 → 5, autoscaler, 10 min | 6,286 | 10.48 | 1.22 s | 3.70 s | 4.62 s | 0 |

`ab` reports "Failed requests (Length)" for these runs: it counts every response whose length
differs from the first one, and the bodies differ in `latency_ms`. No run has a `Non-2xx
responses` line, so all 8,287 requests got a 200.

**Scaling by hand**

- `kubectl scale --replicas=5`: the 4 new pods were ready and taking traffic 77 s later
  (15:23:54 → 15:25:12). Ready includes the load balancer's health check: the pods' readiness
  gate (`READINESS GATES 1/1`) only turns true once Google's load balancer sees them healthy.
  Autopilot placed them on the two nodes it already had.
- `kubectl scale --replicas=1`: immediate; 4 pods were `Terminating` within 2 s.
- 5 pods instead of 1: **2.7× the throughput, median latency down 68% (3.46 s → 1.11 s), p95
  down 33%.** Not 5×: alone on its node, the single pod used about 1.55 CPU (Autopilot let it use
  the node's idle CPU above its 1-CPU request); the five pods shared two nodes and got about 1.1
  CPU each (`kubectl top` in timeline.log). Every pod was CPU-bound in both runs, so more pods
  means more scripts scored per second.

**Scaling by the autoscaler** (load C started 15:27:50; times from the 10-second snapshots and,
for the way down, the autoscaler's events)

| Time | Wanted pods | Autoscaler's CPU reading | What happened |
|---|---|---|---|
| 15:28:13 | 2 | 105% / 60% | first reading, 23 s into the load |
| 15:28:36 | 3 | 166% | |
| 15:28:58 | 4 | 208% | |
| 15:29:44 | 5 (max) | 141% | |
| 15:31:05 | 5, all ready | 124% | 3 min 15 s after the load started |
| 15:37:51 | 5 | 107% | load ends |
| 15:40:13 | 2 | 2% | after the 2-minute window of low CPU |
| 15:40:19 | 1 | 2% | back at the minimum |

- It stayed at the maximum: with 16 clients, the CPU reading was still 94–124% at 5 pods, above
  the 60% target. A higher `k8s.hpa.max_replicas` would add more pods (and cost).
- Load C's averages (10.5 requests/s, median 1.22 s) include the first 3 minutes, when fewer
  pods were ready; `ab` reports only totals, not throughput over time.
- Scaling down took 2.5 minutes after the load stopped: the 2-minute window, plus the time until
  the CPU reading dropped.

## Run it again

```bash
make k8s-scale N=1                                   # the API back from 0 (the autoscaler leaves 0 alone)
docs/ms5/scaling/capture.sh > docs/ms5/scaling/timeline.log &   # the log, every 10 s
make k8s-load C=16 T=120                             # load A
make k8s-scale N=5 && make k8s-load C=16 T=120       # by hand, load B
make k8s-scale N=1
kubectl -n scriptcue get hpa,pods -w                 # autoscaler (in another terminal) ...
make k8s-load C=16 T=600                             # ... during load C
make k8s-scale N=0                                   # stop the cost when done
uv run python docs/ms5/scaling/plot_timeline.py      # the chart, from timeline.log and load_*.txt
```

The load files need their first and last lines (`start HH:MM:SS`, `end HH:MM:SS`) for the chart;
this run wrote them with `date` around each `make k8s-load`. Five API pods cost about $0.3/h more
than one while they run.
