"""
plot_timeline.py - draws the M5.3 scaling demo from its logs (docs/ms5/scaling/README.md)

Purpose: one picture of the demo: how many API pods were ready, their average CPU (share of the
         1-CPU request) and the autoscaler's 60% target over time, with the load windows shaded.
Inputs:  timeline.log (capture.sh: deployment, autoscaler, `kubectl top`, pods every 10 s) and
         load_*.txt (first line "start HH:MM:SS", last line "end HH:MM:SS"), in this folder
Outputs: timeline.png in this folder
Run:     uv run python docs/ms5/scaling/plot_timeline.py
"""

import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window, only the PNG
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
LOADS = {"load_1pod.txt": "load, 1 pod", "load_5pods.txt": "load, 5 pods by hand",
         "load_hpa.txt": "load, autoscaler on"}


def clock(text: str) -> datetime:
    return datetime.strptime(text, "%H:%M:%S")


# ---- 1. parse the snapshots: time, ready pods, average CPU, autoscaler reading ----------------
def parse_timeline(path: Path) -> list[dict]:
    snaps = []
    for block in path.read_text().split("=== ")[1:]:
        lines = block.strip().splitlines()
        snap = {"t": clock(lines[0].strip()), "ready": 0, "cpu_m": [], "hpa": None}
        for line in lines[1:]:
            cols = line.split()
            if cols[:1] == ["api-service"] and re.fullmatch(r"\d+/\d+", cols[1]):
                snap["ready"] = int(cols[1].split("/")[0])          # deployment: READY x/y
            elif "Deployment/api-service" in line:
                found = re.search(r"cpu: (\d+)%", line)               # autoscaler: cpu: 105%/60%
                snap["hpa"] = int(found[1]) if found else None
            elif len(cols) == 3 and cols[1].endswith("m"):
                snap["cpu_m"].append(int(cols[1][:-1]))               # kubectl top: millicores
        snaps.append(snap)
    return snaps


def load_windows() -> list[tuple[str, datetime, datetime]]:
    windows = []
    for name, label in LOADS.items():
        path = HERE / name
        if path.exists():
            lines = path.read_text().strip().splitlines()
            windows.append((label, clock(lines[0].split()[1]), clock(lines[-1].split()[1])))
    return windows


# ---- 2. draw: pods on top, CPU below, the load windows shaded on both --------------------------
def main() -> None:
    snaps = parse_timeline(HERE / "timeline.log")
    t = [s["t"] for s in snaps]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    top.step(t, [s["ready"] for s in snaps], where="post", color="#1f5f8b", lw=2)
    top.set_ylabel("ready API pods")
    top.set_ylim(0, 6)
    # average CPU per pod as a share of the 1-CPU request (what the autoscaler compares to 60%)
    avg = [sum(s["cpu_m"]) / len(s["cpu_m"]) / 10 if s["cpu_m"] else None for s in snaps]
    bottom.plot(t, avg, color="#b5523b", lw=1.5, label="average CPU per pod (kubectl top)")
    bottom.plot(t, [s["hpa"] for s in snaps], color="#333333", lw=0, marker=".",
                label="autoscaler's reading")
    bottom.axhline(60, color="#333333", ls="--", lw=1, label="autoscaler target 60%")
    bottom.set_ylabel("% of the 1-CPU request")
    bottom.legend(loc="upper left", fontsize=8)
    for label, start, end in load_windows():
        for ax in (top, bottom):
            ax.axvspan(start, end, color="#e8e2c8", alpha=0.6, lw=0)
        top.text(start, 5.5, " " + label, fontsize=8, va="center")
    bottom.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    bottom.set_xlabel("time (ET, 2026-12-08)")
    fig.suptitle("ScriptCue API on GKE: scaling by hand, then by the autoscaler")
    fig.tight_layout()
    fig.savefig(HERE / "timeline.png", dpi=120)
    print(f"wrote {HERE / 'timeline.png'}")


if __name__ == "__main__":
    main()
