#!/usr/bin/env python3
"""Summarise a soak run: run/analyze.py results/<run>  (writes summary.md there)."""
import glob
import json
import os
import statistics
import sys

run = sys.argv[1]
events = [json.loads(l) for l in open(os.path.join(run, "events.jsonl")) if l.strip()]
phases = [(e["t"], e["name"]) for e in events if e["ev"] == "phase"]


def phase_of(t):
    p = "setup"
    for t0, name in phases:
        if t >= t0:
            p = name
    return p


logs = {}
for path in glob.glob(os.path.join(run, "*.log")):
    name = os.path.basename(path)[:-4]
    recs = []
    for line in open(path, errors="replace"):
        i = line.find("{")
        if i < 0:
            continue
        try:
            recs.append(json.loads(line[i:]))
        except json.JSONDecodeError:
            pass
    logs[name] = recs

out = []
p = out.append
fail = []

# ---- correctness: nothing that passed the check may differ ----------------
corrupt = {n: [r for r in rs if r.get("ev") == "CORRUPT"] for n, rs in logs.items()}
total_corrupt = sum(len(v) for v in corrupt.values())
p(f"# Soak {os.path.basename(run)}\n")
p("## Correctness\n")
p(f"Grains that passed the validity check but held the wrong frame: **{total_corrupt}**")
for n, v in corrupt.items():
    for r in v[:5]:
        p(f"- {n}: {json.dumps(r)}")
if total_corrupt:
    fail.append("corrupt grains")

# ---- per reader, per phase -------------------------------------------------
KEYS = ["dev_ok", "fb_ok", "host_invalid", "overrun", "too_late", "missed"]
p("\n## GPU readers\n")
p("| reader | phase | dev_ok | fb_ok | host_invalid | overrun (caught) | too_late | missed | device % | after frame end p99 max ms |")
p("|---|---|---|---|---|---|---|---|---|---|")
for n in sorted(logs):
    stats = [r for r in logs[n] if r.get("role") == "gpu-reader" and "dev_ok" in r]
    if not stats:
        continue
    for ph in ["baseline", "chaos", "settle"]:
        rs = [r for r in stats if phase_of(r["t"]) == ph]
        if not rs:
            continue
        s = {k: sum(r[k] for r in rs) for k in KEYS}
        tot = s["dev_ok"] + s["fb_ok"] + s["host_invalid"] + s["missed"]
        lat = max((r["end_p99_ms"] for r in rs if r["end_p99_ms"] >= 0), default=-1)
        pct = 100.0 * s["dev_ok"] / tot if tot else 0
        p(f"| {n} | {ph} | {s['dev_ok']} | {s['fb_ok']} | {s['host_invalid']} | {s['overrun']} | {s['too_late']} | {s['missed']} | {pct:.2f} | {lat:.2f} |")
        if ph == "baseline" and n in ("ra1", "ra2", "rb1", "rb2") and (s["missed"] or pct < 99.5):
            fail.append(f"{n} baseline not clean")

# ---- recovery after chaos -----------------------------------------------------
AFFECTS = {
    "kill-agent": ["ra1", "ra2"], "hang-agent": ["ra1", "ra2"], "takeover": ["ra1", "ra2"],
    "term-agent": ["ra1", "ra2"], "kill-host-writer": ["ra1", "ra2"], "kill-gpu-writer": ["rb1", "rb2"],
    "readers-away": ["ra1", "ra2"],
}
p("\n## Recovery after chaos (fast readers back to a full second on the GPU copy)\n")
p("| action | count | recovery p50 s | recovery max s | missed grains in the 15 s after (sum) | never recovered |")
p("|---|---|---|---|---|---|")
by_action = {}
for e in events:
    if e["ev"] != "chaos" or e["action"] not in AFFECTS:
        continue
    for rn in AFFECTS[e["action"]]:
        rs = [r for r in logs.get(rn, []) if "dev_ok" in r and r["t"] > e["t"]]
        rec = next((r["t"] - e["t"] for r in rs if r["dev_ok"] >= 48), None)
        missed = sum(r["missed"] for r in rs if r["t"] <= e["t"] + 15)
        by_action.setdefault(e["action"], []).append((rec, missed))
for a, v in sorted(by_action.items()):
    recs = [r for r, _ in v if r is not None]
    never = sum(1 for r, _ in v if r is None)
    p(f"| {a} | {len(v)} | {statistics.median(recs) if recs else -1:.1f} | {max(recs) if recs else -1:.1f} | {sum(m for _, m in v)} | {never} |")

# ---- host demand ---------------------------------------------------------------
p("\n## Host payload on demand (GPU writer)\n")
fv = [r["invalid_before"] for r in logs.get("hrb", []) if r.get("ev") == "first-valid"]
p(f"Host reader starts: {len(fv)}; invalid grains before the first valid one: {fv}")
gw = [r for r in logs.get("gpuw", []) if "published" in r]
for ph in ["baseline", "chaos", "settle"]:
    rs = [r for r in gw if phase_of(r["t"]) == ph]
    if rs:
        p(f"- {ph}: published {sum(r['published'] for r in rs)}, host valid {sum(r['host_valid'] for r in rs)}, host invalid {sum(r['host_invalid'] for r in rs)}")
hc = [r for r in logs.get("hrb", []) if "valid" in r and "invalid" in r]
p(f"- host reader hrb: valid {sum(r['valid'] for r in hc)}, invalid {sum(r['invalid'] for r in hc)}, missed {sum(r['missed'] for r in hc)}")

# ---- leaks ---------------------------------------------------------------------
p("\n## Resources (first vs last stats line)\n")
p("| process | fds first → last | VRAM seen by it MB first → last |")
p("|---|---|---|")
for n in sorted(logs):
    rs = [r for r in logs[n] if "vram_bytes" in r]
    if len(rs) >= 2:
        p(f"| {n} | - | {rs[0]['vram_bytes'] / 1048576:.0f} → {rs[-1]['vram_bytes'] / 1048576:.0f} (max {max(r['vram_bytes'] for r in rs) / 1048576:.0f}) |")
g = [(e["t"], e["mem_mb"]) for e in events if e["ev"] == "gpu"]
for ph in ["baseline", "settle"]:
    v = [m for t, m in g if phase_of(t) == ph]
    if v:
        p(f"- nvidia-smi memory.used in {ph}: min {min(v)} MB, max {max(v)} MB")
left = open(os.path.join(run, "leftover.txt")).read().strip().splitlines() if os.path.exists(os.path.join(run, "leftover.txt")) else []
p(f"- state left in .mxl-gpu after the run: {len(left)} paths")

# ---- agent events ----------------------------------------------------------------
p("\n## Notable events\n")
for n in sorted(logs):
    kinds = {}
    for r in logs[n]:
        if "ev" in r:
            kinds[r["ev"]] = kinds.get(r["ev"], 0) + 1
    if kinds:
        p(f"- {n}: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
reg = [r for rs in logs.values() for r in rs if r.get("ev") == "register-failed"]
if reg:
    p(f"- read-only registration failed: {reg[0].get('err')} (agent fell back to staging copies)")

p("\n## Verdict\n")
p("PASS" if not fail else "FAIL: " + "; ".join(sorted(set(fail))))
open(os.path.join(run, "summary.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
