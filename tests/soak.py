#!/usr/bin/env python3
"""Reliability soak of mxl-gpu (agent, libmxl-gpu, mxl-gpu-test): every component in its own
container (own PID namespace, no network), one MXL domain on a tmpfs bind
mount, then a baseline phase and a chaos phase (kills, hangs, takeover,
restarts). No NMOS anywhere. Results go to results/<run>/.

    run/soak.py --baseline-min 5 --chaos-min 30 [--image mxg-spike] [--seed 1]
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

HOST_FLOW = "5fbec3b1-1b0f-417d-9059-8b94a4710001"  # host writer (DeckLink-like)
GPU_FLOW = "5fbec3b1-1b0f-417d-9059-8b94a4710002"   # GPU writer

ap = argparse.ArgumentParser()
ap.add_argument("--image", default="mxl-gpu-agent")
ap.add_argument("--domain-host", default="/dev/shm/mxg")
ap.add_argument("--baseline-min", type=float, default=5)
ap.add_argument("--chaos-min", type=float, default=30)
ap.add_argument("--chaos-every", type=float, nargs=2, default=[4, 12])
ap.add_argument("--seed", type=int, default=int(time.time()))
ap.add_argument("--out", default=None)
ap.add_argument("--sudo", default="sudo")
args = ap.parse_args()

rnd = random.Random(args.seed)
run_id = time.strftime("%Y%m%d-%H%M%S")
out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", run_id)
os.makedirs(out, exist_ok=True)
events = open(os.path.join(out, "events.jsonl"), "a")
DOCKER = ([args.sudo] if args.sudo else []) + ["docker"]


def ev(kind, **kw):
    rec = {"t": round(time.time(), 3), "ev": kind, **kw}
    events.write(json.dumps(rec) + "\n")
    events.flush()
    print(json.dumps(rec), flush=True)


def sh(*cmd, check=False):
    return subprocess.run(list(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=check)


def docker(*a, check=False):
    return sh(*DOCKER, *a, check=check)


# name -> (gpu?, mxg args)
COMPONENTS = {
    "hostw": (False, ["host-writer", "--flow", HOST_FLOW]),
    "gpuw": (True, ["gpu-writer", "--flow", GPU_FLOW]),
    "agent1": (True, ["agent"]),
    "agent2": (True, ["agent"]),  # only during takeover / contention events
    # readers of the host flow's GPU copy (filled by an agent)
    "ra1": (True, ["gpu-reader", "--flow", HOST_FLOW, "--offset", "1"]),
    "ra2": (True, ["gpu-reader", "--flow", HOST_FLOW, "--offset", "2"]),
    # readers of the GPU writer's own copy
    "rb1": (True, ["gpu-reader", "--flow", GPU_FLOW, "--offset", "1"]),
    "rb2": (True, ["gpu-reader", "--flow", GPU_FLOW, "--offset", "2"]),
    # slow consumers at the edge of the 8-slot ring: overruns must be caught
    "rsa": (True, ["gpu-reader", "--flow", HOST_FLOW, "--offset", "6", "--hold-us", "15000"]),
    "rsb": (True, ["gpu-reader", "--flow", GPU_FLOW, "--offset", "6", "--hold-us", "15000"]),
    # plain core readers: the host flow always, the GPU flow toggled (host demand)
    "hra": (False, ["host-reader", "--flow", HOST_FLOW]),
    "hrb": (False, ["host-reader", "--flow", GPU_FLOW]),
}
BASE_SET = ["hostw", "gpuw", "agent1", "ra1", "ra2", "rb1", "rb2", "rsa", "rsb", "hra"]


def cname(n):
    return f"mxg-{n}"


def create(n):
    gpu, cmd = COMPONENTS[n]
    a = ["run", "-d", "--name", cname(n), "--label", "mxg-spike=1", "--init", "--network", "none",
         "--user", "1000:1000", "-v", f"{args.domain_host}:/mxg"]
    if gpu:
        a += ["--runtime", "nvidia", "--gpus", "all", "-e", "NVIDIA_DRIVER_CAPABILITIES=compute,utility"]
    if cmd[0] == "agent":
        a += [args.image] + cmd[1:] + ["--domain", "/mxg", "--stats-s", "1"]
    else:
        a += ["--entrypoint", "/opt/mxl-gpu/bin/mxl-gpu-test", args.image] + cmd + ["--domain", "/mxg", "--name", n]
    r = docker(*a)
    if r.returncode != 0:
        print(r.stdout, file=sys.stderr)
        raise SystemExit(f"cannot start {n}")


def start(n):
    docker("start", cname(n))


def kill(n, sig="KILL"):
    docker("kill", "-s", sig, cname(n))


def running(n):
    r = docker("inspect", "-f", "{{.State.Running}}", cname(n))
    return r.stdout.strip() == "true"


def cleanup():
    ids = docker("ps", "-aq", "--filter", "label=mxg-spike=1").stdout.split()
    if ids:
        docker("rm", "-f", *ids)


def sample_gpu():
    r = sh("nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits")
    try:
        mem, util = [x.strip() for x in r.stdout.strip().split(",")]
        ev("gpu", mem_mb=int(mem), util=int(util))
    except Exception:
        pass


def collect():
    for n in COMPONENTS:
        r = docker("logs", "-t", cname(n))
        if r.returncode == 0:
            with open(os.path.join(out, f"{n}.log"), "w") as f:
                f.write(r.stdout)
    r = sh(*( [args.sudo] if args.sudo else []), "find", args.domain_host + "/.mxl-gpu", "-maxdepth", "3")
    with open(os.path.join(out, "leftover.txt"), "w") as f:
        f.write(r.stdout)


# ---- chaos actions -------------------------------------------------------

def act_kill_agent():
    kill("agent1")
    gap = rnd.uniform(0, 3)
    ev("chaos", action="kill-agent", gap_s=round(gap, 2))
    time.sleep(gap)
    start("agent1")


def act_hang_agent():
    d = rnd.uniform(0.3, 2.0)
    docker("pause", cname("agent1"))
    ev("chaos", action="hang-agent", for_s=round(d, 2))
    time.sleep(d)
    docker("unpause", cname("agent1"))


def act_takeover():
    # a second agent races for the same copies, then the first one dies
    start("agent2")
    time.sleep(rnd.uniform(1, 4))
    kill("agent1")
    ev("chaos", action="takeover", by="agent2")
    time.sleep(rnd.uniform(5, 10))
    start("agent1")
    time.sleep(rnd.uniform(1, 3))
    kill("agent2", "TERM")
    ev("chaos", action="takeover-end")


def act_term_agent():
    kill("agent1", "TERM")
    ev("chaos", action="term-agent")
    time.sleep(rnd.uniform(0.5, 2))
    start("agent1")


def act_kill_reader():
    n = rnd.choice(["ra1", "ra2", "rb1", "rb2", "rsa", "rsb"])
    kill(n)
    gap = rnd.uniform(0, 2)
    ev("chaos", action="kill-reader", reader=n, gap_s=round(gap, 2))
    time.sleep(gap)
    start(n)


def act_all_readers_away():
    # every reader of the host flow's copy goes: the agent must free it, then refill
    ns = ["ra1", "ra2", "rsa"]
    for n in ns:
        kill(n)
    gap = rnd.uniform(1.5, 4)
    ev("chaos", action="readers-away", flow="host", gap_s=round(gap, 2))
    time.sleep(gap)
    for n in ns:
        start(n)


def act_kill_gpuw():
    kill("gpuw")
    gap = rnd.uniform(0, 2)
    ev("chaos", action="kill-gpu-writer", gap_s=round(gap, 2))
    time.sleep(gap)
    start("gpuw")


def act_kill_hostw():
    kill("hostw")
    gap = rnd.uniform(0, 2)
    ev("chaos", action="kill-host-writer", gap_s=round(gap, 2))
    time.sleep(gap)
    start("hostw")


def act_toggle_host_reader():
    if running("hrb"):
        kill("hrb", "TERM")
        ev("chaos", action="host-reader-off")
    else:
        start("hrb")
        ev("chaos", action="host-reader-on")


ACTIONS = [
    (act_kill_agent, 3), (act_hang_agent, 2), (act_takeover, 1), (act_term_agent, 1),
    (act_kill_reader, 3), (act_all_readers_away, 1), (act_kill_gpuw, 2), (act_kill_hostw, 1),
    (act_toggle_host_reader, 3),
]


def main():
    cleanup()
    sh(*( [args.sudo] if args.sudo else []), "rm", "-rf", args.domain_host)
    sh(*( [args.sudo] if args.sudo else []), "install", "-d", "-o", "1000", "-g", "1000", "-m", "2775", args.domain_host)
    ev("run", seed=args.seed, baseline_min=args.baseline_min, chaos_min=args.chaos_min, image=args.image)
    try:
        for n in COMPONENTS:
            create(n)
            if n not in BASE_SET:
                docker("stop", "-t", "2", cname(n))
            time.sleep(0.3)
        ev("phase", name="baseline")
        t_end = time.time() + args.baseline_min * 60
        while time.time() < t_end:
            sample_gpu()
            time.sleep(5)
        ev("phase", name="chaos")
        t_end = time.time() + args.chaos_min * 60
        next_gpu = 0
        while time.time() < t_end:
            fn = rnd.choices([a for a, _ in ACTIONS], weights=[w for _, w in ACTIONS])[0]
            fn()
            wait = rnd.uniform(*args.chaos_every)
            stop_at = time.time() + wait
            while time.time() < stop_at:
                if time.time() > next_gpu:
                    sample_gpu()
                    next_gpu = time.time() + 5
                time.sleep(0.5)
        # settle: everything back up, steady state again
        for n in BASE_SET:
            if not running(n):
                start(n)
        if running("agent2"):
            kill("agent2", "TERM")
        ev("phase", name="settle")
        for _ in range(6):
            sample_gpu()
            time.sleep(5)
        ev("phase", name="end")
    finally:
        for n in COMPONENTS:
            kill(n, "TERM")
        time.sleep(2)
        collect()
        cleanup()
        print("results:", os.path.abspath(out))


main()
