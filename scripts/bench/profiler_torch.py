#!/usr/bin/env python3
"""Measure torch.profiler's overhead on the training step that `profile_overhead` measures.

  profiler_torch.py [--device cpu|cuda] [--form per-sample|batched] [--steps N] [--reps N]
                    [--warmup N] [--settle N] [--first-rep N] [--modes a,b,...] [--threads N]
                    [--export] [--out FILE]

The step is the quickstart MLP of TorchLean (Linear 2-8, ReLU, Linear 8-1), trained with Adam at
learning rate 0.03 on the mean squared error of the 25 grid samples of `profile_train`. With
`--form per-sample`, the default, a step copies the batch from host memory and runs one forward
and backward pass per sample, accumulating the mean gradient, as TorchLean's batch step does; with
`--form batched` it runs one forward and backward pass over the batch.

Blocks of `--steps` steps run under one mode each (`modes`): without the profiler, or under
`torch.profiler.profile` with the activities and options the mode names. Each repetition runs
every mode once, starting one mode later than the repetition before, after unprofiled warmup steps
and with `--settle` unprofiled steps before every block; `--first-rep N` numbers the repetitions
from `N`, so that repetitions run as separate processes alternating with `profile_overhead`'s
rotate as one run's do. For every block the script keeps the time of each step (the step and
`prof.step()`), the time of the loop (with a final device synchronization on CUDA), the time of
the whole block (starting and stopping the profiler and `key_averages()`, the rows of the table,
included), the profiler's events, how many of them are on the device, and the recorded steps,
and with `--export` the time and bytes of `export_chrome_trace` into a fresh temporary directory,
removed afterwards (not under a schedule, whose captures are handed to `on_trace_ready` during the
steps). On CUDA one step is profiled with
the CUDA activity before anything else (`prime`), and a block with the CUDA activity that records
no device event counts as an issue. It writes the same JSON as `torchlean profile_overhead --out
FILE`, which `profiler_compare.py` reads.

No trace handler for TensorBoard, no server and no compiled code are used: the profiler records in
process and the results stay in memory until the script writes them.
"""

import argparse
import json
import os
import platform
import shutil
import sys
import tempfile
import time

import torch
from torch.profiler import ProfilerAction, ProfilerActivity, profile, schedule

SCHEDULE = {"wait": 1, "warmup": 1, "active": 3}


def modes(cuda):
    """The modes as (name, description, keyword arguments of `profile`), unprofiled first.

    The CUDA activity (CUPTI's kernel and memcpy records) is offered only on a CUDA device.
    """
    cpu = [ProfilerActivity.CPU]
    both = cpu + [ProfilerActivity.CUDA]
    rows = [
        ("none", "no profiler", None),
        ("cpu", "CPU activity", {"activities": cpu}),
        ("cpu-shapes", "CPU activity, record_shapes", {"activities": cpu, "record_shapes": True}),
        ("cpu-full", "CPU activity, record_shapes, profile_memory, with_flops",
         {"activities": cpu, "record_shapes": True, "profile_memory": True, "with_flops": True}),
    ]
    if cuda:
        rows += [
            ("cuda", "CPU and CUDA activities", {"activities": both}),
            ("cuda-full", "CPU and CUDA activities, record_shapes, profile_memory, with_flops",
             {"activities": both, "record_shapes": True, "profile_memory": True,
              "with_flops": True}),
        ]
    default = both if cuda else cpu
    rows.append(("scheduled",
                 "{} activities, record_shapes, schedule(wait=1, warmup=1, active=3)".format(
                     "CPU and CUDA" if cuda else "CPU"),
                 {"activities": default, "record_shapes": True}))
    return rows


def grid():
    """The 25 inputs and targets of `profile_train`: x = (i / 5 / 2 - 1, i % 5 / 2 - 1)."""
    xs = [[(i // 5) / 2 - 1, (i % 5) / 2 - 1] for i in range(25)]

    def target(x):
        relu = lambda v: max(v, 0.0)
        return [0.8 * relu(x[0] + x[1]) - 0.4 * relu(x[1] - x[0]) + 0.2]

    return (torch.tensor(xs, dtype=torch.float32),
            torch.tensor([target(x) for x in xs], dtype=torch.float32))


def make_step(device, form):
    """The training step: a function of no arguments, with its model and optimizer."""
    torch.manual_seed(3)
    model = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.ReLU(),
                                torch.nn.Linear(8, 1)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    xs, ys = grid()
    n = xs.shape[0]

    def per_sample():
        x, y = xs.to(device), ys.to(device)
        opt.zero_grad(set_to_none=True)
        for k in range(n):
            loss = torch.nn.functional.mse_loss(model(x[k]), y[k]) / n
            loss.backward()
        opt.step()

    def batched():
        x, y = xs.to(device), ys.to(device)
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(model(x), y).backward()
        opt.step()

    return per_sample if form == "per-sample" else batched


def median(xs):
    """The median of a nonempty list by nearest rank, as `profile_overhead` takes it."""
    s = sorted(xs)
    return s[max(0, (len(s) + 1) // 2 - 1)]


def action_name(a):
    """The name of a schedule's action, as `profile_overhead` writes it."""
    return {ProfilerAction.NONE: "skip", ProfilerAction.WARMUP: "warmup",
            ProfilerAction.RECORD: "record", ProfilerAction.RECORD_AND_SAVE: "save"}[a]


def counts(events):
    """The number of events and the number of them on a CUDA device (kernels, copies)."""
    return len(events), sum(e.device_type == torch.autograd.DeviceType.CUDA for e in events)


def prime(step):
    """Profile one step with the CUDA activity before anything else is profiled.

    The first profiling session of a process decides whether Kineto starts CUPTI: after a session
    with the CPU activity alone, later sessions with the CUDA activity record no CUDA event
    (torch 2.13.0+cu130). Every block with the CUDA activity checks that it recorded some.
    """
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]):
        step()
        torch.cuda.synchronize()


def block(step, mode, rep, steps, export, cuda):
    """Run `step` `steps` times under `mode`, repetition `rep`, and measure the block."""
    name, _, kwargs = mode
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    times = []
    out = {"mode": name, "rep": rep, "issues": 0}
    captures = []

    def loop(prof):
        start = time.monotonic_ns()
        for _ in range(steps):
            before = time.monotonic_ns()
            step()
            if prof is not None:
                prof.step()
            times.append(time.monotonic_ns() - before)
        sync()
        return time.monotonic_ns() - start

    sync()
    start = time.monotonic_ns()
    if kwargs is None:
        out["loop_ns"] = loop(None)
        prof = None
    else:
        kw = dict(kwargs)
        if name == "scheduled":
            sched = schedule(**SCHEDULE)
            kw["schedule"] = sched
            kw["on_trace_ready"] = lambda p: captures.append(
                (len(p.key_averages()), counts(p.events())))
            actions = [action_name(sched(k)) for k in range(steps)]
            out["actions"] = actions
        prof = profile(**kw)
        prof.start()
        out["loop_ns"] = loop(prof)
        prof.stop()
        if name != "scheduled":
            prof.key_averages()
    out["total_ns"] = time.monotonic_ns() - start
    out["step_ns"] = times
    if prof is None:
        out.update(events=0, device_events=0, recorded_steps=0, captures=0)
    elif name == "scheduled":
        out.update(events=sum(e for _, (e, _) in captures),
                   device_events=sum(d for _, (_, d) in captures),
                   recorded_steps=sum(a in ("record", "save") for a in out["actions"]),
                   captures=len(captures))
    else:
        events, device = counts(prof.events())
        out.update(events=events, device_events=device, recorded_steps=steps, captures=1)
        if export:
            d = tempfile.mkdtemp(prefix="profiler-torch-")
            try:
                path = os.path.join(d, "trace.json")
                t = time.monotonic_ns()
                prof.export_chrome_trace(path)
                out["export_ns"] = time.monotonic_ns() - t
                out["export_bytes"] = os.path.getsize(path)
            finally:
                shutil.rmtree(d)
    if kwargs is not None and ProfilerActivity.CUDA in kwargs["activities"] and \
            out["device_events"] == 0:
        out["issues"] += 1
    return out


def main():
    """Parse the flags, measure every selected mode and write the JSON."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--form", choices=["per-sample", "batched"], default="per-sample")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--settle", type=int, default=5)
    ap.add_argument("--first-rep", type=int, default=0,
                    help="the number of the first repetition, which sets its first mode")
    ap.add_argument("--modes", help="modes to run, separated by commas (none always runs)")
    ap.add_argument("--threads", type=int, default=1, help="torch's intra-op threads (at most 8)")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    if not 1 <= args.threads <= 8:
        ap.error("--threads must be between 1 and 8")
    if args.steps < 1 or args.reps < 1 or args.first_rep < 0:
        ap.error("--steps and --reps must be positive and --first-rep not negative")
    cuda = args.device == "cuda"
    if cuda and not torch.cuda.is_available():
        ap.error("no CUDA device is visible")
    torch.set_num_threads(args.threads)
    ms = modes(cuda)
    if args.modes:
        names = args.modes.split(",")
        unknown = [n for n in names if n not in {m[0] for m in ms}]
        if unknown:
            ap.error("no mode {}".format(", ".join(unknown)))
        ms = [m for m in ms if m[0] == "none" or m[0] in names]
    step = make_step(torch.device("cuda:0" if cuda else "cpu"), args.form)
    if cuda:
        prime(step)
    for _ in range(args.warmup):
        step()
    blocks = []
    for rep in range(args.first_rep, args.first_rep + args.reps):
        k = rep % len(ms)
        for mode in ms[k:] + ms[:k]:
            for _ in range(args.settle):
                step()
            blocks.append(block(step, mode, rep, args.steps, args.export, cuda))
    base = median(median(b["step_ns"]) for b in blocks
                             if b["mode"] == "none")
    print("mode         median µs   overhead   events/step")
    for name, _, _ in ms:
        bs = [b for b in blocks if b["mode"] == name]
        med = median(median(b["step_ns"]) for b in bs)
        rec = sum(b["recorded_steps"] for b in bs)
        per = "-" if rec == 0 else str(sum(b["events"] for b in bs) // rec)
        print("{:12} {:9.2f}   {:7.1f}%   {}".format(name, med / 1000,
                                                    100 * (med - base) / base, per))
    if args.out:
        doc = {
            "tool": "torch", "torch": torch.__version__, "python": platform.python_version(),
            "target": platform.machine() + "-" + sys.platform,
            "device": args.device, "replay": False, "form": args.form, "threads": args.threads,
            "workload": "quickstart MLP 2-8-1, Adam, {} step of 25 samples".format(args.form),
            "steps": args.steps, "reps": args.reps, "warmup": args.warmup,
            "settle": args.settle, "first_rep": args.first_rep,
            "modes": [{"name": n, "about": a} for n, a, _ in ms],
            "blocks": blocks,
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(doc, f, separators=(",", ":"))
            f.write("\n")
        print("{} blocks written to {}".format(len(blocks), args.out))


if __name__ == "__main__":
    main()
