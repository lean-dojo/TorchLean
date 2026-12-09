#!/usr/bin/env python3
"""Tabulate profiler overhead measurements and compare TorchLean's profiler with torch's.

  profiler_compare.py FILE... [--md OUT.md] [--json OUT.json]

Each FILE is the JSON of `torchlean profile_overhead --out FILE` or of
`scripts/bench/profiler_torch.py --out FILE`: blocks of steps, each under one mode, with the
time of every step. Files of the same tool, version, platform, device, form and block length are
one measurement: their blocks are merged, so that repetitions run as separate processes (each with
its own `--first-rep`), alternating between the two tools, read as one run. A repetition number
may appear in only one file of a measurement.

Modes that a file marks `same_as` another (TorchLean's device timings on the CPU, where no session
takes marks or synchronizes) run the same code as that one: their blocks are pooled into its row,
and the row gives the range of the pooled modes' medians, which measures the noise of the machine.

For each measurement and row the script gives, over its blocks:

- the median step time (the median over blocks of each block's median) and the median 95th
  percentile;
- the overhead, paired by repetition: each block's median step time minus that of the unprofiled
  block `none` of its repetition, in microseconds per step and in percent, as the median over the
  blocks and their range;
- the events recorded per recorded step, and the overhead per event (each block's paired overhead
  over its events per step), the figure that compares profilers recording different events;
- the end-to-end cost per event: the block's loop time over that of its repetition's unprofiled
  loop, plus the time outside its steps (starting, stopping and summarizing the captures,
  `total_ns - loop_ns`) and the export time, over the events it stored;
- the time outside the steps, the export time and bytes per event when the file has them, and the
  issues;
- under a schedule, the median step time of each action (skip, warmup, record, save), which shows
  what opening and saving a capture costs the step that does it.

Then, for every TorchLean measurement and torch measurement of the same device, a table of the
pairs of modes in `PAIRS`, which record comparable things. The output is Markdown, printed and
written with `--md`; `--json` writes the same numbers. The numbers hold for the measured runs only.
"""

import argparse
import json
import sys

# Modes of the two tools that record comparable things: what they record, the TorchLean mode and
# the torch modes, the first one the torch file has being used. torch's defaults (`profile()` with
# no arguments) are the CPU and CUDA activities on a CUDA device and the CPU activity otherwise.
PAIRS = [
    ("host spans of every step, phase and operator, with shapes", "host", ["cpu-shapes"]),
    ("the defaults of each", "phase", ["cuda", "cpu"]),
    ("device time of every operator, against CUPTI's kernel records", "op", ["cuda"]),
    ("everything each records", "op", ["cuda-full", "cpu-full"]),
    ("a schedule of wait 1, warmup 1, active 3", "scheduled", ["scheduled"]),
]

# What makes two files one measurement.
KEY = ("tool", "lean", "torch", "target", "device", "replay", "form", "steps")


def nearest_rank(xs, p):
    """The `p`-th percentile of a nonempty list by nearest rank, as `profile_overhead` takes it."""
    s = sorted(xs)
    return s[max(0, min(len(s) - 1, -(-p * len(s) // 100) - 1))]


def median(xs):
    """The median of a nonempty list by nearest rank: the lower middle one for an even length."""
    return nearest_rank(xs, 50)


def merge(docs):
    """The measurements of `docs`, a list of (path, doc): the docs with equal `KEY` fields merged,
    in the order of their first file, with their paths. Raises `ValueError` when a repetition
    number appears in two files of one measurement."""
    groups = {}
    for path, doc in docs:
        key = tuple(json.dumps(doc.get(k)) for k in KEY)
        if key not in groups:
            groups[key] = ([path], dict(doc, blocks=list(doc["blocks"]),
                                        modes=list(doc["modes"])))
            continue
        paths, into = groups[key]
        seen = {b["rep"] for b in into["blocks"]}
        clash = seen & {b["rep"] for b in doc["blocks"]}
        if clash:
            raise ValueError("{}: repetition {} is in another file too".format(path, min(clash)))
        paths.append(path)
        into["blocks"] += doc["blocks"]
        into["reps"] += doc["reps"]
        names = {m["name"] for m in into["modes"]}
        into["modes"] += [m for m in doc["modes"] if m["name"] not in names]
    return [(paths, doc) for paths, doc in groups.values()]


def spread(xs):
    """The median, minimum and maximum of a list, or `None` for an empty one."""
    return (median(xs), min(xs), max(xs)) if xs else None


def mode_stats(doc):
    """The statistics of every row of one measurement, by name, in the file's order, and the row of
    every mode name (a pooled mode's row is that of the mode it is `same_as`)."""
    blocks = doc["blocks"]
    row = {m["name"]: m.get("same_as", m["name"]) for m in doc["modes"]}
    base = {b["rep"]: b for b in blocks if b["mode"] == "none"}
    stats = {}
    for m in doc["modes"]:
        name = row[m["name"]]
        if name != m["name"]:
            continue
        members = [n for n, r in row.items() if r == name]
        bs = [b for b in blocks if row.get(b["mode"]) == name]
        if not bs:
            continue
        medians = [median(b["step_ns"]) for b in bs]
        recorded = sum(b["recorded_steps"] for b in bs)
        events = sum(b["events"] for b in bs)
        over, pct, per, e2e = [], [], [], []
        for b in bs:
            n = base.get(b["rep"])
            if n is None or b is n:
                continue
            nm = median(n["step_ns"])
            d = median(b["step_ns"]) - nm
            over.append(d)
            pct.append(100 * d / nm)
            if b["recorded_steps"] and b["events"]:
                per.append(d / (b["events"] / b["recorded_steps"]))
                extra = (b["loop_ns"] - n["loop_ns"] * len(b["step_ns"]) / len(n["step_ns"]) +
                         b["total_ns"] - b["loop_ns"] + b.get("export_ns", 0))
                e2e.append(extra / b["events"])
        s = {
            "about": m["about"],
            "modes": members,
            "blocks": len(bs),
            "median_ns": median(medians),
            "p95_ns": median([nearest_rank(b["step_ns"], 95) for b in bs]),
            "events_per_step": events / recorded if recorded else 0.0,
            "outside_ns": median([b["total_ns"] - b["loop_ns"] for b in bs]),
            "issues": sum(b["issues"] for b in bs),
            "overhead_ns": spread(over),
            "overhead_pct": spread(pct),
            "overhead_ns_per_event": spread(per),
            "end_to_end_ns_per_event": spread(e2e),
        }
        if len(members) > 1:
            s["member_medians_ns"] = {
                k: median([median(b["step_ns"]) for b in bs if b["mode"] == k])
                for k in members if any(b["mode"] == k for b in bs)}
        exported = [b for b in bs if "export_ns" in b]
        if exported and events:
            s["export_ns_per_event"] = (sum(b["export_ns"] for b in exported) /
                                        sum(b["events"] for b in exported))
            s["export_bytes_per_event"] = (sum(b["export_bytes"] for b in exported) /
                                           sum(b["events"] for b in exported))
        if any("actions" in b for b in bs):
            by = {}
            for b in bs:
                for a, t in zip(b.get("actions", []), b["step_ns"]):
                    by.setdefault(a, []).append(t)
            s["by_action_ns"] = {a: median(ts) for a, ts in by.items()}
        stats[name] = s
    return stats, row


def label(doc):
    """A short name for a measurement: its tool, version, device and workload form."""
    version = doc.get("lean") if doc["tool"] == "torchlean" else doc.get("torch")
    extra = " replay" if doc.get("replay") else ""
    form = " " + doc["form"] if "form" in doc else ""
    return "{} {} on {}{}{}".format(doc["tool"], version, doc["device"], extra, form)


def us(ns):
    """Nanoseconds as microseconds with two decimals, or a dash."""
    return "-" if ns is None else "{:.2f}".format(ns / 1000)


def cell(sp, fmt):
    """A spread as `median (min to max)` in the format `fmt`, or a dash."""
    if sp is None:
        return "-"
    m, lo, hi = (fmt(x) for x in sp)
    return m if lo == hi else "{} ({} to {})".format(m, lo, hi)


def as_us(x):
    """Nanoseconds as microseconds, signed, with one decimal."""
    return "{:.1f}".format(x / 1000)


def as_pct(x):
    """A percentage with one decimal."""
    return "{:.1f}%".format(x)


def as_ns(x):
    """Nanoseconds, rounded."""
    return "{:.0f}".format(x)


def mode_table(doc, stats):
    """The Markdown table of one measurement."""
    lines = [
        "### {}".format(label(doc)),
        "",
        "{} steps per block, {} repetitions; {}. Overhead columns: the median over blocks, and "
        "the range, of each block against its repetition's unprofiled block.".format(
            doc["steps"], doc["reps"], doc["workload"]),
        "",
        "| mode | blocks | median µs | p95 µs | overhead µs | overhead | events/step | ns/event "
        "| end-to-end ns/event | outside ms | export ns/event | export B/event | issues |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in stats.items():
        cells = [
            " = ".join(s["modes"]), s["blocks"], us(s["median_ns"]), us(s["p95_ns"]),
            cell(s["overhead_ns"], as_us), cell(s["overhead_pct"], as_pct),
            "{:.1f}".format(s["events_per_step"]) if s["events_per_step"] else "-",
            cell(s["overhead_ns_per_event"], as_ns), cell(s["end_to_end_ns_per_event"], as_ns),
            "{:.2f}".format(s["outside_ns"] / 1e6),
            "{:.0f}".format(s["export_ns_per_event"]) if "export_ns_per_event" in s else "-",
            "{:.0f}".format(s["export_bytes_per_event"]) if "export_bytes_per_event" in s
            else "-",
            s["issues"]]
        lines.append("| {} |".format(" | ".join(str(c) for c in cells)))
    for name, s in stats.items():
        if "member_medians_ns" in s:
            parts = ", ".join("{} {} µs".format(k, us(t))
                              for k, t in s["member_medians_ns"].items())
            lines += ["", "`{}` run the same code here; their median step times: {}.".format(
                " = ".join(s["modes"]), parts)]
        if "by_action_ns" in s:
            parts = ", ".join("{} {} µs".format(a, us(t)) for a, t in s["by_action_ns"].items())
            lines += ["", "Median step time by action under `{}`: {}.".format(name, parts)]
    return "\n".join(lines)


def pair_table(lean, lrow, ldoc, torch, tdoc):
    """The Markdown table of the paired modes of a TorchLean and a torch measurement."""
    lines = [
        "### {} against {}".format(label(ldoc), label(tdoc)),
        "",
        "| what | TorchLean mode | µs/step | overhead | ns/event | end-to-end ns/event "
        "| torch mode | µs/step | overhead | ns/event | end-to-end ns/event |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for what, lm, tms in PAIRS:
        tm = next((m for m in tms if m in torch), None)
        lm = lrow.get(lm)
        if lm not in lean or tm is None:
            continue
        cells = []
        for s in (lean[lm], torch[tm]):
            cells += [cell(s["overhead_ns"], as_us), cell(s["overhead_pct"], as_pct),
                      cell(s["overhead_ns_per_event"], as_ns),
                      cell(s["end_to_end_ns_per_event"], as_ns)]
        lines.append("| {} | `{}` | {} | {} | {} | {} | `{}` | {} | {} | {} | {} |".format(
            what, " = ".join(lean[lm]["modes"]), *cells[:4], tm, *cells[4:]))
    base = "| unprofiled step | `none` | {} µs | | | | `none` | {} µs | | | |".format(
        us(lean["none"]["median_ns"]) if "none" in lean else "-",
        us(torch["none"]["median_ns"]) if "none" in torch else "-")
    lines.insert(4, base)
    return "\n".join(lines)


def main():
    """Read the files, print the tables and write them where asked."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--md")
    ap.add_argument("--json")
    args = ap.parse_args()
    docs = []
    for path in args.files:
        try:
            with open(path, encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, ValueError) as e:
            print("profiler_compare: cannot read {}: {}".format(path, e), file=sys.stderr)
            return 2
        if doc.get("tool") not in ("torchlean", "torch") or "blocks" not in doc:
            print("profiler_compare: {} is not an overhead measurement".format(path),
                  file=sys.stderr)
            return 2
        docs.append((path, doc))
    try:
        merged = merge(docs)
    except ValueError as e:
        print("profiler_compare: {}".format(e), file=sys.stderr)
        return 2
    docs = [(paths, doc) + mode_stats(doc) for paths, doc in merged]
    sections = [mode_table(doc, stats) for _, doc, stats, _ in docs]
    for _, ldoc, lean, lrow in docs:
        for _, tdoc, torch, _ in docs:
            if (ldoc["tool"], tdoc["tool"]) == ("torchlean", "torch") and \
                    ldoc["device"] == tdoc["device"]:
                sections.append(pair_table(lean, lrow, ldoc, torch, tdoc))
    text = "\n\n".join(sections) + "\n"
    print(text, end="")
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump([{"files": p, "label": label(d), "modes": s} for p, d, s, _ in docs], f,
                      indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
