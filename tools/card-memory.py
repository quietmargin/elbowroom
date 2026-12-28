#!/usr/bin/env python3
"""How much card memory other programs take, how fast, and whether the driver moves memory to system RAM.

  python3 -I tools/card-memory.py log <out.jsonl>       until Ctrl-C; a line typed meanwhile is kept as a mark
  python3 -I tools/card-memory.py report <out.jsonl>..  the figures of one or more logs
  python3 -I tools/card-memory.py test                  the arithmetic, on a log whose answers are known

Ten times a second: the card's memory in use, the system memory it has mapped (gtt), and the engine's share by the
compute driver's count. About once a second: each program's own counts and what was evicted from the card, from
/proc/<pid>/fdinfo. Programs that do not let themselves be read there (the compositor is one) are only in the total.
Reads counters, changes nothing. The log holds program names and the marks, no window titles or command lines.
"""
import glob, json, os, sys, threading, time

EVERY = 0.1
SCAN_EVERY = 1.0
ENGINE = "elbowroom"
MIB = 1 << 20
# The compute driver's count drops at once when the engine frees memory, the card's total some 23 ms later (bench-free),
# longer when the card is busy. In between the memory would look like another program's.
SETTLE = 0.25
WINDOWS = (0.1, 0.5, 1.0, 2.0, 5.0)


def number(path):
    try:
        with open(path) as f:
            return int(f.read())
    except (OSError, ValueError):
        return None


def text(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def find_card():
    """The device folder of the card with the most memory, as an integrated GPU has little of its own."""
    cards = [(number(d + "/mem_info_vram_total") or 0, d) for d in glob.glob("/sys/class/drm/card*/device")]
    total, card = max(cards, default=(0, None))
    if not total:
        sys.exit("no AMD card found: no mem_info_vram_total under /sys/class/drm")
    return card, total


def kfd_id(pci):
    """The compute driver's number for the card at a PCI address."""
    bus, rest = pci.split(":")[1:]
    dev, fn = rest.split(".")
    want = int(bus, 16) << 8 | int(dev, 16) << 3 | int(fn)
    for node in glob.glob("/sys/class/kfd/kfd/topology/nodes/*"):
        for line in text(node + "/properties").splitlines():
            if line.split() == ["location_id", str(want)] and number(node + "/gpu_id"):
                return number(node + "/gpu_id")
    sys.exit(f"the compute driver does not list the card at {pci}, so the engine's share cannot be told apart")


def engine_bytes(gpu):
    """Card memory of all running engines, and how many there are."""
    held = [number(p) or 0 for p in glob.glob(f"/sys/class/kfd/kfd/proc/*/vram_{gpu}")
            if text(f"/proc/{p.split('/')[-2]}/comm").strip() == ENGINE]
    return sum(held), len(held)


def programs(pci):
    """{name: [vram, gtt, evicted]} in MiB, summed over each program's processes."""
    units = {"KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
    clients = {}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for fd in fds:
            try:
                if not os.readlink(f"/proc/{pid}/fd/{fd}").startswith("/dev/dri/"):
                    continue
            except OSError:
                continue
            f = dict(line.split(":", 1) for line in text(f"/proc/{pid}/fdinfo/{fd}").splitlines() if ":" in line)
            if f.get("drm-pdev", "").strip() != pci:
                continue

            def size(key):
                words = f.get(key, "0").split()
                return int(words[0]) * (units[words[1]] if len(words) > 1 else 1)

            # one client can be open under several numbers and in several processes: count it once
            clients[f["drm-client-id"].strip()] = (
                text(f"/proc/{pid}/comm").strip(), size("drm-memory-vram"), size("drm-memory-gtt"), size("amd-evicted-vram"))
    out = {}
    for name, *sizes in clients.values():
        out[name] = [a + b for a, b in zip(out.get(name, [0, 0, 0]), sizes)]
    return {n: [round(v / MIB, 1) for v in s] for n, s in out.items() if any(s)}


def log(path):
    card, total = find_card()
    pci = os.path.basename(os.path.realpath(card))
    gpu = kfd_id(pci)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        out = open(path, "x", buffering=1)
    except FileExistsError:
        sys.exit(f"{path} exists already; give another name")
    start, lock, stop = time.monotonic(), threading.Lock(), threading.Event()

    def write(**row):
        with lock:
            out.write(json.dumps({"t": round(time.monotonic() - start, 3), **row}) + "\n")

    def scan():
        while not stop.is_set():
            began = time.monotonic()
            found = programs(pci)
            write(programs=found, took=round(time.monotonic() - began, 3))
            stop.wait(SCAN_EVERY)

    def marks():
        for line in sys.stdin:
            if line.strip():
                write(mark=line.strip())
                print("  marked", flush=True)

    write(total=total, card=pci, kernel=os.uname().release, date=time.strftime("%Y-%m-%d %H:%M"))
    for job in (scan, marks):
        threading.Thread(target=job, daemon=True).start()
    print(f"logging to {path}. Type a word and Enter before each thing you do; Ctrl-C ends it.", flush=True)
    due = time.monotonic()
    try:
        while True:
            engine, engines = engine_bytes(gpu)
            write(vram=number(card + "/mem_info_vram_used"), gtt=number(card + "/mem_info_gtt_used"),
                  engine=engine, engines=engines, busy=number(card + "/gpu_busy_percent"))
            due = max(due + EVERY, time.monotonic())
            time.sleep(max(0, due - time.monotonic()))
    except KeyboardInterrupt:
        stop.set()
    print()
    report(path)


def fastest_rise(times, values, window):
    """The largest rise from one sample to a later one at most `window` seconds after it, and when it began."""
    best, first = (0, None), 0
    for j, t in enumerate(times):
        # half a sample of slack, as samples are never exactly a tenth apart
        while times[first] < t - window - EVERY / 2:
            first += 1
        i = min(range(first, j + 1), key=values.__getitem__)
        best = max(best, (values[j] - values[i], times[i]), key=lambda b: b[0])
    return best


def settled(samples):
    """The samples in which the engine's share can be trusted: none soon after it changed by a MiB or more."""
    out, changed, before = [], None, samples[0]["engine"]
    for r in samples:
        if abs(r["engine"] - before) >= MIB:
            changed = r["t"]
        before = r["engine"]
        if changed is None or r["t"] - changed >= SETTLE:
            out.append(r)
    return out


def summarise(rows):
    """The figures of one log, in MiB and seconds."""
    total = next(r["total"] for r in rows if "total" in r) / MIB
    s = [r for r in rows if r.get("vram") is not None]
    if len(s) < 2:
        raise ValueError("fewer than two samples")
    every, kept = [r["t"] for r in s], settled(s)
    times = [r["t"] for r in kept]
    others = [(r["vram"] - r["engine"]) / MIB for r in kept]
    gtt = [(r["gtt"] or 0) / MIB for r in kept]
    evicted, peak = {}, {}
    for r in rows:
        for name, (vram, _, out) in r.get("programs", {}).items():
            peak[name] = max(peak.get(name, 0), vram)
            if out:
                evicted.setdefault(name, []).append((r["t"], out))
    return {
        "seconds": every[-1] - every[0], "samples": len(s), "gap": max(b - a for a, b in zip(every, every[1:])),
        "left_out": len(s) - len(kept),
        "engine": (min(r["engine"] for r in s) / MIB, max(r["engine"] for r in s) / MIB),
        "others": (others[0], min(others), max(others)),
        "free": min(total - r["vram"] / MIB for r in s),
        "gtt": (gtt[0], max(gtt)),
        "rise": {w: fastest_rise(times, others, w) for w in WINDOWS},
        "gtt_rise": fastest_rise(times, gtt, 1.0),
        "evicted": evicted, "peak": peak,
        "marks": [(r["t"], r["mark"]) for r in rows if "mark" in r],
        "at": lambda t: min(range(len(times)), key=lambda i: abs(times[i] - t)), "series": (times, others, gtt),
    }


def report(path):
    with open(path) as f:
        lines = f.read().splitlines()
    rows = []
    for n, line in enumerate(lines, 1):
        try:
            rows.append(json.loads(line))
        except ValueError:
            # a log cut off while it was written has half a line at its end
            if n != len(lines):
                sys.exit(f"{path}:{n}: not a line of a log")
    try:
        r = summarise(rows)
    except (StopIteration, ValueError) as e:
        sys.exit(f"{path}: nothing to report ({e or 'no first line'})")
    print(f"{path}: {r['seconds']:.0f} s, {r['samples']} samples, longest gap {r['gap']:.2f} s, {r['left_out']} left out as the engine changed size")
    print(f"  engine           {r['engine'][0]:7.0f} to {r['engine'][1]:.0f} MiB")
    print(f"  other programs   {r['others'][0]:7.0f} MiB at the start, {r['others'][1]:.0f} to {r['others'][2]:.0f}")
    print(f"  free, at least   {r['free']:7.0f} MiB")
    print(f"  gtt              {r['gtt'][0]:7.0f} MiB at the start, up to {r['gtt'][1]:.0f}; fastest rise in 1 s {r['gtt_rise'][0]:.0f}")
    print("  fastest rise of other programs:")
    for w, (rise, when) in r["rise"].items():
        print(f"    within {w:3.1f} s {rise:7.0f} MiB" + (f"  (at {when:.0f} s)" if when is not None else ""))
    print("  evicted from the card, by program:" + ("" if r["evicted"] else " none seen"))
    for name, seen in r["evicted"].items():
        print(f"    {name:16} up to {max(v for _, v in seen):.0f} MiB, first at {seen[0][0]:.0f} s, in {len(seen)} scans")
    print("  largest programs: " + ", ".join(f"{n} {v:.0f}" for n, v in sorted(r["peak"].items(), key=lambda p: -p[1])[:8]))
    times, others, gtt = r["series"]
    ends = [t for t, _ in r["marks"][1:]] + [times[-1]]
    for (t, mark), end in zip(r["marks"], ends):
        i, j = r["at"](t), max(r["at"](end), r["at"](t) + 1)
        print(f"  {t:6.0f} s  {mark[:30]:30} others {others[i]:.0f}, up to {max(others[i:j]):.0f}; gtt {gtt[i]:.0f}, up to {max(gtt[i:j]):.0f}")


def test():
    # others: 1000 MiB, then +300 in one sample at 2.0 s and +200 more at 2.5 s; the engine takes 4000 at 1.0 s
    rows = [{"t": 0, "total": 16000 * MIB}]
    for i in range(50):
        engine = 4000 if i >= 10 else 0
        others = 1000 + (300 if i >= 20 else 0) + (200 if i >= 25 else 0)
        rows.append({"t": i / 10, "vram": (engine + others) * MIB, "gtt": (200 + (50 if i >= 30 else 0)) * MIB, "engine": engine * MIB})
    rows.append({"t": 3.0, "programs": {"browser": [500, 10, 64], "idle": [5, 0, 0]}})
    r = summarise(rows)
    want = {0.1: 300, 0.5: 300, 1.0: 500, 2.0: 500, 5.0: 500}
    # 500 needs more than 0.5 s: the last low sample is at 1.9 s, the second rise at 2.5 s
    assert {w: round(v[0]) for w, v in r["rise"].items()} == want, r["rise"]
    assert r["others"] == (1000, 1000, 1500) and r["engine"] == (0, 4000) and r["free"] == 10500, r
    assert r["gtt"] == (200, 250) and r["gtt_rise"][0] == 50
    assert r["evicted"] == {"browser": [(3.0, 64)]}
    # the engine frees 2000 MiB at 3.0 s and the card's total follows a sample later: nobody else took anything
    late = [{"t": 0, "total": 16000 * MIB}]
    for i in range(50):
        late.append({"t": i / 10, "vram": (5000 if i <= 30 else 3000) * MIB, "gtt": 0, "engine": (4000 if i < 30 else 2000) * MIB})
    r = summarise(late)
    assert r["others"] == (1000, 1000, 1000) and r["rise"][5.0][0] == 0 and r["left_out"] == 3, r
    assert fastest_rise([0, 0.1, 0.2], [9, 5, 1], 1.0) == (0, None)
    print("ok")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["log", path]:
            log(path)
        case ["report", *paths] if paths:
            for p in paths:
                report(p)
        case ["test"]:
            test()
        case _:
            sys.exit(__doc__)
