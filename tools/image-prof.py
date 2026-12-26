#!/usr/bin/env python3
"""What an image costs in llama-server: the time to encode it, the tokens it becomes, and the card's memory while
it is read. Run it against a llama-server started with an mmproj:

  python3 -I tools/image-prof.py <port> <server log> <out.json>

The server's output has to go to <server log> as well (`... 2>&1 | tee <server log>`): the encode times are read
from its "slice encoded in" lines. The images are made here, PNG files of several sizes with nothing to see in
them; each size is sent twice with other pixels, with a short question, and a reply of 8 tokens is asked for.
Talks to 127.0.0.1 only.
"""
import base64, glob, json, re, struct, sys, threading, time, urllib.error, urllib.request, zlib

SIZES = [(448, 448), (1024, 768), (1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)]


def png(w, h, seed):
    """Bands of 16 rows of coloured 16-pixel blocks."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = bytearray()
    for band in range((h + 15) // 16):
        row = bytearray([0])
        for x in range(w):
            v = (x // 16 * 37 + band * 101 + seed * 53) % 256
            row += bytes((v, (v * 3 + band) % 256, (255 - v + seed * 7) % 256))
        rows += bytes(row) * min(16, h - band * 16)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b"")


def vram_file():
    best = (0, None)
    for d in glob.glob("/sys/class/drm/card*/device"):
        try:
            best = max(best, (int(open(d + "/mem_info_vram_total").read()), d + "/mem_info_vram_used"))
        except OSError:
            pass
    return best[1]


def vram_mib(path):
    return int(open(path).read()) >> 20 if path else 0


def post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"the server answered {e.code}: {e.read().decode('utf-8', 'replace')[:400]}")


def main():
    port, log_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    card = vram_file()
    rows = []
    print(f"card memory before: {vram_mib(card)} MiB")
    print(f"{'image':>11} {'prompt tok':>10} {'prompt s':>9} {'encode ms':>10} {'VRAM peak over before, MiB':>27}")
    for n, (w, h) in enumerate([(0, 0)] + [s for s in SIZES for _ in range(2)]):
        question = f"Run {n}. Which colours are in this picture? Answer in three words."
        content = [{"type": "text", "text": question}]
        if w:
            content.insert(0, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png(w, h, n)).decode()}})
        log_at = len(open(log_path, "rb").read())
        before = vram_mib(card)
        peak, done = [before], threading.Event()

        def watch():
            while not done.is_set():
                peak[0] = max(peak[0], vram_mib(card))
                time.sleep(0.05)
        t = threading.Thread(target=watch)
        t.start()
        start = time.time()
        d = post(port, {"messages": [{"role": "user", "content": content}], "max_tokens": 8, "temperature": 0, "reasoning_effort": "off", "cache_prompt": False})
        wall = time.time() - start
        done.set()
        t.join()
        time.sleep(0.3)
        log = open(log_path, "rb").read()[log_at:].decode("utf-8", "replace")
        encode = [int(m) for m in re.findall(r"slice encoded in (\d+) ms", log)]
        tm = d.get("timings", {})
        row = {"width": w, "height": h, "prompt_tokens": d["usage"]["prompt_tokens"], "prompt_ms": tm.get("prompt_ms"), "encode_ms": encode, "wall_s": wall, "vram_before_mib": before, "vram_peak_mib": peak[0]}
        rows.append(row)
        name = f"{w}x{h}" if w else "text only"
        print(f"{name:>11} {row['prompt_tokens']:>10} {(tm.get('prompt_ms') or 0) / 1e3:>9.2f} {'+'.join(map(str, encode)) or '-':>10} {peak[0] - before:>27}")
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"card memory after: {vram_mib(card)} MiB; written to {out_path}")


if __name__ == "__main__":
    main()
