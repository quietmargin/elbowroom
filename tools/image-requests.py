#!/usr/bin/env python3
"""Requests with images against a running `elbowroom serve --mmproj=...`, to see what the server reads again.

  python3 -I tools/image-requests.py <port> basic <png> <second png> <jpeg>
  python3 -I tools/image-requests.py <port> session <count>
  python3 -I tools/image-requests.py <port> same <png> <second png>
  python3 -I tools/image-requests.py <port> describe <out.json> <png>...

basic: an image and a question; the same request again; a follow-up with a second image; a JPEG; a tool
result with an image in the form pi sends it; the first conversation with its image changed; a stream;
requests that must be refused. session: one conversation that grows by a made-up screenshot a turn, each
with a rectangle of a known colour that the reply must name. Talks to 127.0.0.1 only.
"""
import base64, json, struct, sys, time, urllib.error, urllib.request, zlib


def post(port, body, stream=False):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            raw = r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace"), time.time() - start
    if not stream:
        return 200, json.loads(raw), time.time() - start
    text, last = "", None
    for line in raw.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            last = json.loads(line[6:])
            for c in last.get("choices", []):
                text += c.get("delta", {}).get("content") or ""
    return 200, {"choices": [{"message": {"content": text}}], "timings": (last or {}).get("timings", {})}, time.time() - start


def url(data, kind):
    return {"type": "image_url", "image_url": {"url": f"data:image/{kind};base64," + base64.b64encode(data).decode()}}


def ask(port, name, messages, n=80, **extra):
    body = {"messages": messages, "max_tokens": n, "temperature": 0, "reasoning_effort": "off", **extra}
    status, answer, secs = post(port, body, extra.get("stream", False))
    if status != 200:
        print(f"{name}: refused {status}: {answer[:160]}")
        return None
    t = answer.get("timings", {})
    text = answer["choices"][0]["message"].get("content") or json.dumps(answer["choices"][0]["message"].get("tool_calls"))
    print(f"{name}: {secs:.2f} s; prompt {t.get('cache_n', 0) + t.get('prompt_n', 0)} tokens, {t.get('prompt_n')} read in {t.get('prompt_ms', 0) / 1e3:.2f} s, {t.get('cache_n')} held; reply {t.get('predicted_n')} tokens at {t.get('predicted_per_second', 0):.0f}/s")
    print("    " + " ".join(text.split())[:300])
    return text


def png(w, h, rect, colour):
    """A grey picture with one rectangle and stripes that make every file different."""
    x0, y0, x1, y1 = rect
    rows = bytearray()
    for y in range(h):
        row = bytearray([0])
        shade = 200 + (y * 7 + x0) % 23
        line = bytes([shade, shade, shade]) * w
        if y0 <= y < y1:
            line = line[: 3 * x0] + bytes(colour) * (x1 - x0) + line[3 * x1 :]
        rows += row + line
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b"")


def basic(port, first, second, jpeg):
    a, b, j = (open(p, "rb").read() for p in (first, second, jpeg))
    q = lambda data, kind, text: {"role": "user", "content": [url(data, kind), {"type": "text", "text": text}]}
    one = [q(a, "png", "What is in this picture? One sentence.")]
    r1 = ask(port, "an image and a question", one)
    ask(port, "the same request again", one)
    two = one + [{"role": "assistant", "content": r1 or ""}, q(b, "png", "And in this one? One sentence.")]
    ask(port, "a follow-up with a second image", two)
    ask(port, "a JPEG", [q(j, "jpeg", "What is in this picture? One sentence.")])
    tools = [{"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    pi = [
        {"role": "user", "content": "Look at shot.png and say what it shows, in one sentence."},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": "shot.png"})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "(see attached image)"},
        {"role": "user", "content": [{"type": "text", "text": "Attached image(s) from tool result:"}, url(b, "png")]},
    ]
    ask(port, "a tool result with an image, as pi sends it", pi, tools=tools)
    ask(port, "an image inside the tool result", pi[:2] + [{"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "shot.png"}, url(b, "png")]}], tools=tools)
    ask(port, "the first conversation, its image changed", [q(b, "png", "What is in this picture? One sentence.")] + two[1:])
    ask(port, "a stream", one, stream=True)
    for name, part in [
        ("an address", {"type": "image_url", "image_url": {"url": "http://127.0.0.1:1/x.png"}}),
        ("not base64", {"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@"}}),
        ("not an image", url(b"hello, this is no picture", "png")),
        ("a video", {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}),
    ]:
        ask(port, "must be refused, " + name, [{"role": "user", "content": [part, {"type": "text", "text": "?"}]}])
    ask(port, "text only, after all that", [{"role": "user", "content": "Say hello in three words."}])


def session(port, count):
    colours = [("red", (220, 30, 30)), ("green", (30, 170, 60)), ("blue", (40, 70, 220)), ("yellow", (240, 220, 40)), ("black", (10, 10, 10))]
    messages, right, total = [], 0, 0.0
    for i in range(count):
        name, rgb = colours[(i * 3) % len(colours)]
        x, y = 100 + 53 * i % 1000, 80 + 37 * i % 400
        shot = png(1920, 1080, (x, y, x + 700, y + 500), rgb)
        messages.append({"role": "user", "content": [url(shot, "png"), {"type": "text", "text": "Name the colour of the rectangle in this newest screenshot in one word."}]})
        start = time.time()
        text = ask(port, f"screenshot {i + 1}, {name}", messages, n=16) or ""
        total += time.time() - start
        right += name in text.lower()
        messages.append({"role": "assistant", "content": text})
    print(f"{count} screenshots in one conversation: {right} of {count} colours named right, {total:.1f} s in all, the last request body {len(json.dumps(messages)) >> 20} MiB")


def same(port, first, second):
    """A conversation read turn by turn, and the same one read at once after another request: the same reply."""
    a, b = (open(p, "rb").read() for p in (first, second))
    one = [{"role": "user", "content": [url(a, "png"), {"type": "text", "text": "What is in this picture? One sentence."}]}]
    first = ask(port, "the first turn", one)
    two = one + [{"role": "assistant", "content": first}, {"role": "user", "content": [url(b, "png"), {"type": "text", "text": "Describe this one in two sentences."}]}]
    by_turn = ask(port, "the second turn, the first one held", two)
    ask(port, "another conversation", [{"role": "user", "content": "Say hello in three words."}], n=8)
    at_once = ask(port, "both turns at once", two)
    print("the same reply both ways" if by_turn == at_once and by_turn else "the replies DIFFER")


def describe(port, out, files):
    """The greedy reply to each picture, written to a file to compare servers by."""
    replies = {}
    for f in files:
        data = open(f, "rb").read()
        replies[f.rsplit("/", 1)[-1]] = ask(port, f, [{"role": "user", "content": [url(data, "png"), {"type": "text", "text": "Describe this picture in two sentences."}]}], n=48, top_k=1, chat_template_kwargs={"enable_thinking": False})
    json.dump(replies, open(out, "w"), indent=1)


if __name__ == "__main__":
    port, mode = sys.argv[1], sys.argv[2]
    if mode == "basic":
        basic(port, *sys.argv[3:6])
    elif mode == "same":
        same(port, *sys.argv[3:5])
    elif mode == "describe":
        describe(port, sys.argv[3], sys.argv[4:])
    else:
        session(port, int(sys.argv[3]))
