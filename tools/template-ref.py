#!/usr/bin/env python3
"""Renders the message lists of template-cases.json through a running llama-server, as the reference for the
engine's own template code:

  python3 -I tools/template-ref.py <port> tools/template-cases.json ref/template

Cases with images (template-cases-image.json) need a server started with --mmproj.

Per case it writes <name>.txt, the prompt as /apply-template gives it, and <name>.tokens, the ids the server
makes of that prompt, one line, separated by commas. A case the server refuses gets <name>.error with the
status and the answer instead. Talks to 127.0.0.1 only and starts no generation.
"""
import json, os, re, sys, urllib.error, urllib.request


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def main():
    port, cases_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(cases_path, encoding="utf-8") as f:
        cases = json.load(f)
    os.makedirs(out, exist_ok=True)
    for name in os.listdir(out):
        if name.endswith((".txt", ".tokens", ".error")):
            os.remove(os.path.join(out, name))
    refused = 0
    for name, body in cases.items():
        status, answer = post(port, "/apply-template", body)
        if status != 200:
            refused += 1
            with open(os.path.join(out, name + ".error"), "w", encoding="utf-8") as f:
                f.write(f"{status}\n{answer}\n")
            print(f"refused {status}  {name}")
            continue
        # where an image goes the server puts a marker, made anew for each request; its image code then puts
        # the image's start token, the rows and its end token there
        prompt = re.sub(r"<__media(_[A-Za-z0-9]+)?__>", "<|vision_start|><|vision_end|>", answer["prompt"])
        # newline="" keeps a \r\n of a message as it is
        with open(os.path.join(out, name + ".txt"), "w", encoding="utf-8", newline="") as f:
            f.write(prompt)
        status, answer = post(port, "/tokenize", {"content": prompt, "add_special": True, "parse_special": True})
        if status != 200:
            sys.exit(f"{name}: /tokenize gave {status}: {answer}")
        with open(os.path.join(out, name + ".tokens"), "w") as f:
            f.write(",".join(str(t) for t in answer["tokens"]) + "\n")
        print(f"ok      {len(answer['tokens']):5} tokens  {name}")
    print(f"{len(cases)} cases, {refused} refused, written to {out}")


if __name__ == "__main__":
    main()
