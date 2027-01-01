#!/usr/bin/env python3
"""Renders the message lists of a cases file with the chat template that is in a model file, as the reference for the
engine's own template code, for models without a llama-server to ask:

  python3 tools/template-jinja.py <model.gguf> tools/template-cases-nano.json ref/template-nano

Per case it writes <name>.txt, the prompt, or <name>.error if the template refuses. The start token the template prints
is left out, as the tokenizer adds it. The template runs as the model's library runs it: blocks trimmed, `tojson` without
sorting and without escapes, arguments of calls as objects. Needs jinja2, and the card not at all.
"""
import json, os, re, struct, sys

import jinja2, jinja2.sandbox

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def metadata(path, wanted):
    """The values of `wanted`, strings and lists of strings read, others skipped."""
    with open(path, "rb") as f:
        unpack = lambda form: struct.unpack("<" + form, f.read(struct.calcsize("<" + form)))
        if f.read(4) != b"GGUF":
            sys.exit(f"{path}: not a GGUF file")
        _, _, n_keys = unpack("IQQ")
        text = lambda: f.read(unpack("Q")[0])
        out = {}
        for _ in range(n_keys):
            key, kind = text().decode(), unpack("I")[0]
            if kind == 8:
                value = text()
            elif kind == 9:
                of, n = unpack("IQ")
                value = [text() for _ in range(n)] if of == 8 else f.seek(n * SIZES[of], 1)
            else:
                value = f.read(SIZES[kind])
            if key in wanted:
                out[key] = value
        return out


def main():
    model, cases_path, out = sys.argv[1:4]
    found = metadata(model, {"tokenizer.chat_template", "tokenizer.ggml.tokens", "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id"})
    token = lambda key: found["tokenizer.ggml.tokens"][struct.unpack("<I", found[key])[0]].decode() if key in found else ""
    bos, eos = token("tokenizer.ggml.bos_token_id"), token("tokenizer.ggml.eos_token_id")

    def refuse(message):
        raise jinja2.exceptions.TemplateError(message)

    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    env.globals["raise_exception"] = refuse
    # a tag of Hugging Face's own, which marks what the model says and prints nothing
    source = re.sub(r"(\{%-?\s*)(end)?generation(\s*-?%\})", lambda t: t[1] + ("endif" if t[2] else "if true") + t[3], found["tokenizer.chat_template"].decode())
    template = env.from_string(source)
    with open(cases_path, encoding="utf-8") as f:
        cases = json.load(f)
    os.makedirs(out, exist_ok=True)
    for name, body in cases.items():
        for m in body["messages"]:
            for call in m.get("tool_calls") or []:
                args = call["function"].get("arguments")
                if isinstance(args, str):
                    call["function"]["arguments"] = json.loads(args) if args.strip() else {}
        open_end = body.get("add_generation_prompt") is False or body["messages"][-1]["role"] == "assistant"
        given = {"add_generation_prompt": not open_end} | {k: body[k] for k in ("tools", "reasoning_effort") if k in body} | body.get("chat_template_kwargs", {})
        for ext in (".txt", ".error"):
            if os.path.exists(os.path.join(out, name + ext)):
                os.remove(os.path.join(out, name + ext))
        try:
            text, ext = template.render(messages=body["messages"], bos_token=bos, eos_token=eos, **given).removeprefix(bos), ".txt"
        except jinja2.exceptions.TemplateError as e:
            text, ext = f"{e}\n", ".error"
        with open(os.path.join(out, name + ext), "w", encoding="utf-8", newline="") as f:
            f.write(text)
        print(f"{'ok     ' if ext == '.txt' else 'refused'} {name}")


if __name__ == "__main__":
    main()
