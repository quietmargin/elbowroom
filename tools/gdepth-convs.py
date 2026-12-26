#!/usr/bin/env python3
"""Writes the gdepth conversations (code, prose, reason) as files for `elbowroom converse`: the everyday speed check.
The code conversation quotes the start of llama.cpp's src/llama-moe-cache.cpp, so its text is not kept in this repository.
Use the same llama.cpp checkout for runs that are to be compared.

Usage: gdepth-convs.py <llama.cpp directory> <output directory>"""
import os
import sys

llama, out = sys.argv[1], sys.argv[2]
cache_src = open(os.path.join(llama, 'src/llama-moe-cache.cpp'), errors='replace').read()[:24000]
convs = [
    ('code', False, [
        'Here is part of a C++ file.\n\n```cpp\n' + cache_src + '\n```\n\nExplain what this code does and how its main data structures relate to each other.',
        'Write a small self-contained C++ unit test for one of the helper structures in that file. Show the full test file.',
        'Now rewrite that test in Rust, assuming an equivalent Rust struct exists. Show the full file.',
    ]),
    ('prose', False, [
        'Write a short story of about 500 words about a lighthouse keeper who finds a message in a bottle.',
        'Translate the story into German.',
        'Summarize the story in three bullet points, in English, then suggest two alternative endings.',
    ]),
    ('reason', True, [
        'A train leaves city A at 08:15 at 96 km/h. A second train leaves city B, 540 km away, at 09:00 at 120 km/h toward city A. A third train leaves A at 09:30 at 150 km/h in the same direction as the first. At what times do the trains meet or pass each other, and where? Show the work.',
        'Now write a short Python script that checks those answers numerically.',
    ]),
]
os.makedirs(out, exist_ok=True)
for name, think, turns in convs:
    with open(os.path.join(out, name + '.conv'), 'w') as f:
        f.write(('think' if think else 'nothink') + '\n' + '\n<<<turn>>>\n'.join(turns))
