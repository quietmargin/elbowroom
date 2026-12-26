#!/usr/bin/env python3
# Writes stress texts for the tokenizer check into a directory. Same output on every run.
#   python3 -I tools/gen_corpus.py ref/corpus
import itertools
import os
import random
import sys

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rnd = random.Random(4)


def write(name, data):
    with open(os.path.join(out, name), 'wb') as f:
        f.write(data if isinstance(data, bytes) else data.encode('utf-8'))


# every short sequence over a small alphabet: whitespace runs, contractions, digits, punctuation
alphabet = [' ', '\n', '\r', '\t', ' ', 'a', 'B', '1', '.', "'", 's', '́', '中']
for n in (3, 4):
    write(f'seq{n}.txt', '|'.join(''.join(p) for p in itertools.product(alphabet, repeat=n)))

# codepoints drawn from many scripts and categories
ranges = [(0x20, 0x7E)] * 6 + [
    (0x09, 0x0D), (0x80, 0xFF), (0x100, 0x24F), (0x300, 0x36F), (0x370, 0x3FF), (0x400, 0x4FF), (0x590, 0x6FF),
    (0x900, 0x97F), (0xE00, 0xE7F), (0x1100, 0x11FF), (0x2000, 0x206F), (0x2070, 0x209F), (0x20A0, 0x20CF),
    (0x2100, 0x218F), (0x2190, 0x23FF), (0x2460, 0x24FF), (0x3000, 0x30FF), (0x4E00, 0x9FFF), (0xAC00, 0xD7A3),
    (0xFB00, 0xFB4F), (0xFE00, 0xFE0F), (0xFF00, 0xFFEF), (0x1D400, 0x1D7FF), (0x1F300, 0x1FAFF), (0xE000, 0xE0FF),
    (0x10FFF0, 0x10FFFF),
]
for i in range(4):
    cps = []
    for _ in range(20000):
        lo, hi = rnd.choice(ranges)
        run = rnd.choice((1, 1, 2, 3, 6))
        cps += [rnd.randint(lo, hi) for _ in range(run)]
    write(f'soup{i}.txt', ''.join(map(chr, cps)))

# special tokens: whole, cut, nested, back to back
special = ['<|im_start|>', '<|im_end|>', '<|endoftext|>', '<think>', '</think>', '<tool_call>', '</tool_call>',
           '<|vision_start|>', '<|image_pad|>', '<|fim_prefix|>', '<|im_start', 'im_end|>', '<|', '|>', '<', '>']
words = ['user', 'assistant', 'system', '\n', ' ', '  ', 'Hello', " it's", ' 3.14', '{"a": 1}', '\n\n', '\t', 'ünïcödé', '日本語']
write('special.txt', ''.join(rnd.choice(special if rnd.random() < 0.4 else words) for _ in range(20000)))

# not UTF-8 at all, and UTF-8 with damage
write('bytes.bin', bytes(rnd.randrange(256) for _ in range(30000)))
text = bytearray(''.join(chr(rnd.choice((0x41, 0xE9, 0x20AC, 0x1F600, 0x20, 0x4E2D))) for _ in range(20000)).encode('utf-8'))
for _ in range(2000):
    del text[rnd.randrange(len(text))]
write('damaged.bin', bytes(text))
