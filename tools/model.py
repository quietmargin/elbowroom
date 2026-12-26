#!/usr/bin/env python3
"""Finds, fetches and checks the model files.

  model.py check <folder or first file> [--sha]   is it the right quant, and complete? --sha also reads every byte
  model.py download [<folder>]                    fetch it, to ~/models/ unless given; a broken-off download goes on
  model.py image-encoder <folder>                 fetch the image encoder
  model.py find-encoder <folder or file>          is the image encoder there? Under any name

The last line printed on success is the path of the first file. Standard library only."""
import hashlib
import os
import shutil
import struct
import subprocess
import sys

NAME = 'Qwen4-35B-A3B-UD-Q6_K_XL'
# a fixed revision, so that the sums below stay true
BASE = 'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/'
FILES = [  # path in the repository, bytes, sha256
    (f'UD-Q6_K_XL/{NAME}-00001-of-00002.gguf', 30450999392, '106ea147064cf7844dd3c078c294542cdf71280bb71cd9fed33a3cfebbf41f33'),
    (f'UD-Q6_K_XL/{NAME}-00002-of-00002.gguf', 21760487616, '537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e'),
]
ENCODER = ('mmproj-BF16.gguf', 902822144, 'db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e')
ARCH, LAYERS = 'qwen4exp', 40
F32, F16, Q8_0, Q6_K, BF16 = 0, 1, 8, 14, 30
TYPES = {0: 'F32', 1: 'F16', 2: 'Q4_0', 7: 'Q5_1', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 20: 'IQ4_NL', 21: 'IQ3_S', 23: 'IQ4_XS', 30: 'BF16'}


class Bad(Exception):
    pass


def say(text):
    print(text, file=sys.stderr, flush=True)


def read_gguf(path):
    """The metadata (long lists left out) and the type of every tensor."""
    with open(path, 'rb') as f:
        def get(fmt):
            raw = f.read(struct.calcsize('<' + fmt))
            if len(raw) < struct.calcsize('<' + fmt):
                raise Bad(f'{path}: the file ends in its header')
            return struct.unpack('<' + fmt, raw)

        def text():
            n, = get('Q')
            if n > 1 << 26:
                raise Bad(f'{path}: damaged header')
            return f.read(n).decode('utf-8', 'replace')

        kinds = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}

        def value(t):
            if t == 8:
                return text()
            if t == 9:
                of, n = get('IQ')
                if of in kinds:
                    f.seek(n * struct.calcsize('<' + kinds[of]), 1)
                else:
                    for _ in range(n):
                        value(of)
                return None
            if t not in kinds:
                raise Bad(f'{path}: damaged header')
            return get(kinds[t])[0]

        if f.read(4) != b'GGUF':
            raise Bad(f'{path} is not a GGUF file')
        _, n_tensors, n_meta = get('IQQ')
        meta = {}
        for _ in range(n_meta):
            key = text()
            meta[key] = value(get('I')[0])
        tensors = {}
        for _ in range(n_tensors):
            name = text()
            dims = get('I')[0]
            get(f'{dims}Q')
            tensors[name] = get('IQ')[0]
        return meta, tensors


def find_first(where):
    where = os.path.abspath(os.path.expanduser(where))
    if os.path.isfile(where):
        return where
    if not os.path.isdir(where):
        raise Bad(f'no such file or folder: {where}')
    found, other = [], []
    for folder, dirs, files in os.walk(where):
        if folder[len(where):].count(os.sep) >= 3:
            dirs.clear()
        for name in files:
            if name == os.path.basename(FILES[0][0]):
                found.append(os.path.join(folder, name))
            elif name.endswith('.gguf') and 'mmproj' not in name:
                other.append(name)
    if not found:
        raise Bad(f'{os.path.basename(FILES[0][0])} is not under {where}' + (f'; there is {", ".join(sorted(other)[:4])}' if other else ''))
    return sorted(found)[0]


def check(where, sha):
    first = find_first(where)
    meta, tensors = read_gguf(first)
    if meta.get('split.no', 0) != 0:
        raise Bad(f'{first} is not the first file of the model; give the one that ends in 00001-of-{meta.get("split.count", 0):05}.gguf')
    if meta.get('general.architecture') != ARCH:
        raise Bad(f'{first} holds another model: {meta.get("general.name")} ({meta.get("general.architecture")})')
    count = meta.get('split.count', 1)
    paths = [first]
    if count > 1:
        end = f'-00001-of-{count:05}.gguf'
        if not first.endswith(end):
            raise Bad(f'{first}: the name should end in {end}; the other files are found by it')
        paths = [f'{first[:-len(end)]}-{i:05}-of-{count:05}.gguf' for i in range(1, count + 1)]
    for p in paths[1:]:
        if not os.path.isfile(p):
            raise Bad(f'a part is missing: {p}')
        tensors.update(read_gguf(p)[1])
    if len(tensors) != meta.get('split.tensors.count', len(tensors)):
        raise Bad(f'{len(tensors)} tensors found, {meta["split.tensors.count"]} expected')
    named = lambda types: ', '.join(sorted(TYPES.get(t, f'type {t}') for t in types))
    experts = {tensors.get(f'blk.{il}.ffn_{part}_exps.weight') for il in range(LAYERS) for part in ('gate', 'up', 'down')}
    if experts != {Q6_K}:
        raise Bad(f'the wrong quant: its experts are {named(experts)}. Elbowroom runs {NAME} for now.')
    others = set(tensors.values()) - {F32, F16, Q8_0, Q6_K, BF16}
    if others:
        raise Bad(f'the wrong quant: it has {named(others)} tensors, which Elbowroom cannot read yet. It runs {NAME}.')
    known = {os.path.basename(p): (size, digest) for p, size, digest in FILES}
    for p in paths:
        size, digest = known.get(os.path.basename(p), (None, None))
        if size is None:
            say(f'note: {os.path.basename(p)} is not the file Elbowroom was tested with, but its types fit')
            continue
        if os.path.getsize(p) != size:
            raise Bad(f'{p} has {os.path.getsize(p)} bytes, {size} expected: an unfinished download, or another version')
        if sha:
            say(f'reading {os.path.basename(p)} for its checksum ...')
            if sha256(p) != digest:
                raise Bad(f'{p}: the checksum is wrong')
    say(f'right model and quant, {len(paths)} files, {sum(map(os.path.getsize, paths)) / 2**30:.1f} GiB' + (', checksums right' if sha else ''))
    return first


def find_encoder(where):
    where = os.path.abspath(os.path.expanduser(where))
    if not os.path.exists(where):
        raise Bad(f'no such file or folder: {where}')
    _, size, digest = ENCODER
    paths = [where] if os.path.isfile(where) else []
    for folder, dirs, files in os.walk(where):
        if folder[len(where):].count(os.sep) >= 3:
            dirs.clear()
        paths += [os.path.join(folder, name) for name in sorted(files) if name.endswith('.gguf')]
    for p in paths:
        if os.path.isfile(p) and os.path.getsize(p) == size and sha256(p) == digest:
            return p
    raise Bad(f'{where} is not the image encoder Elbowroom runs' if os.path.isfile(where) else f'the image encoder is not under {where}')


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _sha256(f)


def _sha256(f):
    h = hashlib.sha256()
    while block := f.read(1 << 22):
        h.update(block)
    return h.hexdigest()


def fetch(folder, files):
    os.makedirs(folder, exist_ok=True)
    todo = 0
    for path, size, _ in files:
        at = os.path.join(folder, os.path.basename(path))
        part = at + '.part'
        todo += 0 if os.path.exists(at) else size - (os.path.getsize(part) if os.path.exists(part) else 0)
    free = shutil.disk_usage(folder).free
    if todo + (1 << 30) > free:
        raise Bad(f'{todo / 2**30:.0f} GiB to fetch and {free / 2**30:.0f} GiB free in {folder}')
    for path, size, digest in files:
        at = os.path.join(folder, os.path.basename(path))
        if os.path.exists(at):
            if os.path.getsize(at) != size:
                raise Bad(f'{at} is there with another size; move it away first')
            say(f'{os.path.basename(at)} is there already')
            continue
        part = at + '.part'
        if not (os.path.exists(part) and os.path.getsize(part) == size):
            say(f'fetching {os.path.basename(at)}, {size / 2**30:.1f} GiB')
            if subprocess.run(['curl', '-fL', '--retry', '5', '-C', '-', '-o', part, BASE + path]).returncode != 0:
                raise Bad('the download broke off; run this again with the same folder and it goes on from there')
        say('checking its checksum ...')
        if os.path.getsize(part) != size or sha256(part) != digest:
            raise Bad(f'{part}: the checksum is wrong; delete it and run this again')
        os.rename(part, at)


def main(args):
    flags = [a for a in args if a.startswith('--')]
    args = [a for a in args if not a.startswith('--')]
    if [f for f in flags if f != '--sha']:
        raise Bad(f'unknown option {flags[0]}')
    match args:
        case ['check', where]:
            print(check(where, '--sha' in flags))
        case ['download'] | ['download', _]:
            folder = os.path.expanduser(args[1] if len(args) > 1 else os.path.join('~', 'models', NAME))
            fetch(folder, FILES)
            print(check(folder, False))
        case ['image-encoder', folder]:
            folder = os.path.abspath(os.path.expanduser(folder))
            fetch(folder, [ENCODER])
            print(os.path.join(folder, ENCODER[0]))
        case ['find-encoder', where]:
            print(find_encoder(where))
        case _:
            raise Bad(__doc__)


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except Bad as e:
        sys.exit(str(e))
    except OSError as e:
        sys.exit(f'{e.filename}: {e.strerror}' if e.filename else str(e))
    except KeyboardInterrupt:
        sys.exit('stopped')
