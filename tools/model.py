#!/usr/bin/env python3
"""Finds, fetches and checks the model files.

  model.py check <folder or first file> [--quant=Q] [--sha]   is it a quant Elbowroom runs, and complete? --sha also reads every byte
  model.py download [--quant=Q] [<folder> [<other>]]          fetch it, to ~/models/ unless given; a broken-off download goes on
  model.py quant <first file>                                 which quant it is
  model.py image-encoder [--quant=Q] <folder>                 fetch the image encoder; each of the two models has its own
  model.py find-encoder [--quant=Q] <folder or file>          is that image encoder there? Under any name

For Qwen4-35B-A3B, Q is q6, q5, q4, or q5-q8table or q4-q8table: that file with the lookup table of the Q6 file, which is closer
to the original. For those two, `download` links the parts that are in ~/models, beside <folder> or in <other>, and fetches the rest.
For Mistral 5 Nano, Q is nano-q4. Its draft block is a file of its own and comes along; without it replies are slower.
The last line printed on success is the path of the first file. Standard library only."""
import hashlib
import os
import shutil
import struct
import subprocess
import sys

Q6, Q5, Q4 = (f'Qwen4-35B-A3B-UD-Q{bits}_K_XL' for bits in (6, 5, 4))
NANO = 'NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL'
RUNS = f'Elbowroom runs {Q6}, {Q5}, {Q4} and {NANO}.'
# fixed revisions, so that the sums below stay true
BASE = 'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/'
NANO_BASE = 'https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/'
# path in the repository, bytes, sha256
Q6_FILES = [
    (f'UD-Q6_K_XL/{Q6}-00001-of-00002.gguf', 30450999392, '106ea147064cf7844dd3c078c294542cdf71280bb71cd9fed33a3cfebbf41f33'),
    (f'UD-Q6_K_XL/{Q6}-00002-of-00002.gguf', 21760487616, '537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e'),
]
Q5_FILES = [
    (f'UD-Q5_K_XL/{Q5}-00001-of-00002.gguf', 27838636640, '22db74d363c3e30d1c5d6aee2a73cecbf845cb4d072119bafe2b942cd26639a3'),
    (f'UD-Q5_K_XL/{Q5}-00002-of-00002.gguf', 15360344256, '936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e'),
]
Q4_FILES = [
    (f'UD-Q4_K_XL/{Q4}-00001-of-00002.gguf', 25096552544, 'a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce'),
    (f'UD-Q4_K_XL/{Q4}-00002-of-00002.gguf', 11520258240, '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4'),
]
NANO_FILES = [
    (f'UD-Q4_K_XL/{NANO}-00001-of-00002.gguf', 49524185280, 'acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d'),
    (f'UD-Q4_K_XL/{NANO}-00002-of-00002.gguf', 3858659584, 'c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4'),
]
# run.sh looks for mtp-*.gguf next to the model
NANO_DRAFT = ('mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf', 3530492736, '634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce')
# the name its files have here, and the files; the second file of each Qwen4 quant holds the lookup table and nothing else
QUANTS = {
    'q6': (Q6, Q6_FILES),
    'q5': (Q5, Q5_FILES),
    'q5-q8table': (f'{Q5}-Q8_0-table', [Q5_FILES[0], Q6_FILES[1]]),
    'q4': (Q4, Q4_FILES),
    'q4-q8table': (f'{Q4}-Q8_0-table', [Q4_FILES[0], Q6_FILES[1]]),
    'nano-q4': (NANO, NANO_FILES),
}
ENCODER = ('mmproj-BF16.gguf', 902822144, 'db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e')
# run.sh looks for mmproj-*.gguf next to the model
NANO_ENCODER = ('mmproj-BF16.gguf', 3375479264, '6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b')
ARCH, LAYERS = 'qwen4exp', 40
# so many of its layers have experts
NANO_ARCH, NANO_EXPERTS = 'nemochonk', 28
TABLE = 'per_layer_token_embd.weight'
F32, F16, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, BF16, MXFP4 = 0, 1, 7, 8, 12, 13, 14, 20, 30, 39
TYPES = {0: 'F32', 1: 'F16', 2: 'Q4_0', 7: 'Q5_1', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 20: 'IQ4_NL', 21: 'IQ3_S', 23: 'IQ4_XS', 30: 'BF16', 39: 'MXFP4'}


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


def local_files(quant):
    """The files of a quant under the names they have here: (name, path in the repository, bytes, sha256)."""
    name, files = QUANTS[quant]
    return [(f'{name}-{i:05}-of-{len(files):05}.gguf', *f) for i, f in enumerate(files, 1)]


def walk(where):
    """The folders under `where`, three deep, with the names of their files."""
    for folder, dirs, files in os.walk(where):
        if folder[len(where):].count(os.sep) >= 3:
            dirs.clear()
        yield folder, sorted(files)


def find_first(where, quants):
    where = os.path.abspath(os.path.expanduser(where))
    if os.path.isfile(where):
        return where
    if not os.path.isdir(where):
        raise Bad(f'no such file or folder: {where}')
    names = [local_files(q)[0][0] for q in quants]
    found, other = [], []
    for folder, files in walk(where):
        for name in files:
            if name in names:
                found.append((names.index(name), os.path.join(folder, name)))
            elif name.endswith('.gguf') and 'mmproj' not in name:
                other.append(name)
    if not found:
        raise Bad(f'{" or ".join(names)} is not under {where}' + (f'; there is {", ".join(sorted(other)[:4])}' if other else ''))
    return sorted(found)[0][1]


def quant_of(tensors):
    """Which of QUANTS has these types; the engine's own rule is in `experts` of src/qwen4/model.rs."""
    named = lambda types: ', '.join(sorted(TYPES.get(t, f'type {t}') for t in types))
    part = lambda name: {tensors.get(f'blk.{il}.ffn_{name}_exps.weight') for il in range(LAYERS)}
    gate_up, down = part('gate') | part('up'), part('down')
    if gate_up == down == {Q6_K}:
        quant = 'q6'
    elif Q5_K in gate_up and gate_up <= {Q5_K, Q6_K} and down == {Q6_K}:
        quant = 'q5'
    elif Q4_K in gate_up and gate_up <= {Q4_K, Q5_K} and down <= {Q5_K, Q6_K}:
        quant = 'q4'
    else:
        raise Bad(f'the wrong quant: its experts are {named(gate_up | down)}. {RUNS}')
    others = set(tensors.values()) - {F32, F16, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, BF16}
    if others:
        raise Bad(f'the wrong quant: it has {named(others)} tensors, which Elbowroom cannot read yet. {RUNS}')
    return f'{quant}-q8table' if quant != 'q6' and tensors.get(TABLE) == Q8_0 else quant


def check_nano(tensors):
    """Its experts come in one form only, the one Mistral published."""
    named = lambda types: ', '.join(sorted(TYPES.get(t, f'type {t}') for t in types))
    experts = [t for name, t in tensors.items() if name.endswith(('.ffn_up_exps.weight', '.ffn_down_exps.weight'))]
    if set(experts) != {MXFP4} or len(experts) != 2 * NANO_EXPERTS:
        raise Bad(f'the wrong quant: {len(experts)} blocks of experts, of {named(set(experts))}. {RUNS}')
    if others := set(tensors.values()) - {F32, Q8_0, MXFP4}:
        raise Bad(f'the wrong quant: it has {named(others)} tensors, which Elbowroom cannot read for this model. {RUNS}')
    return 'nano-q4'


def check(where, sha, quant=None):
    """The first file and the quant; `quant`: only that one will do."""
    first = find_first(where, [quant] if quant else list(QUANTS))
    meta, tensors = read_gguf(first)
    if meta.get('split.no', 0) != 0:
        raise Bad(f'{first} is not the first file of the model; give the one that ends in 00001-of-{meta.get("split.count", 0):05}.gguf')
    arch = meta.get('general.architecture')
    if arch not in (ARCH, NANO_ARCH):
        raise Bad(f'{first} holds another model: {meta.get("general.name")} ({arch})')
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
    is_quant = check_nano(tensors) if arch == NANO_ARCH else quant_of(tensors)
    if quant and is_quant != quant:
        raise Bad(f'{first} is {QUANTS[is_quant][0]}, not {QUANTS[quant][0]}')
    known = {name: (size, digest) for q in QUANTS for name, _, size, digest in local_files(q)}
    if arch == NANO_ARCH:
        known[NANO_DRAFT[0]] = NANO_DRAFT[1:]
        draft = os.path.join(os.path.dirname(first), NANO_DRAFT[0])
        if os.path.isfile(draft):
            paths.append(draft)
        else:
            say(f'note: its draft block, {NANO_DRAFT[0]}, is not next to it, so replies are slower; download fetches it')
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
    say(f'{QUANTS[is_quant][0]}, {len(paths)} files, {sum(map(os.path.getsize, paths)) / 2**30:.1f} GiB' + (', checksums right' if sha else ''))
    return first, is_quant


def find_encoder(where, encoder):
    where = os.path.abspath(os.path.expanduser(where))
    if not os.path.exists(where):
        raise Bad(f'no such file or folder: {where}')
    _, size, digest = encoder
    paths = [where] if os.path.isfile(where) else []
    for folder, files in walk(where):
        paths += [os.path.join(folder, name) for name in files if name.endswith('.gguf')]
    for p in paths:
        if os.path.isfile(p) and os.path.getsize(p) == size and sha256(p) == digest:
            return p
    raise Bad(f'{where} is not the image encoder Elbowroom runs with this model' if os.path.isfile(where) else f'the image encoder is not under {where}')


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _sha256(f)


def _sha256(f):
    h = hashlib.sha256()
    while block := f.read(1 << 22):
        h.update(block)
    return h.hexdigest()


def link_parts(folder, files, places):
    """Links the files that are in `places` already, under the names they have in `folder`."""
    os.makedirs(folder, exist_ok=True)
    for name, path, size, digest in files:
        at = os.path.join(folder, name)
        if os.path.exists(at) or os.path.exists(at + '.part'):
            continue
        for p in (os.path.join(d, os.path.basename(path)) for place in places for d, _ in walk(place)):
            if os.path.isfile(p) and os.path.getsize(p) == size:
                say(f'{os.path.basename(p)} is here already; checking its checksum ...')
                if sha256(p) != digest:
                    say(f'note: the checksum of {p} is wrong; not used')
                    continue
                if os.path.islink(at):  # to a file that is gone
                    os.unlink(at)
                try:
                    os.symlink(os.path.realpath(p), at)
                except OSError as e:
                    raise Bad(f'no link to {p} could be made in {folder}: {e.strerror}. Choose a folder on another disk')
                say(f'linked {p}; keep that file')
                break


def fetch(folder, files, base=BASE):
    """`files`: (name here, path in the repository, bytes, sha256). `base`: the repository."""
    os.makedirs(folder, exist_ok=True)
    todo = 0
    for name, _, size, _ in files:
        at = os.path.join(folder, name)
        part = at + '.part'
        todo += 0 if os.path.exists(at) else size - (os.path.getsize(part) if os.path.exists(part) else 0)
    free = shutil.disk_usage(folder).free
    if todo + (1 << 30) > free:
        raise Bad(f'{todo / 2**30:.0f} GiB to fetch and {free / 2**30:.0f} GiB free in {folder}')
    for name, path, size, digest in files:
        at = os.path.join(folder, name)
        if os.path.exists(at):
            if os.path.getsize(at) != size:
                raise Bad(f'{at} is there with another size; move it away first')
            say(f'{os.path.basename(at)} is there already')
            continue
        part = at + '.part'
        if not (os.path.exists(part) and os.path.getsize(part) == size):
            say(f'fetching {os.path.basename(at)}, {size / 2**30:.1f} GiB')
            if subprocess.run(['curl', '-fL', '--retry', '5', '-C', '-', '-o', part, base + path]).returncode != 0:
                raise Bad('the download broke off; run this again with the same folder and it goes on from there')
        say('checking its checksum ...')
        if os.path.getsize(part) != size or sha256(part) != digest:
            raise Bad(f'{part}: the checksum is wrong; delete it and run this again')
        os.rename(part, at)


def main(args):
    flags = [a for a in args if a.startswith('--')]
    args = [a for a in args if not a.startswith('--')]
    quant = next((f[len('--quant='):] for f in flags if f.startswith('--quant=')), None)
    if unknown := [f for f in flags if f != '--sha' and not f.startswith('--quant=')]:
        raise Bad(f'unknown option {unknown[0]}')
    if quant is not None and quant not in QUANTS:
        raise Bad(f'no quant {quant!r}; there are {", ".join(QUANTS)}')
    encoder, base = (NANO_ENCODER, NANO_BASE) if quant == 'nano-q4' else (ENCODER, BASE)
    match args:
        case ['check', where]:
            print(check(where, '--sha' in flags, quant)[0])
        case ['quant', where]:
            print(check(where, False)[1])
        case ['download'] | ['download', _] | ['download', _, _]:
            quant = quant or 'q6'
            models = os.path.expanduser(os.path.join('~', 'models'))
            folder = os.path.abspath(os.path.expanduser(args[1]) if len(args) > 1 else os.path.join(models, QUANTS[quant][0]))
            if quant.endswith('-q8table'):
                link_parts(folder, local_files(quant), [os.path.dirname(folder), models] + [os.path.abspath(os.path.expanduser(a)) for a in args[2:]])
            if quant == 'nano-q4':
                fetch(folder, [*local_files(quant), (NANO_DRAFT[0], *NANO_DRAFT)], NANO_BASE)
            else:
                fetch(folder, local_files(quant))
            print(check(folder, False, quant)[0])
        case ['image-encoder', folder]:
            folder = os.path.abspath(os.path.expanduser(folder))
            fetch(folder, [(encoder[0], *encoder)], base)
            print(os.path.join(folder, encoder[0]))
        case ['find-encoder', where]:
            print(find_encoder(where, encoder))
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
