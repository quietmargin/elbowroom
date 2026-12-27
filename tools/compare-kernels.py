#!/usr/bin/env python3
"""Shows which kernels compile to other machine code than at a commit.

  compare-kernels.py [<commit>] [--arch=gfx1201]    the kernels in this folder against those of <commit> (HEAD)

For changes that should leave a card's kernels alone: moved code, or a port that adds a path for another card. It needs
AMD's ROCm kit, not the card. Compared are the instructions, the registers and memory a kernel asks for, and its
parameters. "The same" means the card runs the same code. "Changed" may be no more than other registers, and does not
say whether the change is right; `tools/check.sh quick` and `gate` do.
Ends with 0 if all kernels are the same, 1 if not, 2 if it could not compare. Standard library only."""
import glob
import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = '_rocm_sdk_devel/llvm/bin'
# as in build.rs, but the bare object in place of a bundle
FLAGS = ['-x', 'hip', '--cuda-device-only', '--no-gpu-bundle-output', '-O3', '-std=c++17']


class Bad(Exception):
    pass


def run(args, **how):
    done = subprocess.run(args, capture_output=True, **how)
    if done.returncode != 0:
        raise Bad(f'{os.path.basename(args[0])} failed:\n' + done.stderr.decode('utf-8', 'replace')[-3000:])
    return done.stdout


def find_sdk():
    """The folder with the ROCm kit: ELBOW_ROCM_SDK, then elbowroom.conf, then where build.rs looks."""
    places = [os.environ.get('ELBOW_ROCM_SDK', '')]
    conf = os.path.join(ROOT, 'elbowroom.conf')
    if os.path.isfile(conf):
        places.append(run(['bash', '-c', '. "$1"; printf %s "${ROCM_SDK:-}"', 'sh', conf]).decode())
    for lib in (os.path.join(ROOT, 'rocm/lib'), os.path.expanduser('~/.local/lib')):
        places += sorted(glob.glob(os.path.join(lib, '*', 'site-packages')))
    for p in places:
        if p and os.path.exists(os.path.join(p, BIN, 'clang++')):
            return p
    raise Bad('no ROCm kit found: run ./install.sh, or set ELBOW_ROCM_SDK')


def compile_kernels(sdk, arch, folder, out):
    """Compiles <folder>/kernels/kernels.hip; started here, waited for by the caller."""
    args = [f'{sdk}/{BIN}/clang++', *FLAGS, f'--offload-arch={arch}', f'--rocm-path={sdk}/_rocm_sdk_devel']
    args += [f'-I{sdk}/_rocm_sdk_core/include', 'kernels/kernels.hip', '-o', out]
    return subprocess.Popen(args, cwd=folder, stderr=subprocess.PIPE)


def kernels(sdk, arch, path):
    """Per kernel its instructions, its descriptor and its metadata, as text without addresses."""
    objdump, readelf = f'{sdk}/{BIN}/llvm-objdump', f'{sdk}/{BIN}/llvm-readelf'
    code, name = {}, None
    for line in run([objdump, '-d', '--no-show-raw-insn', f'--mcpu={arch}', path]).decode().split('\n'):
        if m := re.match(r'[0-9a-f]+ <(\w+)>:', line):
            name = m[1]
            code[name] = []
        elif name and line.strip():
            code[name].append(line.split('//')[0].strip())
    for lines in code.values():  # what fills the space up to the next kernel
        while lines and re.match(r's_(code_end|nop)\b', lines[-1]):
            lines.pop()
    described = {}
    for part in re.split(r'\n(?=\s*\.amdhsa_kernel )', run([objdump, '-D', '-j', '.rodata', f'--mcpu={arch}', path]).decode())[1:]:
        described[part.split()[1]] = part.split('.end_amdhsa_kernel')[0]
    noted = {}
    for part in re.split(r'\n  - ', run([readelf, '--notes', path]).decode())[1:]:
        if m := re.search(r'\.symbol:\s+(\w+)\.kd', part):
            noted[m[1]] = part.split('\namdhsa.')[0]
    if not noted or set(noted) != set(described) or not set(noted) <= set(code):
        raise Bad(f'{path}: the compiler output does not look as expected; another version of the ROCm kit?')
    return {k: {'instructions': code[k], 'registers or memory': described[k], 'parameters or metadata': noted[k]} for k in noted}


def main(args):
    arch = next((a[len('--arch='):] for a in args if a.startswith('--arch=')), 'gfx1201')
    if [a for a in args if a.startswith('-') and not a.startswith('--arch=')] or len([a for a in args if a[:1] != '-']) > 1:
        raise Bad(__doc__)
    commit = next((a for a in args if a[:1] != '-'), 'HEAD')
    sdk = find_sdk()
    with tempfile.TemporaryDirectory() as tmp:
        name = run(['git', '-C', ROOT, 'rev-parse', '--short', '--verify', commit + '^{commit}']).decode().strip()
        with tarfile.open(fileobj=io.BytesIO(run(['git', '-C', ROOT, 'archive', name, 'kernels']))) as tar:
            tar.extractall(tmp, filter='data') if hasattr(tarfile, 'data_filter') else tar.extractall(tmp)
        outs = [os.path.join(tmp, 'then.o'), os.path.join(tmp, 'now.o')]
        jobs = [(folder, compile_kernels(sdk, arch, folder, out)) for folder, out in zip((tmp, ROOT), outs)]
        for (folder, job), which in zip(jobs, (name, 'this folder')):
            errors = job.communicate()[1].decode('utf-8', 'replace')
            if job.returncode != 0:
                raise Bad(f'the kernels of {which} do not compile for {arch}:\n{errors[-3000:]}')
        then, now = (kernels(sdk, arch, out) for out in outs)
    for k in sorted(then.keys() - now.keys()):
        print(f'gone     {k}')
    for k in sorted(now.keys() - then.keys()):
        print(f'new      {k}')
    both = sorted(then.keys() & now.keys())
    changed = [(k, [what for what in then[k] if then[k][what] != now[k][what]]) for k in both]
    changed = [(k, what) for k, what in changed if what]
    for k, what in changed:
        print(f'changed  {k}: {", ".join(what)}')
    print(f'{arch}, {name} against this folder: {len(both) - len(changed)} of {len(then)} kernels the same')
    return 0 if then.keys() == now.keys() and not changed else 1


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv[1:]))
    except Bad as e:
        print(e, file=sys.stderr)
        sys.exit(2)
