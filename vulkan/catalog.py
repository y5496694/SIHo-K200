#!/usr/bin/env python3
"""Generate a closed set of SPIR-V references at build time. No runtime compiler."""
import itertools
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def descriptor_ids(words, tile, count):
    # Bind every descriptor to a trusted variable ID. The shader supplied at
    # runtime can change a descriptor location, never the target variable.
    slots, sets, groups = {}, {}, []
    cursor = 5
    while cursor < len(words):
        size, op = divmod(words[cursor], 1 << 16)
        if not size or cursor + size > len(words):
            raise ValueError('truncated compiler output')
        args = words[cursor+1:cursor+size]
        if op == 16:  # OpExecutionMode
            groups.append(args[1:])
        if op == 71 and len(args) == 3 and args[1] in (33, 34):  # OpDecorate
            table = slots if args[1] == 33 else sets
            if args[0] in table:
                raise ValueError('repeated descriptor decoration')
            table[args[0]] = args[2]
        if op in (48, 49, 50, 51, 52, 331):  # Specialization or OpExecutionModeId
            raise ValueError('dynamic specialization is outside this contract')
        cursor += size
    if (words[0] != 0x07230203 or words[4] != 0 or groups != [(17, tile, tile, 1)]
            or slots.keys() != sets.keys() or sorted(slots.values()) != list(range(count))
            or any(sets.values())):
        raise ValueError('unexpected reference shader layout')
    return sorted(slots, key=slots.get)


def generate(compiler, dest, remap=None):
    entries = []
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        binary = Path(temp) / 'reference.spv'
        tmp = Path(temp) / 'catalog.inc'
        with tmp.open('w') as out:
            for target, opt, tile, variant in itertools.product(
                    ['1.0','1.1','1.2','1.3'], [False, True], [8,16], range(8)):
                # Variants 0..3 are the four linear transpose combinations.
                kind = 'linear' if variant < 4 else ('gemm', 'gemm', 'grouped', 'scores')[variant-4]
                count = 3 if kind == 'linear' else 4
                flags = variant if kind == 'linear' else 0
                args = [compiler, '--target-env', 'vulkan' + target,
                        '-DKL1_TILE=' + str(tile), '-o', str(binary)]
                if opt:
                    args.append('-Os')
                if remap:
                    # Independent mock fixtures. Never included in the production catalog.
                    args.append('-g')
                if variant == 5:
                    args.append('-DKL1_GATED')
                    flags = 16
                if kind == 'grouped':
                    args.append('-DKL1_GROUPED')
                if kind == 'scores':
                    flags = 2  # Q @ K^T
                if kind == 'linear' and flags & 1:
                    args.append('-DKL1_LEFT_KM')
                if kind == 'linear' and not (flags & 2):
                    args.append('-DKL1_RIGHT_KN')
                args.append(('gemm' if kind == 'grouped' else kind) + '.comp')
                subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
                if remap:
                    mapped = Path(temp) / 'mapped.spv'
                    subprocess.run([remap, '--map', 'all', '-i', binary, '-o', mapped], check=True)
                    data = mapped.read_bytes()
                else:
                    data = binary.read_bytes()
                words = struct.unpack('<%dI' % (len(data)//4), data)
                ids = descriptor_ids(words, tile, count)
                name = 'module_%d' % len(entries)
                out.write('constexpr uint32_t ' + name + '[]={\n')
                for i in range(0, len(words), 16):
                    out.write(','.join(map(str, words[i:i+16])) + ',\n')
                out.write('};\n')
                entries.append('    {%s,%d,Shader::%s,%d,%d,%d,{%s}},' % (
                    name, len(words), kind, tile, flags, count, ','.join(map(str,ids))))
            out.write('constexpr Reference catalog[]={\n' + '\n'.join(entries) + '\n};\n')
        tmp.replace(dest)
    print('Compiled %d SPIR-V %s' % (len(entries), 'remapped debug fixtures' if remap else 'module templates'))


if __name__ == '__main__':
    generate(sys.argv[1], Path(sys.argv[2]), *sys.argv[3:])
