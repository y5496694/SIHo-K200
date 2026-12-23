"""Offline GGUF importer tests. No model is required for the synthetic cases."""
from contextlib import ExitStack
import io
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dense_quantize import convert_gguf as g
from dense_quantize.compare_heads import compare
from dense_quantize import requantize as q
import numpy as np


def string(value):
    return struct.pack('<Q', len(value)) + value


def field(key, kind, value):
    return string(key) + struct.pack('<I', kind) + value


# These fields are small on purpose. The tests exercise both GGUF readers
# and the same validation and rewriting path used with the full model.
FIELDS = [
    field(b'general.architecture', 8, string(b'qwen35')),
    field(b'general.file_type', 4, struct.pack('<I', 15)),
    field(b'qwen35.block_count', 4, struct.pack('<I', 64)),
    field(b'tokenizer.ggml.tokens', 9, struct.pack('<IQ', 8, 2) + string(b'ab') + string(b'c')),
    field(b'tokenizer.ggml.token_type', 9, struct.pack('<IQii', 5, 2, 1, 1)),
    field(b'tokenizer.ggml.merges', 9, struct.pack('<IQ', 8, 1) + string(b'a b')),
]
Q8 = struct.pack('<e', 1 / 8) + bytes([240] * 32)
Q4K = struct.pack('<ee', 1 / 8, 0.) + bytes([1] * 12) + bytes([85] * 128)
TENSORS = [
    ('output.weight', (512, 4), 'Q8_0', Q8 * 64),
    ('output_norm.weight', (512,), 'F32', struct.pack('<f', 0.125) * 512),
    ('token_embd.weight', (512, 4), 'Q4_K', Q4K * 8),
    ('blk.0.attn_norm.weight', (512,), 'F16', struct.pack('<e', 0.75) * 512),
]


def gguf(fields=FIELDS, tensors=TENSORS):
    header = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, len(tensors), len(fields)))
    header.extend(b''.join(fields))
    data = bytearray()
    for name, shape, kind, payload in tensors:
        header += string(name.encode())
        header += struct.pack('<I' + 'Q' * len(shape) + 'IQ', len(shape), *shape, g.TYPE[kind], len(data))
        data += payload
    header += bytes(-len(header) % 32)
    return bytes(header + data)


class Blocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = g.load()

    def test_layout(self):
        self.assertEqual(len(g.TARGET), 755)
        self.assertEqual(sum(kind == 'Q4_0' for shape, kind in g.TARGET.values()), 402)
        self.assertEqual(g.TARGET['blk.62.attn_qkv_gate.weight'], ((5120, 16384), 'Q4_0'))
        self.assertEqual(g.TARGET['blk.63.attn_q.weight'], ((5120, 12288), 'Q4_0'))

    def test_decoders(self):
        for kind, raw, expected in [
                ('Q8_0', Q8 * 8, -2.0),
                ('Q5_0', (struct.pack('<eI', 0.125, 0xffffffff) + bytes([85] * 16)) * 8, 0.625),
                ('Q4_K', Q4K, 0.625),
                ('Q5_K', Q4K[:16] + bytes(32) + Q4K[16:], 0.625),
                ('Q6_K', bytes(192) + bytes([1] * 16) + struct.pack('<e', 1 / 256), -0.125),
                ('F32', struct.pack('<f', 1.125) * 256, 1.125),
                ('F16', struct.pack('<e', 0.5) * 256, 0.5),
                ('BF16', struct.pack('<H', 0x3f80) * 256, 1.)]:
            with self.subTest(kind=kind):
                out, loss = g.transform(self.lib, raw, 256, kind, 'Q4_0')
                self.assertEqual(out, (struct.pack('<e', -expected / 8) + bytes(16)) * 8)
                self.assertEqual(loss, (256, 256 * expected ** 2, 0., 0.))
                self.assertEqual(g.transform(self.lib, out, 256, 'Q4_0', 'Q4_0'), (out, None))

    def test_fp32_norms(self):
        for kind, raw in (('F16', struct.pack('<e', -0.75)), ('BF16', struct.pack('<H', 0xbf40))):
            out, loss = g.transform(self.lib, raw * 3, 3, kind, 'F32')
            self.assertEqual(out, struct.pack('<f', -0.75) * 3)
            self.assertIsNone(loss)

    def test_reject_bad_weights(self):
        for kind, raw in (('F32', struct.pack('<f', np.nan) * 256),
                          ('Q8_0', struct.pack('<e', np.inf) + Q8[2:] + Q8 * 7),
                          ('Q4_K', Q4K[:-1])):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                g.transform(self.lib, raw, 256, kind, 'Q4_0')
        with self.assertRaises(ValueError):
            g.nbytes('Q4_K', 255)

    def test_bounded_batches(self):
        width = 17408
        payload = bytes(width * 63 * 2)
        src = io.BytesIO(payload)
        tensors = {'blk.0.ffn_down.weight': dict(offset=0, type='F16', shape=[width, 63])}
        chunks = list(g.batches(src, tensors))
        self.assertEqual([x[1] for x in chunks], [0, 60])
        self.assertEqual([x[3] for x in chunks], [60 * width, 3 * width])
        self.assertEqual(b''.join(x[2] for x in chunks), payload)

    @unittest.skipUnless(g.MIXED.is_file() and q.DEST.is_file(), 'requires the local 27B model pair')
    def test_station_headers_and_sample(self):
        layout = g.plan(self.lib, g.MIXED)
        self.assertEqual(layout.size, q.DEST.stat().st_size)
        with q.DEST.open('rb') as installed, g.MIXED.open('rb') as source:
            self.assertEqual(layout.header, installed.read(len(layout.header)))
            _, _, tensors = g.read_index(q.DEST)
            for name in ('token_embd.weight', 'blk.0.attn_qkv_gate.weight',
                         'blk.3.attn_output.weight', 'blk.63.ffn_down.weight'):
                item = layout.tensors[name]
                width = item['shape'][0]
                kind = item['type']
                source.seek(item['offset'])
                raw = source.read(g.nbytes(kind, width))
                expected, _ = g.transform(self.lib, raw, width, kind, 'Q4_0')
                installed.seek(tensors[name]['offset'])
                self.assertEqual(expected, installed.read(len(expected)))


class Conversion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = g.load()

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        parent = q.HERE / 'build'
        parent.mkdir(exist_ok=True)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=parent)))
        self.src = self.root / '원본.gguf'
        self.dst = self.root / '변환.gguf'
        self.src.write_bytes(gguf())
        arch, tok = g.fingerprints(gguf())
        target = {k: (shape, g.TARGET[k][1]) for k, shape, *_ in TENSORS}
        for name, value in (('ARCH', arch), ('TOKENIZER', tok), ('TARGET', target)):
            stack.enter_context(patch.object(g, name, value))

    def test_end_to_end(self):
        report = g.run(self.lib, self.src, self.dst)
        self.assertEqual(report['destination_bytes'], self.dst.stat().st_size)
        self.assertEqual(report['requantization_error']['output.weight']['rmse'], 0.)
        meta, offset, tensors = g.read_index(self.dst)
        self.assertEqual((meta['general.file_type'], meta['general.quantization_version']), (2, 2))
        out = self.dst.read_bytes()
        self.assertEqual(g.fingerprints(out), (g.ARCH, g.TOKENIZER))
        self.assertEqual(out[offset:offset + 1152], (struct.pack('<e', 0.25) + bytes(16)) * 64)
        for name, item in tensors.items():
            self.assertEqual(item['type'], g.TARGET[name][1])
        check = g.run(self.lib, self.src, self.dst, workers=1, verify=True)
        self.assertEqual(check.pop('verified_tensors'), 4)
        self.assertEqual(check, report)
        self.assertEqual(self.src.read_bytes(), gguf())
        self.assertEqual(self.dst.stat().st_mode & 0o777, 0o600)

    def test_equal_and_changed_heads(self):
        g.run(self.lib, self.src, self.dst)
        r = compare(self.lib, self.src, self.dst, self.dst)
        self.assertEqual((r['differing_output_bytes'], r['other_identical_tensors']), (0, 3))
        self.assertEqual(r['first']['rmse'], 0.)
        _, offset, tensors = g.read_index(self.dst)
        data = bytearray(self.dst.read_bytes())
        data[offset + 2] ^= 1
        data[tensors['token_embd.weight']['offset'] + 2] ^= 1
        changed = self.root / 'changed.gguf'
        changed.write_bytes(data)
        r = compare(self.lib, self.src, self.dst, changed)
        self.assertEqual(r['differing_output_bytes'], 1)
        self.assertGreater(r['second']['rmse'], 0.)
        self.assertEqual(r['other_changed_tensors'], ['token_embd.weight'])

    def test_second_import_is_lossless(self):
        g.run(self.lib, self.src, self.dst)
        second = self.root / 'again.gguf'
        report = g.run(self.lib, self.dst, second)
        self.assertEqual(self.dst.read_bytes(), second.read_bytes())
        self.assertEqual(report['requantization_error'], {})
        self.assertEqual(report['source_sha256'], report['destination_sha256'])

    def test_refuse_invalid_metadata(self):
        for extra in (field(b'split.no', 2, struct.pack('<H', 0)),
                      field(b'general.quantization_version', 4, struct.pack('<I', 1)),
                      field(b'general.type', 8, string(b'adapter')),
                      field(b'tokenizer.chat_template', 8, string(b'changed')),
                      FIELDS[0]):
            self.src.write_bytes(gguf(FIELDS + [extra]))
            with self.assertRaises(ValueError):
                g.run(self.lib, self.src, self.dst)
            self.assertFalse(self.dst.exists())

    def test_corrupt_result(self):
        g.run(self.lib, self.src, self.dst)
        data = self.dst.read_bytes()
        for bad in (data[:-1], data + b'!', b'!' + data[1:], data[:-1] + b'!'):
            self.dst.write_bytes(bad)
            with self.assertRaises(ValueError):
                g.run(self.lib, self.src, self.dst, verify=True)
            self.assertEqual(self.dst.read_bytes(), bad)

    def test_bad_source(self):
        for bad in (gguf()[:-1], gguf() + bytes(64), gguf(tensors=TENSORS[:-1]),
                    gguf().replace(b'qwen35', b'qwen25', 1),
                    gguf().replace(b'attn_norm', b'ffn__norm'),
                    gguf().replace(b'a b', b'b a'),
                    gguf().replace(b'block_count', b'block_count'[:-1] + b'x'),
                    gguf(tensors=[('output.weight', (256, 8), 'Q8_0', Q8 * 64)] + TENSORS[1:])):
            self.src.write_bytes(bad)
            with self.assertRaises(ValueError):
                g.run(self.lib, self.src, self.dst)
            self.assertFalse(self.dst.exists())

    def test_atomic_failure(self):
        self.src.write_bytes(gguf().replace(Q8, struct.pack('<e', np.nan) + Q8[2:], 1))
        with self.assertRaises(ValueError):
            g.run(self.lib, self.src, self.dst)
        self.assertEqual(list(self.root.iterdir()), [self.src])

    def test_no_overwrite(self):
        for path in (self.src, self.dst):
            if path == self.dst:
                path.symlink_to(self.root / 'missing')
            with self.assertRaises(FileExistsError):
                g.run(self.lib, self.src, path)
        self.assertTrue(self.dst.is_symlink())
        self.assertFalse((self.root / 'missing').exists())
        self.assertEqual(self.src.read_bytes(), gguf())

    def test_concurrent_destination(self):
        publish = os.link

        def compete(stage, destination):
            destination.write_bytes(b'kept')
            publish(stage, destination)

        with patch.object(g.os, 'link', compete), self.assertRaises(FileExistsError):
            g.run(self.lib, self.src, self.dst)
        self.assertEqual(self.dst.read_bytes(), b'kept')
        self.assertEqual(set(self.root.iterdir()), {self.dst, self.src})

    def test_stable_order(self):
        self.src.write_bytes(gguf(FIELDS[::-1], TENSORS[::-1]))
        g.run(self.lib, self.src, self.dst)
        meta, _, tensors = g.read_index(self.dst)
        self.assertEqual(list(tensors), [t[0] for t in TENSORS[::-1]])
        self.assertEqual(meta['general.file_type'], 2)


if __name__ == '__main__':
    unittest.main()
