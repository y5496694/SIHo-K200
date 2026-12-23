import json
import os
import unittest

@unittest.skipUnless(os.getenv("K200_GUARDED") == "1", "requires ./run and a K200")
class Backend(unittest.TestCase):
    def test_device(self):
        import torch
        from k200 import accelerate
        torch.manual_seed(12)
        torch.set_num_threads(3)
        F = torch.nn.functional
        for pack in (False, True):
            with accelerate(min_macs=0, pack=pack, cache_mb=64) as stats:
                for conv in (False, True):
                    x = torch.randn(2, 64, 12, 12) if conv else torch.randn(80, 128)
                    w = torch.nn.Parameter(torch.randn(128, 64, 3, 3) if conv else torch.randn(96, 128))
                    b = torch.randn(w.size(0))
                    def compute():
                        return F.conv2d(x,w,b,padding=1) if conv else F.linear(x,w,b)
                    for i in range(3):
                        if i == 2:
                            w.mul_(-.7)
                        before = stats.snapshot()
                        out = compute()
                        self.assertEqual(before["calls"]+1, stats.calls)
                        with torch.utils._python_dispatch._pop_mode_temporarily():
                            ref = compute()
                        err = float(torch.linalg.vector_norm(out-ref)/torch.linalg.vector_norm(ref))
                        print(dict(pack=pack, conv=conv, repeat=i, err=err, hits=stats.hits),flush=True)
                        self.assertLess(err, 0.0005)
                        if i == 1:
                            self.assertGreater(stats.hits, before["cached_weight_hits"])
                        else:
                            self.assertEqual(stats.hits, before["cached_weight_hits"])
                print(json.dumps(stats.snapshot()),flush=True)

    def test_shapes(self):
        import torch
        from k200 import accelerate
        torch.manual_seed(17)
        torch.set_num_threads(3)
        F = torch.nn.functional
        x = torch.randn(2, 33, 29, 31).to(memory_format=torch.channels_last)
        w = torch.randn(45, 33, 3, 3).to(memory_format=torch.channels_last)
        a, b = torch.randn(5,31,71), torch.randn(5,77,71).transpose(-1,-2)
        d = torch.randn(33,64)
        for label, fn in [
            ("stride", lambda: F.conv2d(x, w, padding=1, stride=2)),
            ("bmm", lambda: torch.bmm(a, b)),
            ("mm", lambda: d @ d.T),
            ("half", lambda: F.linear(d.half(), d.half())),
            ("zero", lambda: F.linear(d, d*0)),
        ]:
            gold = fn()
            with accelerate(min_macs=0) as state:
                out = fn()
                self.assertEqual(state.calls, 1, label)
            error = float((gold.float()-out.float()).norm()/gold.float().norm().clamp_min(1e-8))
            print(label, "relative L2", error, flush=True)
            self.assertLess(error, 0.001 if label=="half" else 0.0005)
            self.assertEqual(gold.stride(),out.stride())
        with accelerate(min_macs=0) as state:
            small = F.conv2d(x, torch.randn(33,1,3,3), groups=33)
            self.assertEqual(small.shape, (2,33,27,29))
            self.assertEqual(state.calls,0)

    def test_vae_tile(self):
        import torch
        from k200 import accelerate
        torch.set_num_threads(3)
        torch.manual_seed(9)
        x = torch.randn(1,128,352,352)
        w = torch.randn(16,128,3,3)
        ref = torch.nn.functional.conv2d(x, w, padding=1)
        with accelerate() as state:
            got = torch.nn.functional.conv2d(x, w, padding=1)
        self.assertGreaterEqual(state.calls, 2)
        self.assertLess(float((got-ref).norm()/ref.norm()), 0.0005)
        print("tiled VAE relative L2", float((got-ref).norm()/ref.norm()),flush=True)
