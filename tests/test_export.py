import io
import unittest

import torch
from k200.torch_export import ExportRunner
from tests.test_graph_ops import RefDevice
from tests.compat_torch import models


class Export(unittest.TestCase):
    @torch.no_grad()
    def test_sets(self):
        torch.manual_seed(503)
        for name in ('cnn','decoder','mixed','causal','masked','cross','encoder','vit','resnet18','mobilenet_v2'):
            with self.subTest(name=name):
                m,b=models(name)
                x=b[0]
                ep=torch.export.export(m.eval(),x)
                if name=='decoder':
                    buffer=io.BytesIO()
                    torch.export.save(ep,buffer)
                    buffer.seek(0)
                    ep=torch.export.load(buffer)
                run=ExportRunner(ep,RefDevice())
                torch.testing.assert_close(run(*x),m(*x),atol=1e-5,rtol=1e-4)
                with self.assertRaisesRegex(ValueError,'mismatch'):
                    run(x[0][...,1:],*x[1:])

    @torch.no_grad()
    def test_scalar_output_metadata(self):
        class WithShape(torch.nn.Module):
            def forward(self,x):
                return torch.relu(x.view(-1)),x.shape[-1],True
        x=torch.randn(2,8)
        prog=torch.export.export(WithShape().eval(),(x,))
        run=ExportRunner(prog,RefDevice())
        with self.assertRaisesRegex(ValueError,'stride'):
            run(torch.randn(8,2).t())
        with self.assertRaisesRegex(ValueError,'autocast'),torch.autocast('cpu'):
            run(x)
        torch.testing.assert_close(run(x),WithShape()(x))

    @torch.no_grad()
    def test_blocked(self):
        class Unsupported(torch.nn.Module):
            def forward(self,x):
                return x.sort()
        x=(torch.randn(2,3),)
        with self.assertRaisesRegex(ValueError,'Unsupported'):
            ExportRunner(torch.export.export(Unsupported(),x),RefDevice())
        with self.assertRaisesRegex(ValueError,'private'):
            ExportRunner(torch.export.export(torch.nn.ReLU(inplace=True),x),RefDevice())
