"""CPU doubles for the shape rules and semantics of supported FX operators."""
import unittest
import torch
from torch import nn
from torch.nn import functional as F
from k200.graph import compile_module
from k200.solo_torch import bridge
from tests.test_solo_torch import Reference
from tests.compat_torch import models
from tests import compat_decoder


class RefDevice(Reference):
    def op(self, fn, *args):
        self.stats['calls'] += 1
        return fn(*args)

    def tensor(self, x):
        return super().tensor(x.float())

    def bmm(self, a,b,trans_b=False):
        return self.op(super().bmm,a,b,trans_b)

    def relu(self,x):
        return self.op(F.relu,x)

    def lookup(self, w, tokens):
        return self.op(F.embedding,tokens,w)

    def slice(self,x,i,start,end):
        return x.narrow(i,start,end-start).contiguous()

    def rms_norm(self,x,w,eps):
        return self.op(F.rms_norm,x,x.shape[-1:],w,eps)

    def softmax(self,x):
        if torch.isneginf(x).any():
            raise ValueError('Use the mask-safe KL1 path')
        return super().softmax(x)

    def mask_bias(self,mask,allowed):
        return torch.where(mask.bool()==allowed,0.,-torch.inf)

    def causal_mask(self,m,n,past=0):
        return torch.full((m,n),-torch.inf).triu(past+1)

    def pool2d(self,x,k,s,p,maximum=False,include_pad=True):
        return F.max_pool2d(x,k,s,p)if maximum else F.avg_pool2d(x,k,s,p,count_include_pad=include_pad)

    token_ids = staticmethod(torch.as_tensor)
    full = staticmethod(torch.full)
    expand = staticmethod(lambda x,s:x.expand(s).contiguous())
    square = staticmethod(torch.square)
    sqrt = staticmethod(torch.sqrt)
    rsqrt = staticmethod(torch.rsqrt)
    sin = staticmethod(torch.sin)
    cos = staticmethod(torch.cos)
    sub = staticmethod(torch.sub)
    div = staticmethod(torch.div)
    sum = staticmethod(lambda x,i,keep=True:x.sum(i,keepdim=keep))
    mean = staticmethod(lambda x,i,keep=True:x.mean(i,keepdim=keep))
    conv2d = staticmethod(F.conv2d)
    gelu_tanh = staticmethod(lambda x:F.gelu(x,approximate='tanh'))
    adaptive_avg = staticmethod(lambda x,h,w:F.adaptive_avg_pool2d(x,(h,w)))
    clip = staticmethod(torch.clamp)


class ExtendedFX(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)

    def compare(self, model, inputs):
        model.eval()
        with torch.no_grad():
            g=compile_module(model,RefDevice())
            for args in inputs:
                actual=g(*args)
                expected=model(*args)
                torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-4)

    def test_compatibility(self):
        for name in ('encoder','cross','vit','decoder','causal','masked','cnn','mixed','resnet18','mobilenet_v2'):
            with self.subTest(name=name):
                self.compare(*models(name))

    def test_mha(self):
        for batch_first in (False,True):
            m=nn.MultiheadAttention(64,4,batch_first=batch_first)
            q=torch.randn((3,17,64)if batch_first else(17,3,64))
            x=torch.randn(17,64)
            pad=torch.zeros(3,17,dtype=torch.bool)
            pad[2,12:]=True
            self.compare(m,[(q,q,q,pad,True,None,False),(x,x,x),(x,x,x,None,False)])
            layer=nn.TransformerEncoderLayer(64,4,128,batch_first=batch_first,norm_first=True)
            self.compare(layer,[(q,), (q,None,pad)])

    @torch.no_grad()
    def test_transformer_fixtures(self):
        class Count(RefDevice):
            products=projections=0
            def bmm(self,*args):
                self.products+=1
                return super().bmm(*args)
            def linear(self,*args):
                self.projections+=1
                return super().linear(*args)
        for name,(products,projections) in compat_decoder.COUNTS.items():
            m,batches=compat_decoder.models(name)
            m.eval()
            for pack in (True,False):
                with self.subTest(name=name,pack=pack):
                    d=Count()
                    g=compile_module(m,d,pack=pack)
                    for i,(args,kwargs) in enumerate(batches,1):
                        actual=g(*args,**kwargs)
                        expected=m(*args,**kwargs)
                        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-4)
                        self.assertEqual(d.products,i*products)
                        self.assertEqual(d.projections,i*projections)
                        self.assertEqual(d.packs,projections if pack else 0)

    @torch.no_grad()
    def test_decoder_masks(self):
        class Count(RefDevice):
            masks=0
            def mask_bias(self,*args):
                self.masks+=1
                return super().mask_bias(*args)
        m=nn.TransformerDecoder(nn.TransformerDecoderLayer(32,4,64,norm_first=True,
            activation=nn.GELU(approximate='tanh'),layer_norm_eps=.003),3).eval()
        d=Count()
        g=compile_module(m,d)
        tgt,memory=torch.randn(9,32),torch.randn(5,32)
        target=torch.rand(4,9,9)<.2
        target[:,:,0]=False
        cross=torch.rand(4,9,5)<.2
        cross[:,:,0]=False
        cross[:,4,:]=True  # Fully masked cross-attention row gets zero context.
        masks=(target,cross,torch.arange(9)>=7,torch.arange(5)>=4)
        expected=m(tgt,memory,*masks)
        actual=g(tgt,memory,*masks)
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-4)
        self.assertEqual(d.masks,4)  # Boolean conversion is shared by the stack.
        additive=tuple(torch.where(t,-torch.inf,0.) for t in masks)
        torch.testing.assert_close(g(tgt,memory,*additive),expected,atol=1e-5,rtol=1e-4)
        self.assertEqual(d.masks,4)

    def test_transformer_as_submodule(self):
        class Sequence(nn.Module):
            def __init__(self):
                super().__init__()
                layer=nn.TransformerEncoderLayer(32,4,64,norm_first=True,bias=False)
                encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
                self.model=nn.Transformer(32,4,num_decoder_layers=1,dim_feedforward=64,
                                          custom_encoder=encoder,norm_first=True,bias=False)
                self.out=nn.Linear(32,8)
            def forward(self,src,tgt,pad,mask):
                y=self.model(src,tgt,src_key_padding_mask=pad,memory_key_padding_mask=pad,
                             tgt_mask=mask,tgt_is_causal=True)
                return self.out(y)
        pad=torch.zeros(2,11,dtype=torch.bool)
        pad[1,7:]=True
        mask=torch.ones(5,5,dtype=torch.bool).triu(1)
        self.compare(Sequence(),[(torch.randn(11,2,32),torch.randn(5,2,32),pad,mask)])

    def test_decoder_reject_inputs(self):
        m=nn.TransformerDecoderLayer(32,4,64,batch_first=True).eval()
        tgt,memory=torch.randn(2,7,32),torch.randn(2,13,32)
        cases=[
            (tgt,memory,dict(tgt_is_causal=True),'explicit'),
            (tgt,memory,dict(memory_is_causal=True),'explicit'),
            (tgt,memory,dict(tgt_is_causal=1),'boolean'),
            (tgt,memory,dict(tgt_mask=torch.ones(7,7,dtype=torch.int64)),'floating-point'),
            (tgt,memory,dict(memory_mask=torch.zeros(2,7,13)),'mask dimensions'),
            (tgt,memory,dict(memory_key_padding_mask=torch.zeros(13)),'padding'),
            (tgt,memory,dict(tgt_key_padding_mask=torch.zeros(2,13)),'padding'),
            (tgt,memory[0],{},'2D'),
            (tgt,memory[:1],{},'batch'),
            (tgt,memory[:,:,:16],{},'feature'),
            (tgt.bool(),memory,{},'floating-point'),
        ]
        with bridge(RefDevice()) as runs:
            m.to('vulkan')
            for x,y,kwargs,message in cases:
                with self.subTest(message=message),self.assertRaisesRegex(ValueError,message):
                    m(x,y,**kwargs)
            self.assertFalse(runs)

    def test_transformer_reject_modules(self):
        layer=nn.TransformerDecoderLayer(32,4,64)
        custom=nn.TransformerDecoderLayer(32,4,64)
        custom.dropout3=nn.Sigmoid()
        model=nn.Transformer(32,4,1,1,64,batch_first=True)
        invalid=(
            (nn.TransformerDecoderLayer(32,4,64,activation=F.silu),'GELU'),
            (custom,'dropout'),
            (nn.TransformerDecoder(layer,0),'nonempty'),
            (nn.TransformerDecoder(layer,1,nn.RMSNorm(32)),'LayerNorm'),
            (nn.Transformer(32,4,1,1,64,batch_first=True,custom_decoder=nn.Identity()),'decoder'),
            (nn.Transformer(32,4,1,1,64,batch_first=True,custom_encoder=nn.Identity()),'encoder'),
        )
        for m,message in invalid:
            with self.subTest(message=message),self.assertRaisesRegex(ValueError,message):
                compile_module(m.eval(),RefDevice())
        graph=compile_module(model.eval(),RefDevice())
        with self.assertRaisesRegex(ValueError,'nested_tensor'):
            graph(torch.randn(2,7,32),torch.randn(2,3,32),
                  src_key_padding_mask=torch.zeros(2,7,dtype=torch.bool))
        with self.assertRaisesRegex(ValueError,'d_model'):
            graph(torch.randn(2,7,32),torch.randn(2,3,16))
        with self.assertRaisesRegex(ValueError,'eval'):
            compile_module(layer,RefDevice())

    def test_repeated_norm(self):
        m=nn.Sequential(nn.Conv2d(4,4,1,bias=False),nn.BatchNorm2d(4),nn.BatchNorm2d(4))
        with torch.no_grad():
            m[1].bias.fill_(2.)
            m[2].weight.fill_(1.6)
        self.compare(m,[(torch.randn(2,4,6,8),)])

    def test_constant_storage(self):
        class Adds(nn.Module):
            def __init__(self):
                super().__init__()
                self.w=torch.randn(3,8)
            def forward(self,x):
                return torch.sin(x+self.w)
        m=Adds().eval()
        g=compile_module(m,RefDevice())
        m.w.add_(2.)
        with self.assertRaisesRegex(ValueError,'changed'):
            g(torch.randn(3,8))
        m=nn.Linear(8,8).eval()
        g=compile_module(m,RefDevice())
        m.weight.data=torch.zeros_like(m.weight)
        with self.assertRaisesRegex(ValueError,'changed'):
            g(torch.randn(3,8))

    def test_storage_reuse(self):
        m=nn.Linear(4,4).eval()
        g=compile_module(m,RefDevice())
        m.half().float()
        with self.assertRaisesRegex(ValueError,'changed'):
            g(torch.randn(2,4))
        m=nn.Sequential(*(nn.Linear(4,4)for _ in range(3))).eval()
        m[2].weight=m[0].weight
        g=compile_module(m,RefDevice())
        m[2].weight=m[1].weight
        with self.assertRaisesRegex(ValueError,'changed'):
            g(torch.randn(2,4))

    def test_added_hook(self):
        m=nn.Sequential(nn.Linear(4,4)).eval()
        g=compile_module(m,RefDevice())
        with m[0].register_forward_hook(lambda mod,arg,out: out*5):
            with self.assertRaisesRegex(ValueError,'hooks'):
                g(torch.randn(3,4))

    def test_reject_bad_layouts(self):
        class Bad(nn.Module):
            def forward(self,x,y,z):
                return F.scaled_dot_product_attention(x,y,z,enable_gqa=True)
        m=compile_module(Bad().eval(),RefDevice())
        with self.assertRaisesRegex(ValueError,'GQA'):
            m(torch.randn(2,7,3,8),torch.randn(2,3,4,8),torch.randn(2,3,4,8))

    def test_no_cpu_inplace_mutation(self):
        with self.assertRaisesRegex(ValueError,'unshared'):
            compile_module(nn.Sequential(nn.ReLU(inplace=True)).eval(),RefDevice())

    def test_decoder_indices(self):
        m=nn.Embedding(50,16)
        self.compare(m,[(torch.tensor([[3,1,2,0]]),),(torch.tensor(7),)])

    def test_allow_half_explicitly(self):
        model,x=models('half')
        model.eval()
        with self.assertRaisesRegex(ValueError,'FP32'):
            compile_module(model,RefDevice())
        g=compile_module(model,RefDevice(),promote=True)
        torch.testing.assert_close(g(*x[0]),model.float()(x[0][0].float()))


if __name__=='__main__':unittest.main()
