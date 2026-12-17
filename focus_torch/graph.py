"""Lower the fixed Focus plans to differentiable, non-mutating PyTorch operations.

Each arena write becomes a fresh tensor. Resolve strided reads and state updates
once on CPU so subsequent calls preserve autograd history across hops.
"""
import math
import struct
import numpy as np
import torch
from torch.nn import functional as F

STRIDE = 1 << 20


def fp(x):
    return struct.unpack("<f", struct.pack("<i", x))[0]


def addresses(dims, view):
    off, *strides = view
    assert len(strides) == len(dims)
    a = np.full(dims, off, dtype=np.int64)
    for axis, (d, s) in enumerate(zip(dims, strides)):
        if s and d > 1:
            shape = [1] * len(dims)
            shape[axis] = d
            a += np.arange(d).reshape(shape) * s
    return a


class Graph:
    def __init__(self, plan):
        self.plan = plan
        self.index = []
        self.steps = []
        # Untouched padding (for example at the two frequency edges) reads zero.
        self.src = np.zeros(plan["arena"], dtype=np.int64)
        self.lengths = [1]
        state = np.empty(max(f+n for _, n, f in plan["states"]), np.int64)
        for off, n, f in plan["states"]:
            state[f:f+n] = np.arange(off, off+n)
        self.state_size = len(state)
        self.put(state)
        self.inputs = []
        for kind, name, off, shape in plan["ports"]:
            if not kind:
                self.inputs.append((name, shape))
                self.put(np.arange(off, off+math.prod(shape)))
        for i, (kind, args) in enumerate(plan["ops"]):
            try:
                self.lower(kind, args)
            except Exception as e:
                raise ValueError((i, kind, args)) from e
        self.outputs = {name: self.view(shape, (off, *np.empty(shape, "u1").strides))
                        for kind, name, off, shape in plan["ports"] if kind}
        self.next_state = self.read(state)
        self.src = None
        self.device = torch.device("cpu")

    def put(self, addr):
        n = addr.size
        assert n < STRIDE
        self.src[addr.ravel()] = len(self.lengths) * STRIDE + np.arange(n)
        self.lengths.append(n)

    def read(self, addr):
        ids = self.src[addr]
        assert ids.min() >= 0
        shape = tuple(ids.shape)
        idx = int(ids.flat[0] // STRIDE)
        if ids.min() // STRIDE == ids.max() // STRIDE:
            delta = ids - idx * STRIDE
            start = int(delta.flat[0])
            strides = tuple(int(delta.take(1, axis=j).flat[0]-start) if n > 1 else 0
                            for j, n in enumerate(shape))
            if min(strides) >= 0 and np.array_equal(delta, addresses(shape, (start, *strides))):
                def view(t):
                    a = t[idx]
                    return a.as_strided((a.size(0), *shape), (a.stride(0), *strides),
                                        a.storage_offset() + start)
                return view
        # Concatenate producers once and gather in the consumer's logical order.
        sources, which = np.unique(ids.ravel() // STRIDE, return_inverse=True)
        sources = sources.tolist()
        bases = np.cumsum([0] + [self.lengths[i] for i in sources])
        slot = len(self.index)
        self.index.append(torch.from_numpy(bases[which] + ids.ravel() % STRIDE))

        def gather(t):
            a = torch.cat([t[i] for i in sources], dim=1) if len(sources) > 1 else t[sources[0]]
            return a.index_select(1, self.index[slot]).view(a.size(0), *shape)
        return gather

    def view(self, dims, spec):
        return self.read(addresses(dims, spec))

    def operand(self, dims, spec):
        if spec[0] == -1:
            v = self.view(dims, spec[1:])
            return lambda t, w: v(t)
        key, off, *stride = spec
        return lambda t, w: w[key].as_strided(dims, stride, off)

    def emit(self, dims, dst, fn):
        self.steps.append(fn)
        self.put(addresses(dims, dst))

    def epilogue(self, spec, m, n):
        bias, act, slope, scale, shift, res, s0, s1 = spec
        residual = self.view((m, n), (res, s0, s1)) if res >= 0 else None

        def apply(x, t, w):
            if bias >= 0:
                x = x + w[bias]
            if act == 5:
                x = torch.where(x < 0, x * w[slope], x)
            elif act:
                x = (None, F.gelu, F.relu, torch.sigmoid, torch.tanh)[act](x)
            if scale >= 0:
                x = x * w[scale]
            if shift >= 0:
                x = x + w[shift]
            if residual:
                x = x + residual(t)
            return x
        return apply

    def lower(self, kind, a):
        if kind in ("linear", "norm", "softmax"):
            i, rs, o, os, m = a[:5]
            k = a[5]
            x = self.view((m, k), (i, rs, 1))
            if kind == "linear":
                n, wi = a[6:8]
                epi = self.epilogue(a[8:], m, n)
                fn = lambda t, w: epi(x(t) @ w[wi].view(k, n), t, w)
            elif kind == "norm":
                n, eps = k, fp(a[8])
                fn = lambda t, w: F.layer_norm(x(t), (k,), w[a[6]], w[a[7]], eps)
            else:
                n = k
                op = F.log_softmax if a[6] else F.softmax
                fn = lambda t, w: op(x(t), dim=-1)
            self.emit((m, n), (o, os, 1), fn)
        elif kind == "conv":
            ci, hi, wi = a[4:7]
            co, ho, wo = a[11:14]
            kh, kw, sh, sw, dh, dw, ph, pw, groups, rev, wid = a[14:25]
            x = self.view((ci, hi, wi), a[:4])
            epi = self.epilogue(a[25:], ho*wo, co)

            def conv(t, w):
                weight = w[wid].view(kh, kw, ci//groups, co)
                args = dict(stride=(sh, sw), padding=(ph, pw), dilation=(dh, dw), groups=groups)
                if rev:
                    kernel = weight.view(kh, kw, ci//groups, groups, co//groups)
                    kernel = kernel.permute(3, 2, 4, 0, 1).reshape(ci, co//groups, kh, kw)
                    y = F.conv_transpose2d(x(t), kernel, **args)
                else:
                    y = F.conv2d(x(t), weight.permute(3, 2, 0, 1), **args)
                assert y.shape[2:] == (ho, wo)
                return epi(y.flatten(2).transpose(1, 2), t, w).transpose(1, 2)
            self.emit((co, ho, wo), a[7:11], conv)
        elif kind == "gru":
            seq, batch, ni, h0, rs = a[3:8]
            nh, wi, wr, bi, br, rev, _ = a[11:]
            x = self.view((seq, batch, ni), (*a[:3], 1))
            initial = self.view((batch, nh), (h0, rs, 1)) if h0 != -1 else None

            def gru(t, w):
                v = x(t)
                b = v.shape[0]
                ht = initial(t).reshape(1, b*batch, nh) if initial else v.new_zeros(1, b*batch, nh)
                v = v.transpose(0, 1).reshape(seq, b*batch, ni)
                if rev:
                    v = v.flip(0)
                weights = [w[j] for j in (wi, wr, bi, br)]
                if seq == 1:
                    out = torch._VF.gru_cell(v[0], ht[0], *weights).unsqueeze(0)
                else:
                    out, _ = torch._VF.gru(v, ht, weights, True, 1, 0., torch.is_grad_enabled(),
                                           False, False)
                if rev:
                    out = out.flip(0)
                return out.view(seq, b, batch, nh).transpose(0, 1)
            self.emit((seq, batch, nh), (*a[8:11], 1), gru)
        elif kind == "copy":
            x = self.view(a[:4], a[4:9])
            self.emit(a[:4], a[9:], lambda t, w: x(t))
        elif kind == "binary":
            op = (torch.add, torch.sub, torch.mul, torch.div)[a[0]]
            x, y = self.operand(a[1:5], a[5:11]), self.operand(a[1:5], a[11:17])
            self.emit(a[1:5], a[17:], lambda t, w: op(x(t, w), y(t, w)))
        elif kind == "unary":
            lo, hi = fp(a[1]), fp(a[2])
            op = {6: torch.sqrt, 10: lambda x: x.clamp(lo, hi), 13: torch.square}[a[0]]
            x = self.operand(a[3:7], a[7:13])
            self.emit(a[3:7], a[13:], lambda t, w: op(x(t, w)))
        elif kind == "reduce":
            op = {1: torch.mean, 3: torch.linalg.vector_norm}[a[0]]
            x = self.view(a[1:3], a[3:6])
            self.emit((a[1],), a[8:10], lambda t, w: op(x(t), dim=-1))
        elif kind == "rfft":
            x = self.view((a[1],), (a[0], 1))
            self.emit((a[1]//2+1, 2), a[3:6], lambda t, w: torch.view_as_real(torch.fft.rfft(x(t))))
        elif kind == "irfft":
            x = self.view((a[3]//2+1, 2), a[:3])
            self.emit((a[3],), (a[5], 1), lambda t, w: torch.fft.irfft(
                torch.view_as_complex(x(t).contiguous()), n=a[3]))
        elif kind == "matmul":
            b, c, m, k, n = a[:5]
            x = self.view((b, c, m, k), a[5:10])
            y = self.view((b, c, k, n), a[10:15])
            self.emit((b, c, m, n), a[15:20], lambda t, w: x(t) @ y(t))
        else:
            raise ValueError(kind)

    def __call__(self, w, state, **inputs):
        audio = inputs["audio"]
        b = audio.size(0)
        if self.device != audio.device:
            self.index = [i.to(audio.device) for i in self.index]
            self.device = audio.device
        t = [audio.new_zeros(b, 1), state if state is not None else audio.new_zeros(b, self.state_size)]
        for name, shape in self.inputs:
            t.append(inputs[name].reshape(b, math.prod(shape)).contiguous())
        for op in self.steps:
            t.append(op(t, w).reshape(b, -1).contiguous())
        return {name: get(t).reshape(b, -1) for name, get in self.outputs.items()}, self.next_state(t)
