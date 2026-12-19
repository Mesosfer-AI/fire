"""Fire NanoChat experiment. Single T4, default stream, no live autograd graph during step."""
import ctypes as ct
import os
from pathlib import Path
import weakref

P, I, F = ct.c_void_p, ct.c_int, ct.c_float
LIB = Path(__file__).resolve().parents[1] / "target/muon.so"


# Keep the original Gram restart during optimizer initialization. On the
# D12 repeated-batch test, switching after 1 or 5 updates changed the loss.
POLAR_START = 10
WORKSPACE_BYTES = 56 * 1024**2


def workspace_plan(batch, rows, cols, chunk, compact=False, tc=False):
    """Return matrices per launch and capacity in FP32 elements."""
    tc_level = int(tc)
    if tc_level not in (0, 1, 2):
        raise ValueError("tc must be 0, 1, or 2")
    d = min(rows, cols)
    # X, Y, G, M, optional accumulated transform + temp, per-axis sums and norms.
    stride = 2*rows*cols + (4 if chunk > 1 else 2)*d*d + max(rows, cols) + 1
    budget = WORKSPACE_BYTES
    if compact:
        if d != 768 or (chunk > 1 and max(rows, cols) < 4*d):
            raise ValueError("Unsupported compact Muon shape")
        stride = 2*rows*cols + d*d + max(rows, cols) + 1
        budget = 82 * 1024**2
    tile = min(batch, max(1, budget // (4*stride)))
    if tc_level:
        if not compact or max(rows, cols) not in (768, 3072):
            raise ValueError("Tensor Core Muon requires compact D12 tiles")
        # Preserve the compact tile count and reserve FP16 operands for X, transform, and optional s2.
        extra = (rows*cols + (2 if tc_level == 2 and chunk > 1 else 1)*d*d) // 2
        return tile, tile*(stride + extra) + 7
    return tile, tile*stride


def pointer(t):
    if str(t.device) not in ("cuda", "cuda:0") or not t.is_contiguous():
        raise ValueError("Expected contiguous CUDA:0 storage")
    try:
        ptr = t.data_ptr()
    except Exception:
        base = t.untyped_storage().data_ptr()
        if not base:
            raise ValueError("Expected contiguous CUDA:0 storage")
        ptr = base + 4 * int(t.storage_offset)
    if not ptr:
        raise ValueError("Expected contiguous CUDA:0 storage")
    return int(ptr)


class Engine:
    def __init__(self, fire, groups, coeff, gram):
        self.fire = fire
        self.lib = ct.CDLL(str(LIB))
        self.lib.init_muon.argtypes = [ct.POINTER(P)]
        self.lib.close_muon.argtypes = [P]
        self.lib.muon.argtypes = [P, ct.POINTER(P), P, P, P, P, I, I, I, F, F, F, F, ct.POINTER(F), I, I, I, I, I, F]
        self.handle = P()
        if self.lib.init_muon(ct.byref(self.handle)):
            raise RuntimeError("cuBLAS initialization failed")
        weakref.finalize(self, self.lib.close_muon, self.handle)
        self.coeff = (F * (3*len(coeff)))(*(v for row in coeff for v in row))
        self.grad_scale = 1.0
        self.symmetric = gram and os.environ.get("FIRE_MUON_SYMMETRIC") == "1"
        self.compact = self.symmetric and os.environ.get("FIRE_MUON_COMPACT") == "1"
        self.polar = int(os.environ.get("FIRE_MUON_POLAR", "0")) if self.compact else 0
        if self.polar not in (0, 5):
            raise ValueError("FIRE_MUON_POLAR must be 0 or 5")
        tc_env = os.environ.get("FIRE_MUON_TC", "0")
        if tc_env not in ("0", "1", "2"):
            raise ValueError("FIRE_MUON_TC must be 0, 1, or 2")
        self.tc_level = int(tc_env)
        self.tc = self.tc_level > 0
        if self.tc and (not self.compact or self.polar):
            raise ValueError("Tensor Core Muon requires compact mode without polar")
        self.updates = {}
        self.groups = {}
        capacity = 0
        self.stats = dict(polar=self.polar, polar_start=POLAR_START if self.polar else None, polar_calls=0, compact=self.compact, symmetric=self.symmetric, mode="gram" if gram else "native", calls=0, gram_calls=0, layouts=[])
        self.stats["tc"] = self.tc
        self.stats["tc_level"] = self.tc_level
        for group in groups:
            params = group["params"]
            b = len(params)
            r, c = params[0].shape
            d, l = min(r,c), max(r,c)
            if not (0 < b <= 64 and d > 0 and d % 32 == l % 32 == 0 and b*r*c < 2**31):
                raise ValueError((b,r,c))
            if any(p.dtype != fire.float32 or tuple(p.shape) != (r,c) or
                   str(p.device) not in ("cuda","cuda:0") for p in params):
                raise ValueError("Requires homogeneous CUDA FP32 matrices")
            chunk = 3 if gram and l >= 2*d else 1
            compact = self.compact and d == 768 and (chunk == 1 or l >= 4*d)
            self.updates[id(group)] = 0
            tile, needed = workspace_plan(b, r, c, chunk, compact, self.tc_level if compact else 0)
            capacity = max(capacity, needed)
            weights = fire.stack(params)
            address = pointer(weights)
            from fire.nn_utils_ext import _swap_data
            for i, p in enumerate(params):
                _swap_data(p, weights.select(0,i), p.requires_grad, "Muon")
                if pointer(p) != address + 4*i*r*c:
                    raise RuntimeError("Parameter is not a view of its persistent group")
            mom = fire.zeros((b,r,c), device="cuda", dtype=fire.float32)
            var = fire.zeros((b,r,1) if r>=c else (b,1,c), device="cuda", dtype=fire.float32)
            self.groups[id(group)] = (weights, mom, var, chunk, tile, compact,
                                      address, pointer(mom), pointer(var))
            self.stats["layouts"].append([b,r,c,chunk,tile])
        self.work = fire.empty((capacity,), device="cuda", dtype=fire.float32)
        self.work_ptr = pointer(self.work)
        self.stats["workspace_bytes"] = capacity*4

    def reduce(self, group, world_size):
        if world_size != 1:
            raise ValueError("Native experiment requires one rank")
        return [g if g.is_contiguous() else g.contiguous() for g in (p.grad for p in group["params"])]

    def compute(self, group, info, gather_list, rank):
        weights, mom, var, chunk, tile, compact, w, m, v = self.groups[id(group)]
        b,r,c = weights.shape
        steps = group["ns_steps"]
        if rank or len(info)!=b or not 1 <= steps <= len(self.coeff)//3 or any(
                g.dtype != self.fire.float32 or tuple(g.shape)!=(r,c) for g in info):
            raise ValueError("Unexpected Muon gradients or polynomial degree")
        polar = (compact and self.polar == steps == 5 and max(r,c) == 3072
                 and self.updates[id(group)] >= POLAR_START)
        if polar:
            chunk = 5
        work = self.work_ptr
        compact_mode = int(compact) * (1 + self.tc_level)
        grad_scale = float(self.grad_scale)
        for start in range(0, b, tile):
            part = info[start:start+tile]
            grads = (P*64)(*(pointer(g) for g in part))
            offset = 4*start*r*c
            status = self.lib.muon(self.handle, grads, w+offset, m+offset, v+4*start*max(r,c),
                                   work, len(part), r,c,group["momentum"],group["beta2"],
                                   group["lr"]*max(1,r/c)**0.5,group["weight_decay"],self.coeff,
                                   steps, chunk, int(self.symmetric), compact_mode, int(polar), grad_scale)
            if status:
                raise RuntimeError(f"CUDA Muon failed ({status})")
        self.updates[id(group)] += 1
        self.stats["polar_calls"] += int(polar)
        self.stats["calls"] += 1
        self.stats["gram_calls"] += int(chunk>1)


def install(fire, opt, mode, *, return_engine=False):
    from nanochat.optim import polar_express_coeffs
    groups = [g for g in opt.param_groups if g["kind"]=="muon"
              and all(n%32==0 for n in g["params"][0].shape)]
    if not groups:
        raise ValueError("No aligned Muon groups")
    with fire.no_grad():
        engine = Engine(fire, groups, polar_express_coeffs, mode=="gram")
    reduce, compute = opt._reduce_muon, opt._compute_muon
    def dispatch_reduce(group, world_size):
        return (engine.reduce if id(group) in engine.groups else reduce)(group, world_size)

    def dispatch_compute(group, info, gather_list, rank):
        return (engine.compute if id(group) in engine.groups else compute)(group, info, gather_list, rank)

    opt._reduce_muon = dispatch_reduce
    opt._compute_muon = dispatch_compute
    return engine if return_engine else engine.stats
