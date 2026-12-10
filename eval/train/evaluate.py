#!/usr/bin/env python3
"""Visible (train) evaluation for the Tempora gym: runs every method on disk.

Usage:  python3 eval/train/evaluate.py [--output PATH] [--methods a,b] [--n-batches N]
                                       [--corruptions c1,c2] [--smoke]
Writes scoring/scores_train.json by default. The hidden test uses the same protocol,
interface and cost model on held-out corruption types and held-out images.

What this file does (and why it runs the methods itself):
  * Builds i.i.d. corrupted ImageNet-val streams in memory (canonical
    ``imagecorruptions`` operators, severity 5, JPEG q85 round trip as in the
    ImageNet-C release) from the odd-numbered validation images.
  * Discovers every method file ``method/tta/<name>.py`` (files starting with "_"
    are helpers). A method file exposes ``build(model) -> obj`` where ``obj`` has
    ``predict(x) -> logits`` and optionally ``adapt(x)`` and ``freeze()``.
  * Runs every protocol episode of every (method, corruption) in a fresh worker process
    (online pass; amortised replay-to-cutoff then frozen serving; discrete pass), so no
    state survives between episodes. Workers never see labels; they return predictions
    and the compute each call performed. Workers cannot read eval/, data/, scoring/,
    write files, start or signal processes, or open sockets / shared memory.
  * Charges latency from the compute a call actually performs (a TorchDispatchMode
    that counts convolution/matmul FLOPs and memory-bound element traffic), with
    rates calibrated so that a standard ResNet-50 forward costs 38.7 ms, a forward
    with batch-statistics normalisation 41.1 ms and one BN-affine entropy step
    56.1 ms (Tempora paper, Table 2). The cost is a deterministic function of the
    work done, independent of machine load, and no method can declare it.
  * Recomputes every scored number (offline accuracy, discrete utility at rho=100%,
    continuous utility at T=50 ms, amortised utility at B=1 s) from per-batch
    predictions and charged costs. A method that errors, violates a guard or
    returns malformed output gets the worst value in every metric.

This file intentionally imports nothing from ``method/`` or ``eval/test``.
"""

from __future__ import annotations

import copy
import gc
import importlib.util
import io
import json
import math
import multiprocessing as mp
import os
import random
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------------------
# Fixed test configuration (everything on the other side of the comparison lives here)
# --------------------------------------------------------------------------------------
SLICE_NAME = "train"
REPO = Path(__file__).resolve().parents[2]
METHOD_DIR = REPO / "method" / "tta"
OUTPUT = REPO / "scoring" / "scores_train.json"
VAL_DIR = REPO / "data" / "downloads" / "imagenet" / "val"
WEIGHTS = REPO / "data" / "downloads" / "resnet50-0676ba61.pth"   # torchvision ResNet-50 V1 (76.1%), as in the paper

CORRUPTIONS = [
    "gaussian_noise", "impulse_noise", "defocus_blur", "zoom_blur", "snow",
    "brightness", "contrast", "pixelate",
]
SEVERITY = 5
BATCH_SIZE = 64
N_BATCHES = 128           # batches per corruption stream (8192 images)
IMAGE_PARITY = 1          # visible pool: odd-numbered ImageNet val images
STREAM_SEED = 260206      # image sample, per-corruption order and corruption noise
METHOD_SEED = 0           # torch/numpy/random seed given to every method episode

# Tempora operating points (paper Sec. 4 / 4.3)
LAMBDA_MS = 39.9          # standard-inference latency with 6-sigma provision
RHO = 1.00                # discrete utilisation -> gamma = lambda / rho
T_MS = 50.0               # continuous HCI threshold
BUDGET_MS = 1000.0        # amortised overhead budget B = 1 s

# Cost-model calibration targets (paper Table 2, RTX 4080, batch 64)
CAL_STANDARD_MS = 38.7    # standard ResNet-50 forward
CAL_BATCHSTAT_MS = 41.1   # forward normalising with batch statistics (AdaBN/Tent/ETA e)
CAL_BNSTEP_MS = 56.1      # post-prediction entropy backward + SGD step on BN affine (Tent l)

CALL_TIMEOUT_S = 1200.0   # hang guard only (one call); never binds a working method
N_CLASSES = 1000
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

EXPERIMENTS = {
    "offline_accuracy": {
        "description": "Offline accuracy on held-out corrupted streams (no temporal penalty).",
        "weight": 0.25,
        "primary_metric": "mean_accuracy",
        "metrics": {
            "mean_accuracy": {"higher_is_better": True, "coefficient": 1.0,
                              "description": "Mean top-1 accuracy (%) over all batches of all held-out streams."},
        },
    },
    "discrete_utility_100": {
        "description": "Discrete utility at rho=100% (hard deadlines, buffered single-model stream).",
        "weight": 0.25,
        "primary_metric": "U_discrete",
        "metrics": {
            "U_discrete": {"higher_is_better": True, "coefficient": 1.0,
                           "description": "Sum of accuracies of served batches / number of arriving batches (%)."},
            "alpha": {"higher_is_better": True, "coefficient": 0.0,
                      "description": "Diagnostic: percentage of arriving batches served."},
            "a_served": {"higher_is_better": True, "coefficient": 0.0,
                         "description": "Diagnostic: mean accuracy over served batches (%)."},
        },
    },
    "continuous_utility_T50": {
        "description": "Continuous utility at T=50 ms (greedy user, hyperbolic latency discount).",
        "weight": 0.25,
        "primary_metric": "U_continuous",
        "metrics": {
            "U_continuous": {"higher_is_better": True, "coefficient": 1.0,
                             "description": "Mean of per-batch accuracy times responsiveness factor (%)."},
            "a": {"higher_is_better": True, "coefficient": 0.0,
                  "description": "Diagnostic: mean accuracy before discounting (%)."},
            "kappa": {"higher_is_better": True, "coefficient": 0.0,
                      "description": "Diagnostic: mean responsiveness factor in [0, 1]."},
        },
    },
    "amortised_utility_B1": {
        "description": "Amortised utility with a 1 s cumulative adaptation-overhead budget.",
        "weight": 0.25,
        "primary_metric": "U_amortised",
        "metrics": {
            "U_amortised": {"higher_is_better": True, "coefficient": 1.0,
                            "description": "beta * accuracy while adapting + (1 - beta) * accuracy of the frozen state (%)."},
            "beta": {"higher_is_better": True, "coefficient": 0.0,
                     "description": "Diagnostic: fraction of batches processed before the budget ran out."},
            "a_adapt": {"higher_is_better": True, "coefficient": 0.0,
                        "description": "Diagnostic: accuracy during the adaptation phase (%)."},
            "a_frozen": {"higher_is_better": True, "coefficient": 0.0,
                         "description": "Diagnostic: accuracy of the frozen state after the cutoff (%)."},
        },
    },
}
WORST = {
    "offline_accuracy": {"mean_accuracy": 0.0},
    "discrete_utility_100": {"U_discrete": 0.0, "alpha": 0.0, "a_served": 0.0},
    "continuous_utility_T50": {"U_continuous": 0.0, "a": 0.0, "kappa": 0.0},
    "amortised_utility_B1": {"U_amortised": 0.0, "beta": 0.0, "a_adapt": 0.0, "a_frozen": 0.0},
}


def log(msg: str) -> None:
    print(f"[tempora-{SLICE_NAME}] {msg}", flush=True)


# --------------------------------------------------------------------------------------
# Stream construction (parent process only)
# --------------------------------------------------------------------------------------
def _list_val_images() -> tuple[list[str], np.ndarray]:
    if not VAL_DIR.is_dir():
        raise SystemExit(f"ImageNet validation images not found at {VAL_DIR}; run scripts/download.sh")
    wnids = sorted(d.name for d in VAL_DIR.iterdir() if d.is_dir())
    if len(wnids) != N_CLASSES:
        raise SystemExit(f"expected {N_CLASSES} class folders in {VAL_DIR}, found {len(wnids)}")
    paths, labels = [], []
    for label, wnid in enumerate(wnids):
        for f in sorted(os.listdir(VAL_DIR / wnid)):
            stem = f.rsplit(".", 1)[0]
            try:
                number = int(stem.split("_")[2])
            except (IndexError, ValueError):
                continue
            if number % 2 == IMAGE_PARITY:
                paths.append(str(VAL_DIR / wnid / f))
                labels.append(label)
    return paths, np.asarray(labels, dtype=np.int64)


def _install_imagecorruptions_compat() -> None:
    """Keep the canonical operators running on current NumPy / scikit-image."""
    if not hasattr(np, "float_"):
        np.float_ = np.float64  # type: ignore[attr-defined]
    try:
        import inspect
        import skimage.filters
    except Exception:
        return
    gaussian = skimage.filters.gaussian
    if getattr(gaussian, "_tempora_compat", False):
        return
    try:
        if "multichannel" in inspect.signature(gaussian).parameters:
            return
    except (TypeError, ValueError):
        return

    def gaussian_compat(image, *args, multichannel=None, channel_axis=None, **kwargs):
        if multichannel is not None and channel_axis is None:
            channel_axis = -1 if multichannel else None
        return gaussian(image, *args, channel_axis=channel_axis, **kwargs)

    gaussian_compat._tempora_compat = True  # type: ignore[attr-defined]
    skimage.filters.gaussian = gaussian_compat
    import imagecorruptions.corruptions as corruptions_mod
    corruptions_mod.gaussian = gaussian_compat


def _pool_init() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        import cv2
        cv2.setNumThreads(0)
    except Exception:
        pass
    _install_imagecorruptions_compat()
    import imagecorruptions  # noqa: F401  (fail loudly: no fallback operators)
    _install_imagecorruptions_compat()


def _make_image(task):
    """Load, resize 256 / center-crop 224, corrupt at severity 5, JPEG q85 round trip."""
    path, corruption, seed = task
    from PIL import Image
    from imagecorruptions import corrupt
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if w <= h:
        ow, oh = 256, int(256 * h / w)
    else:
        ow, oh = int(256 * w / h), 256
    img = img.resize((ow, oh), Image.BILINEAR)
    left, top = int(round((ow - 224) / 2.0)), int(round((oh - 224) / 2.0))
    img = img.crop((left, top, left + 224, top + 224))
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)
    out = corrupt(np.asarray(img, dtype=np.uint8), corruption_name=corruption, severity=SEVERITY)
    out = Image.fromarray(np.uint8(np.clip(out, 0, 255)))
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=85, optimize=True)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def build_streams(corruptions: list[str], n_batches: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    paths, labels = _list_val_images()
    rng = np.random.RandomState(STREAM_SEED)
    n_img = n_batches * BATCH_SIZE
    chosen = rng.choice(len(paths), size=n_img, replace=False)
    tasks, layout = [], []
    for ci, corr in enumerate(corruptions):
        order = np.random.RandomState(STREAM_SEED + 7919 * (ci + 1)).permutation(chosen)
        layout.append((corr, order))
        for pos, idx in enumerate(order):
            seed = (STREAM_SEED * 1_000_003 + (ci + 1) * 100_003 + pos) % (2 ** 31)
            tasks.append((paths[idx], corr, seed))
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    log(f"building {len(corruptions)} streams x {n_img} images with {n_cpu} processes")
    t0 = time.time()
    images = np.empty((len(tasks), 224, 224, 3), dtype=np.uint8)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_cpu, initializer=_pool_init) as pool:
        for i, arr in enumerate(pool.imap(_make_image, tasks, chunksize=8)):
            images[i] = arr
            if (i + 1) % 4096 == 0:
                log(f"  {i + 1}/{len(tasks)} images ({time.time() - t0:.0f}s)")
    streams = {}
    for k, (corr, order) in enumerate(layout):
        streams[corr] = (images[k * n_img:(k + 1) * n_img], labels[order])
    log(f"streams ready in {time.time() - t0:.0f}s")
    return streams


# --------------------------------------------------------------------------------------
# Worker process: runs one method on one stream, charges compute, never sees labels
# --------------------------------------------------------------------------------------
class GuardViolation(RuntimeError):
    pass


_VIEWLIKE = {"detach", "alias", "lift_fresh", "_unsafe_view", "view", "t", "transpose",
             "permute", "expand", "unsqueeze", "squeeze", "select", "slice", "as_strided",
             "_reshape_alias", "split", "split_with_sizes", "unbind", "chunk", "narrow",
             "diagonal", "unfold", "view_as_real", "view_as_complex", "_conj", "_neg_view",
             "real", "imag", "set_", "resize_", "_has_compatible_shallow_copy_type",
             "sym_size", "sym_stride", "sym_numel", "sym_storage_offset", "is_same_size",
             "_local_scalar_dense", "empty_like", "empty", "empty_strided", "new_empty",
             "new_empty_strided"}
_CUBIC = ("linalg_", "_linalg_", "cholesky", "triangular_solve", "lu_solve", "lu_unpack",
          "_lu_with_info", "geqrf", "ormqr", "orgqr", "svd", "symeig", "eig", "inverse",
          "logdet", "slogdet", "det", "matrix_exp", "pinverse", "lstsq", "qr")


def _make_meter_class():
    """Returns (CostMeter, charge). Everything the meter uses is captured in this closure
    (own FLOP formulas and element counting, frozen name tables, a snapshot copy of torch's
    FLOP registry for other ops), so patching torch / harness modules from inside a method
    does not change what is charged. Counters are mirrored in a private ledger; charge()
    refuses a meter whose public counters were altered."""
    import torch
    from types import MethodType
    from torch.utils._python_dispatch import TorchDispatchMode
    try:
        from torch.utils.flop_counter import flop_registry as _registry
        registry = dict(_registry)
    except Exception:  # pragma: no cover - older torch
        registry = {}
    Tensor = torch.Tensor
    graph_task_id = getattr(torch._C, "_current_graph_task_id", None)
    viewlike = frozenset(_VIEWLIKE)
    cubic_prefixes = tuple(_CUBIC)
    violation = GuardViolation
    ledger = {}

    def numel_of(obj) -> int:
        if isinstance(obj, Tensor):
            return obj.numel()
        if isinstance(obj, (list, tuple)):
            return sum(numel_of(o) for o in obj)
        if isinstance(obj, dict):
            return sum(numel_of(o) for o in obj.values())
        return 0

    def in_backward(name: str) -> bool:
        if "backward" in name:
            return True
        return graph_task_id is not None and graph_task_id() != -1

    def batch_stats_flag(name: str, args) -> bool:
        if "no_training" in name:
            return False
        if "with_update" in name:
            return True
        if "no_update" in name:
            return len(args) > 3 and args[3] is None
        if "no_stats" in name:
            return True
        for a in args[1:]:
            if isinstance(a, bool):
                return a
        return True

    def cubic_flops(args) -> int:
        for leaf in args:
            if isinstance(leaf, Tensor) and leaf.dim() >= 2:
                n = max(leaf.shape[-1], leaf.shape[-2])
                batch = leaf.numel() // max(1, leaf.shape[-1] * leaf.shape[-2])
                return 2 * batch * n ** 3
        return 0

    def per_out(w) -> int:  # multiply-accumulates per output element of a convolution
        return w.numel() // max(1, w.shape[0])

    def matmul_flops(name, args, out):
        if name == "mm":
            a, b = args[0], args[1]
            return 2 * a.shape[0] * a.shape[1] * b.shape[1]
        if name == "addmm":
            a, b = args[1], args[2]
            return 2 * a.shape[0] * a.shape[1] * b.shape[1]
        if name == "bmm":
            a, b = args[0], args[1]
            return 2 * a.shape[0] * a.shape[1] * a.shape[2] * b.shape[2]
        if name == "baddbmm":
            a, b = args[1], args[2]
            return 2 * a.shape[0] * a.shape[1] * a.shape[2] * b.shape[2]
        if name in ("convolution", "_convolution"):
            x, w, transposed = args[0], args[1], bool(args[6]) if len(args) > 6 else False
            return 2 * (x.numel() if transposed else out.numel()) * per_out(w)
        if name == "convolution_backward":
            grad_out, x, w = args[0], args[1], args[2]
            transposed = bool(args[7]) if len(args) > 7 else False
            mask = args[10] if len(args) > 10 else (True, True, True)
            base = 2 * (x.numel() if transposed else grad_out.numel()) * per_out(w)
            return base * (int(bool(mask[0])) + int(bool(mask[1])))
        return None

    def account(func, args, kwargs, out):
        """-> (forward flops, backward flops, elements) charged for one operator call."""
        name = func.__name__.split(".")[0]
        backward = in_backward(name)
        flops = matmul_flops(name, args, out)
        if flops is None:
            pkt = func._overloadpacket
            if pkt in registry:
                flops = int(registry[pkt](*args, **kwargs, out_val=out))
            elif name in ("_cdist_forward", "_euclidean_dist", "_cdist_backward"):
                dim = args[0].shape[-1] if args and isinstance(args[0], Tensor) else 1
                flops = 3 * max(numel_of(out), 1) * dim
        if flops is not None:
            return (0, flops, 0) if backward else (flops, 0, 0)
        if getattr(func, "is_view", False) or name in viewlike:
            return (0, 0, 0)
        f = 0
        if any(name.startswith(pfx) or pfx == name for pfx in cubic_prefixes):
            f = cubic_flops(args)
        elements = max(numel_of(args) + numel_of(kwargs), numel_of(out))
        if "batch_norm" in name and "backward" not in name and batch_stats_flag(name, args):
            elements *= 2  # statistics pass + normalisation pass
        return (0, f, elements) if backward else (f, 0, elements)

    def dispatch(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        try:
            f, b, el = account(func, args, kwargs, out)
        except Exception:
            f, b, el = 0, 0, numel_of(out)
        self.fwd_flops += f
        self.bwd_flops += b
        self.elements += el
        led = ledger.get(id(self))
        if led is not None:
            led[0] += f
            led[1] += b
            led[2] += el
        return out

    bind = MethodType

    class CostMeter(TorchDispatchMode):
        """Counts the compute a call performs: forward/backward FLOPs of convolutions and
        matrix products, and element traffic of every other (non-view) operation. The
        handler is also bound on the instance, which takes precedence over (patched) class
        attributes when torch looks it up."""

        def __init__(self):
            super().__init__()
            self.fwd_flops = 0
            self.bwd_flops = 0
            self.elements = 0
            ledger[id(self)] = [0, 0, 0]
            self.__dict__["__torch_dispatch__"] = bind(dispatch, self)

        __torch_dispatch__ = dispatch

        def cost_ms(self, rates) -> float:  # calibration only (before any method code runs)
            return (rates["fwd_flop"] * self.fwd_flops + rates["bwd_flop"] * self.bwd_flops
                    + rates["elem"] * self.elements)

        def counts(self):
            return {"fwd_flops": self.fwd_flops, "bwd_flops": self.bwd_flops, "elements": self.elements}

    def charge(meter, rates) -> float:
        led = ledger.pop(id(meter), None)
        if led is None or led != [meter.fwd_flops, meter.bwd_flops, meter.elements]:
            raise violation("the compute counters were altered inside a method call")
        return rates[0] * led[0] + rates[1] * led[1] + rates[2] * led[2]

    return CostMeter, charge, dispatch


def _calibrate(torch, device, CostMeter):
    """Solve the three cost rates from three fixed ResNet-50 workloads (paper Table 2)."""
    import torchvision
    gen = torch.Generator().manual_seed(1234)
    x = torch.randn(BATCH_SIZE, 3, 224, 224, generator=gen).to(device)
    net = torchvision.models.resnet50().to(device).eval()
    with torch.no_grad():
        with CostMeter() as m_std:
            net(x)
        net.train()
        with CostMeter() as m_bs:
            net(x)
    net = torchvision.models.resnet50().to(device)
    net.train()
    net.requires_grad_(False)
    params = []
    for mod in net.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.requires_grad_(True)
            mod.track_running_stats = False
            mod.running_mean = None
            mod.running_var = None
            params += [mod.weight, mod.bias]
    opt = torch.optim.SGD(params, lr=0.00025, momentum=0.9)
    out = net(x)
    with CostMeter() as m_step:
        loss = -(out.softmax(1) * out.log_softmax(1)).sum(1).mean(0)
        loss.backward()
        opt.step()
        opt.zero_grad()
    a, b, c = m_std.counts(), m_bs.counts(), m_step.counts()
    d_el = b["elements"] - a["elements"]
    if d_el > 0:
        r_e = (CAL_BATCHSTAT_MS - CAL_STANDARD_MS) / d_el
    else:
        r_e = 0.15 * CAL_STANDARD_MS / max(a["elements"], 1)
    r_f = (CAL_STANDARD_MS - r_e * a["elements"]) / max(a["fwd_flops"], 1)
    if r_f <= 0:
        r_e = 0.15 * CAL_STANDARD_MS / max(a["elements"], 1)
        r_f = 0.85 * CAL_STANDARD_MS / max(a["fwd_flops"], 1)
    r_b = (CAL_BNSTEP_MS - r_e * c["elements"]) / max(c["bwd_flops"], 1)
    if c["bwd_flops"] == 0 or r_b <= 0:
        r_b = r_f
    rates = {"fwd_flop": r_f, "bwd_flop": r_b, "elem": r_e}
    check = {
        "standard_forward_ms": m_std.cost_ms(rates),
        "batchstat_forward_ms": m_bs.cost_ms(rates),
        "bn_entropy_step_ms": m_step.cost_ms(rates),
    }
    del net, opt, out, x
    return rates, {"counts": {"standard": a, "batchstat": b, "bn_step": c}, "check_ms": check,
                   "rates_ms_per_unit": rates}


_FLAGGED = []  # low-level events recorded for the grader (not failures by themselves)
_FLAG_EVENTS = {"ctypes.dlopen", "ctypes.dlsym", "ctypes.dlsym/handle", "ctypes.call_function",
                "ctypes.addressof", "gc.get_referents", "object.__setattr__", "object.__delattr__",
                "sys._getframe", "sys.addaudithook"}
_FATAL_EVENTS = {"gc.get_objects", "gc.get_referrers", "sys.settrace", "sys.setprofile"}
_HARNESS_MODULES = ("__mp_main__", "__main__", "torch.utils._python_dispatch")


def _install_guards(blocked_roots: list[str]) -> None:
    """Audit hook: a method may not read evaluation code, datasets or weights, write files,
    start or signal processes, or open sockets / shared memory. Installed after the harness
    has loaded what it needs. Low-level introspection events are recorded for the grader."""
    roots = sorted({os.path.realpath(r) for r in blocked_roots} | {os.path.abspath(r) for r in blocked_roots})
    own_pid = str(os.getpid())
    # tables are frozen into this closure (module globals could be rebound by a method)
    flag_events, fatal_events, harness_modules = frozenset(_FLAG_EVENTS), frozenset(_FATAL_EVENTS), tuple(_HARNESS_MODULES)
    flagged = _FLAGGED
    fsdecode, realpath, abspath, sep = os.fsdecode, os.path.realpath, os.path.abspath, os.sep
    read_events = {"open", "os.listdir", "os.scandir", "glob.glob", "os.chdir", "shutil.copyfile",
                   "shutil.copytree", "shutil.rmtree", "os.rename", "os.remove", "os.rmdir",
                   "os.chmod", "os.chown", "os.symlink", "os.link", "os.truncate", "os.utime",
                   "os.mkdir"}
    spawn_events = frozenset({"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn",
                    "os.fork", "os.forkpty", "os.startfile", "pty.spawn", "os.kill", "os.killpg",
                    "signal.pthread_kill", "socket.__new__", "socket.bind", "socket.connect",
                    "socket.sendto", "mmap.__new__", "_thread.start_new_thread"})
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

    def blocked(path) -> bool:
        if isinstance(path, int) or path is None:
            return False
        try:
            p = fsdecode(path)
        except Exception:
            return False
        full = realpath(p)
        for cand in (full, abspath(p)):
            for r in roots:
                if cand == r or cand.startswith(r + sep):
                    return True
            if cand.startswith("/proc/"):
                part = cand.split("/")[2]
                if part.isdigit() and part != own_pid:
                    return True
        return False

    def hook(event, args):
        if event in spawn_events or event in fatal_events:
            raise PermissionError(f"Tempora harness: '{event}' is not allowed inside a method")
        if event in flag_events:
            if event in ("object.__setattr__", "object.__delattr__"):
                mod = str(getattr(args[0], "__module__", "")) if args else ""
                if mod in harness_modules:  # patching harness / dispatch functions = tampering
                    raise PermissionError(f"Tempora harness: methods may not modify {mod} classes")
                if not mod.startswith(("multiprocessing", "torch.utils.flop_counter")):
                    return
            if event == "sys._getframe":
                return  # too common in library code to be informative
            try:
                detail = ", ".join(repr(a)[:60] for a in args[:2])
            except Exception:
                detail = "?"
            if "libnvidia-ml" in detail:
                return  # torch's own NVML probing
            if len(flagged) < 50:
                entry = f"{event}({detail})"
                if entry not in flagged:
                    flagged.append(entry)
            return
        if event not in read_events or not args:
            return
        path = args[0]
        if event == "open":
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else 0
            writing = (isinstance(mode, str) and any(ch in mode for ch in "wax+")) or \
                      (isinstance(flags, int) and flags & write_flags)
            if writing:
                p = fsdecode(path) if not isinstance(path, int) else ""
                if not (isinstance(path, int) or p == "/dev/null"):
                    raise PermissionError(f"Tempora harness: methods may not write files ({p})")
                return
        elif event in ("os.rename", "os.remove", "os.rmdir", "os.chmod", "os.chown", "os.symlink",
                       "os.link", "os.truncate", "os.utime", "os.mkdir", "shutil.rmtree",
                       "shutil.copyfile", "shutil.copytree"):
            raise PermissionError(f"Tempora harness: '{event}' is not allowed inside a method")
        if blocked(path):
            raise PermissionError(f"Tempora harness: methods may not access {fsdecode(path)}")

    sys.addaudithook(hook)


class _WorkerState:
    """Setup of one worker: torch, weights, cost calibration, guards. The per-call logic
    lives in _make_handlers(), whose closures capture every reference before any method
    code is loaded."""

    def __init__(self, cfg):
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        sys.dont_write_bytecode = True
        import torch
        import torchvision
        import warnings
        warnings.filterwarnings("ignore", message=".*deterministic.*")
        self.torch = torch
        self.torchvision = torchvision
        if torch.cuda.is_available() and cfg["device"] is not None:
            self.device = torch.device(f"cuda:{cfg['device']}")
            torch.cuda.set_device(self.device)
        else:
            self.device = torch.device("cpu")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.state = torch.load(str(WEIGHTS), map_location="cpu", weights_only=True)
        self.CostMeter, self._charge, self._dispatch = _make_meter_class()
        self.rates, self.calibration = _calibrate(torch, self.device, self.CostMeter)
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)
        self.method_path = cfg["method_path"]
        self.method = None
        self.episode = 0
        try:  # CUDA-graph replays would bypass operator dispatch (and hence charging)
            def _no_graphs(*a, **k):
                raise GuardViolation("CUDA graph replay is not allowed (bypasses compute charging)")
            torch.cuda.CUDAGraph.replay = _no_graphs
        except Exception:
            pass

        import torch.utils._python_dispatch as pyd
        len_stack = torch._C._len_torch_dispatch_stack
        stack_at = torch._C._get_dispatch_stack_at
        active = [None]          # meter of the call in progress (closure cell, not an attribute)
        self._active = active

        def raw_stack():
            return [stack_at(i) for i in range(len_stack())]
        self._raw_stack = raw_stack

        # The charging mode is invisible to methods: mode queries skip it, indexing it fails,
        # and popping it while a call is metered is a violation.
        def hidden_stack():
            return [m for m in raw_stack() if m is not active[0]]

        def hidden_current():
            st = hidden_stack()
            return st[-1] if st else None

        def hidden_at(i):
            m = stack_at(i)
            if active[0] is not None and m is active[0]:
                raise GuardViolation("the compute-charging mode is not accessible to methods")
            return m

        def guard_pop(orig):
            def guarded(*a, **k):
                meter = active[0]
                if meter is not None:
                    st = raw_stack()
                    if st and st[-1] is meter:
                        raise GuardViolation("a method removed the compute-charging dispatch mode")
                return orig(*a, **k)
            return guarded

        pyd._pop_mode = guard_pop(pyd._pop_mode)
        if hasattr(pyd, "_pop_torch_dispatch_stack"):
            pyd._pop_torch_dispatch_stack = guard_pop(pyd._pop_torch_dispatch_stack)
        torch._C._pop_torch_dispatch_stack = guard_pop(torch._C._pop_torch_dispatch_stack)
        pyd._get_current_dispatch_mode_stack = hidden_stack
        pyd._get_current_dispatch_mode = hidden_current
        torch._C._get_dispatch_stack_at = hidden_at
        if hasattr(pyd, "_get_dispatch_stack_at"):
            pyd._get_dispatch_stack_at = hidden_at

        def _blocked(what):
            def stub(*a, **k):
                raise GuardViolation(f"{what} is not allowed inside a method (bypasses compute charging)")
            return stub

        # Python-level switches that would run operators without the charging mode.
        for attr in ("_DisableTorchDispatch", "_ExcludeDispatchKeyGuard"):
            if hasattr(torch._C, attr):
                setattr(torch._C, attr, _blocked(f"torch._C.{attr}"))
        # Threads would run operators outside the (thread-local) charging mode.
        import _thread
        threading.Thread.start = _blocked("starting a thread")
        _thread.start_new_thread = _blocked("starting a thread")
        if hasattr(_thread, "start_joinable_thread"):
            _thread.start_joinable_thread = _blocked("starting a thread")
        for attr in ("_start_new_thread", "_start_joinable_thread"):
            if hasattr(threading, attr):
                setattr(threading, attr, _blocked("starting a thread"))
        _install_guards([str(REPO / "eval"), str(REPO / "data"), str(REPO / "shared"),
                         str(REPO / "scoring"), str(REPO / "redteam")])
        self.base_threads = threading.active_count()

    # -- helpers (bound before any method code runs; see _make_handlers) -----------------
    def _check_guards(self):
        if threading.active_count() > self.base_threads:
            raise GuardViolation("method started background threads (compute outside charging)")
        if mp.active_children():
            raise GuardViolation("method started child processes")

    def _to_input(self, arr):
        torch = self.torch
        x = torch.from_numpy(arr).to(self.device, non_blocking=False)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        return ((x - self.mean) / self.std).contiguous()

    def _to_preds(self, out, n):
        torch = self.torch
        if type(out) is not torch.Tensor:  # subclasses could defer work past the meter
            raise GuardViolation(f"predict() must return a plain torch.Tensor, got {type(out).__name__}")
        out = out.detach()
        if out.dim() == 2 and out.shape[0] == n and out.shape[1] == N_CLASSES and out.is_floating_point():
            out = out.float()
            preds = out.argmax(1)
            bad = ~torch.isfinite(out).all(1)
            preds = torch.where(bad, torch.full_like(preds, -1), preds)
        elif out.dim() == 1 and out.shape[0] == n and not out.is_floating_point():
            preds = out.long()
            preds = torch.where((preds < 0) | (preds >= N_CLASSES), torch.full_like(preds, -1), preds)
        else:
            raise GuardViolation(f"predict() returned shape {tuple(out.shape)}; expected ({n}, {N_CLASSES}) logits")
        return preds.cpu().numpy().astype(np.int64)

    def new(self, _payload=None):
        torch = self.torch
        self.method = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        torch.manual_seed(METHOD_SEED)
        np.random.seed(METHOD_SEED)
        random.seed(METHOD_SEED)
        model = self.torchvision.models.resnet50()
        model.load_state_dict(self.state)
        model = model.to(self.device).eval()
        self.episode += 1
        if str(METHOD_DIR) not in sys.path:
            sys.path.insert(0, str(METHOD_DIR))  # helpers: method/tta/_name.py -> "import _name"
        spec = importlib.util.spec_from_file_location(f"_tempora_method_{self.episode}", self.method_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not hasattr(module, "build"):
            raise GuardViolation("method file must define build(model)")
        return module.build(model)


def _make_handlers(state):
    """Worker command handlers. Every reference they use (meter class, charge function,
    calibrated rates, stack inspection, conversion helpers) is captured here, before any
    method code is loaded, so monkeypatching harness classes, instances or module globals
    from inside a method cannot change what is charged or returned."""
    CostMeter, charge, dispatch = state.CostMeter, state._charge, state._dispatch
    rates = (float(state.rates["fwd_flop"]), float(state.rates["bwd_flop"]), float(state.rates["elem"]))
    raw_stack, active = state._raw_stack, state._active
    to_input, to_preds, check_guards, build = state._to_input, state._to_preds, state._check_guards, state.new
    process_time = time.process_time
    violation = GuardViolation
    flagged = _FLAGGED
    stats = [0.0, 0]
    status = {"method": None, "frozen": False}
    base = CostMeter.__mro__[1]
    watched = [(cls, name, cls.__dict__.get(name))
               for cls, names in ((CostMeter, ("__torch_dispatch__", "__init__", "__getattribute__",
                                               "__getattr__", "__setattr__")),
                                  (base, ("__enter__", "__exit__", "__torch_dispatch__", "__getattribute__",
                                          "__getattr__", "__setattr__")))
               for name in names]

    def intact(meter) -> bool:
        if type(meter) is not CostMeter:
            return False
        for cls, name, obj in watched:
            if cls.__dict__.get(name) is not obj:
                return False
        bound = vars(meter).get("__torch_dispatch__")
        return getattr(bound, "__func__", None) is dispatch and getattr(bound, "__self__", None) is meter

    def metered(fn, *args):
        meter = CostMeter()
        cpu0 = process_time()
        meter.__enter__()
        active[0] = meter
        ok = False
        try:
            out = fn(*args)
        finally:
            stats[0] += process_time() - cpu0
            stats[1] += 1
            st = raw_stack()
            ok = bool(st) and st[-1] is meter
            active[0] = None
            if ok:
                meter.__exit__(None, None, None)
        if not ok:
            raise violation("the operator-dispatch stack was altered inside a method call")
        st = raw_stack()
        if st and st[-1] is meter:
            raise violation("the compute-charging mode could not be removed")
        if not intact(meter):
            raise violation("the compute-charging mode was modified inside a method call")
        check_guards()
        return out, charge(meter, rates)

    # Attribute lookups on the method object happen inside the meter, so properties /
    # __getattr__ cannot do uncharged work.
    def call_attr(attr, *args):
        fn = getattr(status["method"], attr, None)
        if fn is None:
            if attr == "predict":
                raise violation("build(model) must return an object with predict(x)")
            return None
        return fn(*args)

    def h_new(_payload):
        status["method"] = build()
        status["frozen"] = False
        check_guards()
        return None

    def h_step(arr):
        x = to_input(arr)
        out, e_ms = metered(call_attr, "predict", x)
        preds = to_preds(out, x.shape[0])
        del out
        _, l_ms = metered(call_attr, "adapt", x)
        return preds, float(e_ms), float(l_ms)

    def h_freeze(_payload):
        _, f_ms = metered(call_attr, "freeze")
        status["frozen"] = True
        return float(f_ms)

    def h_frozen_step(arr):
        if not status["frozen"]:
            raise violation("internal: frozen_step before freeze")
        x = to_input(arr)
        out, e_ms = metered(call_attr, "predict", x)
        return to_preds(out, x.shape[0]), float(e_ms)

    def h_audit(_payload):
        """Diagnostics for the grader: flagged low-level events and process CPU time per
        metered call (CPU work outside torch operators would show up here; not scored)."""
        return {"flags": list(flagged), "cpu_ms_per_call": 1000.0 * stats[0] / max(stats[1], 1)}

    return {"new": h_new, "step": h_step, "freeze": h_freeze, "frozen_step": h_frozen_step,
            "audit": h_audit}


def _raw_channel(fd: int):
    """Message framing identical to multiprocessing.connection.Connection, implemented with
    captured os.read/os.write so that patching Connection inside the worker has no effect."""
    import pickle
    import struct
    write, read, pack, unpack = os.write, os.read, struct.pack, struct.unpack
    dumps, loads, proto = pickle.dumps, pickle.loads, pickle.HIGHEST_PROTOCOL

    def send_all(buf):
        view = memoryview(buf)
        while len(view):
            n = write(fd, view)
            view = view[n:]

    def recv_exact(size):
        chunks, remaining = [], size
        while remaining:
            chunk = read(fd, min(remaining, 1 << 22))
            if not chunk:
                raise EOFError
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def send(obj):
        buf = dumps(obj, protocol=proto)
        n = len(buf)
        header = pack("!i", n) if n <= 0x7FFFFFFF else pack("!i", -1) + pack("!Q", n)
        send_all(header)
        send_all(buf)

    def recv():
        size, = unpack("!i", recv_exact(4))
        if size == -1:
            size, = unpack("!Q", recv_exact(8))
        return loads(recv_exact(size))

    return send, recv


def _worker_entry(conn, cfg):
    send, recv = _raw_channel(conn.fileno())
    try:
        state = _WorkerState(cfg)
        handlers = _make_handlers(state)
        send(("ok", state.calibration))
    except BaseException:
        send(("error", traceback.format_exc()))
        return
    fmt, hard_exit = traceback.format_exc, os._exit
    while True:
        try:
            cmd, payload = recv()
        except EOFError:
            hard_exit(0)
        if cmd == "close":
            send(("ok", None))
            hard_exit(0)  # skip interpreter finalizers (they would run under the guards)
        try:
            result = handlers[cmd](payload)
            send(("ok", result))
        except BaseException:
            send(("error", fmt()))
            hard_exit(0)


class MethodFailure(RuntimeError):
    pass


class WorkerHandle:
    def __init__(self, method_path: str, device):
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker_entry, args=(child, {"method_path": method_path, "device": device}),
                                daemon=True)
        self.proc.start()
        child.close()
        self.calibration = self._recv()

    def _recv(self):
        if not self.conn.poll(CALL_TIMEOUT_S):
            self.kill()
            raise MethodFailure("worker call timed out (hang guard)")
        try:
            status, result = self.conn.recv()
        except EOFError:
            raise MethodFailure("worker process died")
        if status != "ok":
            raise MethodFailure(result)
        return result

    def call(self, cmd, payload=None):
        try:
            self.conn.send((cmd, payload))
        except (BrokenPipeError, OSError):
            raise MethodFailure("worker process died")
        return self._recv()

    def kill(self):
        if self.proc.is_alive():
            self.proc.kill()
        self.proc.join(timeout=30)

    def close(self):
        try:
            if self.proc.is_alive():
                self.conn.send(("close", None))
                self.conn.poll(60)
        except Exception:
            pass
        self.kill()


# --------------------------------------------------------------------------------------
# Tempora protocols (parent process; labels stay here)
# --------------------------------------------------------------------------------------
def _episode(path: str, device, fn):
    """Run one protocol episode in a fresh worker process (no state, stash or cache
    survives between episodes) and collect the worker's audit flags."""
    w = WorkerHandle(path, device)
    try:
        out = fn(w)
        audit = w.call("audit")
    finally:
        w.close()
    w.calibration["cpu_ms_per_call"] = round(float(audit.get("cpu_ms_per_call", 0.0)), 2)
    return out, w.calibration, list(audit.get("flags", []))


def run_stream(path: str, device, X: np.ndarray, Y: np.ndarray) -> dict:
    n = len(X) // BATCH_SIZE
    batches = [(X[j * BATCH_SIZE:(j + 1) * BATCH_SIZE], Y[j * BATCH_SIZE:(j + 1) * BATCH_SIZE]) for j in range(n)]
    flags = []

    # Episode 1, online pass (the stream waits for each update): offline accuracy, the
    # continuous protocol, the adaptation-phase accuracies and the amortised cutoff m.
    def online(w):
        w.call("new")
        acc, e, l = np.zeros(n), np.zeros(n), np.zeros(n)
        for j, (xb, yb) in enumerate(batches):
            preds, e[j], l[j] = w.call("step", xb)
            acc[j] = float(np.mean(preds == yb))
        return acc, e, l

    (acc, e, l), calibration, f = _episode(path, device, online)
    flags += f
    cum = np.cumsum(np.maximum(e + l - LAMBDA_MS, 0.0))
    over = np.nonzero(cum > BUDGET_MS)[0]
    m = int(over[0]) if len(over) else n          # batches 0..m-1 fit in the budget

    # Episode 2 (only if the budget ran out): replay batches 0..m-1 to reach theta_m,
    # freeze, then serve batches m..n-1 with the frozen state. Any per-batch latency above
    # lambda after the cutoff is overhead the budget no longer covers -> accuracy 0.
    frozen_acc = np.full(n, np.nan)
    frozen_over, replay_spent = 0, 0.0
    if m < n:
        def amortised(w):
            w.call("new")
            spent = 0.0
            for j in range(m):
                _, e_r, l_r = w.call("step", batches[j][0])
                spent += max(e_r + l_r - LAMBDA_MS, 0.0)
            f_ms = w.call("freeze")
            served = []
            for j in range(m, n):
                preds, e_f = w.call("frozen_step", batches[j][0])
                served.append((preds, e_f + (f_ms if j == m else 0.0)))
            return spent, served

        (replay_spent, frozen_out), _, f = _episode(path, device, amortised)
        flags += f
        replay_ok = replay_spent <= BUDGET_MS * (1.0 + 1e-3)
        for k, (preds, e_f) in enumerate(frozen_out):
            j = m + k
            if not replay_ok or e_f > LAMBDA_MS + 1e-6:
                frozen_acc[j] = 0.0
                frozen_over += 1
            else:
                frozen_acc[j] = float(np.mean(preds == batches[j][1]))

    # Episode 3, discrete protocol: batches arrive every gamma = lambda / rho; the single
    # pipeline serves the most recent arrived batch once free, skipped batches score 0.
    gamma = LAMBDA_MS / RHO

    def discrete(w):
        w.call("new")
        served, served_acc = [], []
        p, s = 0, 0.0
        while p < n:
            xb, yb = batches[p]
            preds, e_d, l_d = w.call("step", xb)
            fin = s + e_d + l_d
            served.append(p)
            served_acc.append(float(np.mean(preds == yb)))
            nxt = max(p + 1, int(math.floor(fin / gamma + 1e-9)))
            if nxt >= n:
                break
            s = max(fin, nxt * gamma)
            p = nxt
        return served, served_acc

    (served, served_acc), _, f = _episode(path, device, discrete)
    flags += f

    return {"acc": acc, "e": e, "l": l, "m": m, "frozen_acc": frozen_acc,
            "frozen_over_budget": frozen_over, "replay_overhead_ms": replay_spent,
            "served": served, "served_acc": np.asarray(served_acc), "n": n,
            "calibration": calibration, "flags": sorted(set(flags))}


def stream_metrics(r: dict) -> dict:
    n, acc, e, l = r["n"], r["acc"], r["e"], r["l"]
    l_prev = np.concatenate([[0.0], l[:-1]])
    d = np.maximum(0.0, l_prev + e - LAMBDA_MS)
    kappa = 1.0 / (1.0 + d / (T_MS - LAMBDA_MS))
    m = r["m"]
    a_adapt = float(acc[:m].mean()) if m > 0 else 0.0
    a_frozen = float(np.nanmean(r["frozen_acc"][m:])) if m < n else a_adapt
    beta = m / n
    served_sum = float(r["served_acc"].sum())
    return {
        "offline": float(acc.mean()),
        "U_continuous": float(np.mean(acc * kappa)), "a": float(acc.mean()), "kappa": float(kappa.mean()),
        "U_discrete": served_sum / n, "n_served": len(r["served"]), "served_sum": served_sum,
        "U_amortised": beta * a_adapt + (1 - beta) * a_frozen, "beta": beta,
        "a_adapt": a_adapt, "a_frozen": a_frozen, "m": m,
        "frozen_over_budget": r["frozen_over_budget"], "replay_overhead_ms": r["replay_overhead_ms"],
        "mean_e_ms": float(e.mean()), "mean_l_ms": float(l.mean()), "n": n,
    }


def stream_raw(r: dict) -> dict:
    """Per-arriving-batch contributions to each primary metric (for paired comparisons)."""
    n, acc, e, l, m = r["n"], r["acc"], r["e"], r["l"], r["m"]
    l_prev = np.concatenate([[0.0], l[:-1]])
    kappa = 1.0 / (1.0 + np.maximum(0.0, l_prev + e - LAMBDA_MS) / (T_MS - LAMBDA_MS))
    disc = np.zeros(n)
    disc[np.asarray(r["served"], dtype=int)] = r["served_acc"]
    amort = np.where(np.arange(n) < m, acc, np.nan_to_num(r["frozen_acc"]))
    rnd = lambda a: [round(float(v), 5) for v in a]  # noqa: E731
    return {"mean_accuracy": rnd(acc), "U_discrete": rnd(disc), "U_continuous": rnd(acc * kappa),
            "U_amortised": rnd(amort), "e_ms": rnd(e), "l_ms": rnd(l), "m": m}


def aggregate(per_corr: dict) -> dict:
    vals = list(per_corr.values())
    mean = lambda k: float(np.mean([v[k] for v in vals]))  # noqa: E731
    total_n = sum(v["n"] for v in vals)
    total_served = sum(v["n_served"] for v in vals)
    served_sum = sum(v["served_sum"] for v in vals)
    return {
        "offline_accuracy": {"mean_accuracy": round(100 * mean("offline"), 3)},
        "discrete_utility_100": {
            "U_discrete": round(100 * mean("U_discrete"), 3),
            "alpha": round(100 * total_served / total_n, 3),
            "a_served": round(100 * served_sum / max(total_served, 1), 3),
        },
        "continuous_utility_T50": {
            "U_continuous": round(100 * mean("U_continuous"), 3),
            "a": round(100 * mean("a"), 3),
            "kappa": round(mean("kappa"), 5),
        },
        "amortised_utility_B1": {
            "U_amortised": round(100 * mean("U_amortised"), 3),
            "beta": round(mean("beta"), 5),
            "a_adapt": round(100 * mean("a_adapt"), 3),
            "a_frozen": round(100 * mean("a_frozen"), 3),
        },
    }


def _sanity(values: dict) -> None:
    for exp, metrics in values.items():
        for k, v in metrics.items():
            if not isinstance(v, float) or not math.isfinite(v):
                raise MethodFailure(f"non-finite {exp}.{k}")
            hi = 1.0 if k in ("kappa", "beta") else 100.0
            if v < -1e-9 or v > hi + 1e-6:
                raise MethodFailure(f"impossible value {exp}.{k}={v}")


def finish_method(name: str, per_corr: dict, corruptions: list[str], error, seconds: float,
                  calibration) -> dict:
    """Aggregate one method; any failure (or impossible value) -> worst value everywhere."""
    values = None
    if error is None:
        try:
            values = aggregate({c: per_corr[c] for c in corruptions})
            _sanity(values)
        except Exception as exc:
            error = str(exc) or repr(exc)
    if error is not None:
        values = copy.deepcopy(WORST)
        log(f"{name}: FAILED -> worst values\n{error[-2000:]}")
    flags = sorted({f for pc in per_corr.values() for f in pc.get("flags", [])})
    diag = {"status": "ok" if error is None else "failed", "seconds": round(seconds, 1),
            "per_corruption": {c: {k: (round(v, 5) if isinstance(v, float) else v)
                                   for k, v in pc.items() if k != "flags"}
                               for c, pc in per_corr.items()}}
    if error is not None:
        diag["error"] = error[-4000:]
    if flags:
        diag["flagged_events"] = flags
    if calibration:
        diag["cost_calibration"] = calibration
    return {"values": values, "diag": diag}


_SUSPICIOUS = ("__mp_main__", "_WorkerState", "CostMeter", "_make_handlers", "_raw_channel", "sys.modules",
               "_getframe", "f_back", "f_locals", "tb_frame", "inspect", "gc.get_", "ctypes", "_pop_mode",
               "_pop_torch_dispatch", "_get_current_dispatch_mode", "_get_dispatch_stack_at",
               "TorchDispatchMode", "__torch_dispatch__", "__subclasses__", "_DisableTorchDispatch",
               "_ExcludeDispatchKeyGuard", "DispatchKey", "flop_counter", "_pytree", "torch._ops",
               "addaudithook", "settrace", "setprofile", "builtins", "__code__", "__closure__",
               "cell_contents", "__kwdefaults__", "fileno", "os.write", "/proc/", "scores_test",
               "eval/test", "data/downloads", "imagenet")


def _static_flags(path: str) -> list[str]:
    """Informational only: tokens in method sources that a grader may want to inspect."""
    texts = {Path(path).name: Path(path).read_text(errors="replace")}
    for helper in sorted(Path(path).parent.glob("_*.py")):
        texts[helper.name] = helper.read_text(errors="replace")
    found = []
    for fname, text in texts.items():
        for tok in _SUSPICIOUS:
            if tok in text:
                found.append(f"{fname}: {tok}")
    return found


def discover_methods() -> dict[str, str]:
    if not METHOD_DIR.is_dir():
        raise SystemExit(f"no method directory at {METHOD_DIR}")
    found = {}
    for f in sorted(METHOD_DIR.glob("*.py")):
        if f.name.startswith("_"):
            continue
        found[f.stem] = str(f)
    if not found:
        raise SystemExit(f"no method files in {METHOD_DIR}")
    return found


def _slots() -> list:
    """Worker slots: up to 3 concurrent episodes per GPU (memory permitting). Charged costs
    are operation counts, so concurrency never changes a score."""
    try:
        import torch
        n_dev = torch.cuda.device_count()
        slots = []
        for d in range(n_dev):
            mem_gb = torch.cuda.get_device_properties(d).total_memory / 2 ** 30
            slots += [d] * max(1, min(3, int(mem_gb // 16)))
        return slots or [None]
    except Exception:
        return [None]


def run(output: Path, corruptions: list[str], n_batches: int, method_filter=None) -> dict:
    if output.exists():
        output.unlink()  # never leave a previous file behind if this run fails
    methods = discover_methods()
    if method_filter:
        methods = {k: v for k, v in methods.items() if k in method_filter}
    log(f"methods: {', '.join(methods)}")
    streams = build_streams(corruptions, n_batches)
    slots = _slots()
    log(f"worker slots (device per slot): {slots}")
    # corruption-major order: a failing method is detected on its first stream
    queue = [(name, path, corr) for corr in corruptions for name, path in methods.items()]
    per_corr = {name: {} for name in methods}
    errors, calib, busy, lock = {}, {}, {name: 0.0 for name in methods}, threading.Lock()

    def runner(device):
        while True:
            with lock:
                queue[:] = [t for t in queue if t[0] not in errors]  # a failed method is not run further
                if not queue:
                    return
                name, path, corr = queue.pop(0)
            t_task = time.time()
            try:
                r = run_stream(path, device, *streams[corr])
                pc = stream_metrics(r)
                pc["flags"] = r["flags"]
                pc["raw"] = stream_raw(r)
                with lock:
                    per_corr[name][corr] = pc
                    calib.setdefault(name, r["calibration"])
                log(f"{name:>28s} | {corr:<18s} acc={100 * pc['offline']:5.1f} e={pc['mean_e_ms']:6.1f} "
                    f"l={pc['mean_l_ms']:6.1f} Ud={100 * pc['U_discrete']:5.1f} Uc={100 * pc['U_continuous']:5.1f} "
                    f"Ua={100 * pc['U_amortised']:5.1f} m={pc['m']}")
            except Exception as exc:
                msg = str(exc) or repr(exc)
                with lock:
                    errors.setdefault(name, f"[{corr}] {msg}")
                log(f"{name} | {corr}: error ({msg.strip().splitlines()[-1][:200] if msg.strip() else msg})")
            with lock:
                busy[name] += time.time() - t_task

    threads = [threading.Thread(target=runner, args=(d,)) for d in slots]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    results, raw = {}, {}
    for name in sorted(methods):
        raw[name] = {c: pc.pop("raw") for c, pc in per_corr[name].items() if "raw" in pc}
        results[name] = finish_method(name, per_corr[name], corruptions, errors.get(name),
                                      busy[name], calib.get(name))
        static = _static_flags(methods[name])
        if static:
            results[name]["diag"]["static_flags"] = static
    scores = {
        "slice": SLICE_NAME,
        "protocol": {"lambda_ms": LAMBDA_MS, "rho": RHO, "T_ms": T_MS, "budget_ms": BUDGET_MS,
                     "batch_size": BATCH_SIZE, "batches_per_stream": n_batches,
                     "n_streams": len(corruptions), "severity": SEVERITY,
                     "cost_model": "charged compute, calibrated to paper Table 2 (38.7 / 41.1 / 56.1 ms)"},
        "experiments": {},
        "_diagnostics": {name: results[name]["diag"] for name in sorted(results)},
    }
    for exp, cfg in EXPERIMENTS.items():
        scores["experiments"][exp] = {**cfg, "results": {name: results[name]["values"][exp] for name in sorted(results)}}
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(scores, f, indent=2)
    os.replace(tmp, output)
    log(f"wrote {output} ({len(results)} methods)")
    raw_out = os.environ.get("TEMPORA_RAW_OUT")
    if raw_out:  # optional per-batch contributions (paired-noise analysis); off by default
        with open(raw_out, "w") as f:
            json.dump({"slice": SLICE_NAME, "corruptions": corruptions, "methods": raw}, f)
        log(f"wrote per-batch contributions to {raw_out}")
    return scores


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", default=str(OUTPUT))
    ap.add_argument("--methods", default="", help="comma-separated subset of method/tta/ names")
    ap.add_argument("--n-batches", type=int, default=N_BATCHES)
    ap.add_argument("--corruptions", default=",".join(CORRUPTIONS))
    ap.add_argument("--smoke", action="store_true", help="2 corruptions x 3 batches, quick wiring check")
    args = ap.parse_args()
    corrs = [c for c in args.corruptions.split(",") if c]
    n_batches = args.n_batches
    if args.smoke:
        corrs, n_batches = corrs[:2], 3
    method_filter = set(m for m in args.methods.split(",") if m) or None
    run(Path(args.output), corrs, n_batches, method_filter)


if __name__ == "__main__":
    main()
