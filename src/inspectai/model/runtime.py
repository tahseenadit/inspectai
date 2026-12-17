"""Run the model to measure inference and training time (needs torch and transformers).

Everything here is optional: ``available()`` says whether the model can be run, and
the report shows the Inference and Training panels only when it could. Inputs are
random token ids, because speed does not depend on what the tokens say.
"""

from __future__ import annotations

import gc
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import stats as S
from .formats import Model

_TORCH_DTYPES = {"F32": "float32", "F16": "float16", "BF16": "bfloat16", "F64": "float64",
                 "float32": "float32", "float16": "float16", "bfloat16": "bfloat16"}


def available(model: Model) -> Tuple[bool, str]:
    """(True, "") when the model can be run here, else (False, why)."""
    if model.format not in ("safetensors", "pytorch"):
        what = {"gguf": "GGUF models run in llama.cpp", "onnx": "ONNX models run in onnxruntime",
                "numpy": "NumPy arrays have no model code"}.get(model.format, "")
        return False, f"running {model.format} models is not supported yet" + (f" ({what})" if what else "")
    folder = model.path if os.path.isdir(model.path) else os.path.dirname(model.path)
    if not os.path.exists(os.path.join(folder, "config.json")):
        return False, "no config.json next to the weights, so the model code is unknown"
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False, "needs torch and transformers: pip install torch transformers"
    return True, ""


def pick_device(name: str = "auto") -> str:
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class _PeakRSS:
    """Samples this process's memory in a thread; gives the peak above the start."""

    def __init__(self):
        import psutil

        self.p = psutil.Process()
        self.start = self.peak = self.p.memory_info().rss
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(0.01):
            self.peak = max(self.peak, self.p.memory_info().rss)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self.p.memory_info().rss)

    @property
    def added(self) -> int:
        return max(0, self.peak - self.start)


def _sync(device: str) -> None:
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _timed(fn: Callable[[], Any], device: str, repeat: int, warmup: int = 1) -> List[float]:
    for _ in range(warmup):
        fn()
    _sync(device)
    out = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        out.append(time.perf_counter() - t0)
    return out


def _load(folder: str, dtype_name: str, device: str):
    import torch
    import transformers

    dtype = getattr(torch, dtype_name)
    cfg = transformers.AutoConfig.from_pretrained(folder)
    causal = any(a.endswith(("ForCausalLM", "LMHeadModel")) for a in (getattr(cfg, "architectures", None) or []))
    cls = transformers.AutoModelForCausalLM if causal else transformers.AutoModel
    t0 = time.perf_counter()
    try:
        m = cls.from_pretrained(folder, dtype=dtype)
    except TypeError:
        m = cls.from_pretrained(folder, torch_dtype=dtype)
    m = m.to(device)
    _sync(device)
    return m, time.perf_counter() - t0, causal, cfg


def _inputs(cfg, batch: int, seq: int, device: str):
    import torch

    vocab = int(getattr(cfg, "vocab_size", 1000) or 1000)
    maxpos = getattr(cfg, "n_positions", None) or getattr(cfg, "max_position_embeddings", None) or seq
    seq = min(seq, int(maxpos))
    g = torch.Generator().manual_seed(0)
    return torch.randint(0, vocab, (batch, seq), generator=g).to(device), seq


def inference(folder: str, dtype_name: str, device: str, batch: int, seq: int, gen_tokens: int,
              repeat: int) -> Dict[str, Any]:
    import torch

    res: Dict[str, Any] = {"compute_dtype": dtype_name, "device": device}
    with _PeakRSS() as mem:
        model, load_s, causal, cfg = _load(folder, dtype_name, device)
    model.eval()
    ids, seq = _inputs(cfg, batch, seq, device)
    res.update({"load_s": load_s, "load_memory_added_bytes": mem.added, "batch": batch, "seq": seq,
                "causal_lm": causal})
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), _PeakRSS() as mem2:
        fwd = _timed(lambda: model(ids), device, repeat)
        res["forward_s"] = fwd
        res["forward"] = S.summary(fwd)
        res["prefill_tokens_per_s"] = batch * seq / res["forward"]["median"]
        if causal and gen_tokens > 0:
            prompt = ids[:, : min(seq, 16)]
            kw = dict(max_new_tokens=gen_tokens, min_new_tokens=gen_tokens, do_sample=False,
                      pad_token_id=int(getattr(cfg, "eos_token_id", 0) or 0))
            gen = _timed(lambda: model.generate(prompt, **kw), device, max(3, repeat // 3))
            res["generate_s"] = gen
            res["generate"] = S.summary(gen)
            res["gen_tokens"] = gen_tokens
            res["decode_tokens_per_s"] = batch * gen_tokens / res["generate"]["median"]
            res["ms_per_token"] = 1000 * res["generate"]["median"] / gen_tokens
    res["run_memory_added_bytes"] = mem2.added
    if device == "cuda":
        res["gpu_peak_bytes"] = int(torch.cuda.max_memory_allocated())
    res["param_bytes_in_memory"] = int(sum(p.numel() * p.element_size() for p in model.parameters()))
    del model
    gc.collect()
    return res


def training(folder: str, dtype_name: str, device: str, batch: int, seq: int, steps: int,
             autocast: Optional[str] = None) -> Dict[str, Any]:
    """Time forward, backward and optimizer step. Weights in dtype_name; optional autocast dtype."""
    import torch

    model, _, causal, cfg = _load(folder, dtype_name, device)
    model.train()
    ids, seq = _inputs(cfg, batch, seq, device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    ac_dtype = getattr(torch, autocast) if autocast else None
    dev_type = "cuda" if device == "cuda" else ("mps" if device == "mps" else "cpu")

    def fwd():
        ctx = torch.autocast(dev_type, dtype=ac_dtype) if ac_dtype is not None else _null()
        with ctx:
            out = model(ids, labels=ids) if causal else model(ids)
            if causal:
                return out.loss
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            return h.float().pow(2).mean()

    f_t, b_t, o_t = [], [], []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with _PeakRSS() as mem:
        for i in range(steps + 1):  # the first step is a warm-up and is not counted
            opt.zero_grad(set_to_none=True)
            _sync(device)
            t0 = time.perf_counter()
            loss = fwd()
            _sync(device)
            t1 = time.perf_counter()
            loss.backward()
            _sync(device)
            t2 = time.perf_counter()
            opt.step()
            _sync(device)
            t3 = time.perf_counter()
            if i:
                f_t.append(t1 - t0)
                b_t.append(t2 - t1)
                o_t.append(t3 - t2)
    total = [a + b + c for a, b, c in zip(f_t, b_t, o_t)]
    res = {
        "weights_dtype": dtype_name, "autocast": autocast, "device": device, "batch": batch, "seq": seq,
        "steps": steps, "forward": S.summary(f_t), "backward": S.summary(b_t), "optimizer": S.summary(o_t),
        "step": S.summary(total), "step_s": total, "tokens_per_s": batch * seq / S.summary(total)["median"],
        "memory_added_bytes": mem.added, "final_loss": float(loss.detach().float()),
    }
    if device == "cuda":
        res["gpu_peak_bytes"] = int(torch.cuda.max_memory_allocated())
    del model, opt
    gc.collect()
    return res


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _warm_up(folder: str) -> None:
    """Import the model code once (on the meta device, no weights) so the first timed load is not
    charged for Python imports."""
    try:
        import torch
        import transformers

        cfg = transformers.AutoConfig.from_pretrained(folder)
        with torch.device("meta"):
            try:
                transformers.AutoModelForCausalLM.from_config(cfg)
            except ValueError:
                transformers.AutoModel.from_config(cfg)
    except Exception:
        pass


def stored_float_dtype(model: Model) -> Optional[str]:
    """The float type most of the learned weights are stored in, as a torch dtype name."""
    counts: Dict[str, int] = {}
    for t in model.tensors:
        if t.role == "weights" and t.dtype in _TORCH_DTYPES:
            counts[t.dtype] = counts.get(t.dtype, 0) + t.params
    if not counts:
        return None
    return _TORCH_DTYPES[max(counts, key=counts.get)]


def run(model: Model, *, device: str = "auto", batch: int = 1, seq: int = 128, gen_tokens: int = 32,
        repeat: int = 10, train: bool = True, train_steps: int = 5,
        progress: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    folder = model.path if os.path.isdir(model.path) else os.path.dirname(model.path)
    device = pick_device(device)
    stored = stored_float_dtype(model) or "float32"
    dtypes = ["float32"] if stored in ("float32", "float64") else [stored, "float32"]
    out: Dict[str, Any] = {"device": device, "stored_dtype": stored, "inputs": "random token ids",
                           "inference": [], "training": []}
    _warm_up(folder)
    for d in dtypes:
        if progress:
            progress(f"running inference in {d} on {device}")
        try:
            out["inference"].append(inference(folder, d, device, batch, seq, gen_tokens, repeat))
        except Exception as exc:  # e.g. float16 ops missing on this device
            out["inference"].append({"compute_dtype": d, "device": device, "error": f"{type(exc).__name__}: {exc}"})
    ok = [r for r in out["inference"] if "error" not in r]
    if len(ok) == 2:
        a, b = ok[1], ok[0]  # fp32 baseline vs stored dtype
        out["inference_compare"] = {
            "baseline": a["compute_dtype"], "other": b["compute_dtype"],
            "forward": S.compare(a["forward_s"], b["forward_s"]),
            "generate": S.compare(a.get("generate_s", []), b.get("generate_s", [])) if a.get("generate_s") else {},
            "load": {"ratio": b["load_s"] / a["load_s"]} if a["load_s"] else {},
        }
    if train:
        configs = [("float32", None)]
        if stored in ("float16", "bfloat16"):
            configs.append(("float32", stored))  # mixed precision: FP32 master weights, low-precision compute
        for wd, ac in configs:
            if progress:
                progress(f"timing training steps ({wd}{' + autocast ' + ac if ac else ''})")
            try:
                out["training"].append(training(folder, wd, device, batch, seq, train_steps, ac))
            except Exception as exc:
                out["training"].append({"weights_dtype": wd, "autocast": ac, "device": device,
                                        "error": f"{type(exc).__name__}: {exc}"})
        okt = [r for r in out["training"] if "error" not in r]
        if len(okt) == 2:
            out["training_compare"] = {"baseline": "float32", "other": f"float32 + autocast {okt[1]['autocast']}",
                                       "step": S.compare(okt[0]["step_s"], okt[1]["step_s"])}
    return out
