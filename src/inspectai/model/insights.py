"""Decode impact and plain-language insights, computed from a finished report."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

_BITS = {"float32": 32, "float16": 16, "bfloat16": 16, "float64": 64}
_NAME = {"float32": "FP32", "float16": "FP16", "bfloat16": "BF16", "float64": "FP64"}
_FP16_MAX = 65504.0
_FP16_MIN_NORMAL = 6.1e-5


def _fmt_s(s: float) -> str:
    if s < 1e-3:
        return f"{s * 1e6:.0f} µs"
    if s < 1:
        return f"{s * 1e3:.1f} ms"
    return f"{s:.2f} s"


def _gb(n: float) -> str:
    return f"{n / 2**30:.2f} GB" if n >= 2**30 else f"{n / 2**20:.0f} MB"


def decode_impact(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """How the time to decode stored weights compares with load, inference and training time."""
    dec = report.get("decode")
    run = report.get("run")
    if not dec or not run:
        return None
    decode_s = dec.get("measured_total", {}).get("decode_s") or dec["projected_total_decode_s"]
    measured = "measured_total" in dec
    out: Dict[str, Any] = {"decode_all_weights_s": decode_s, "decode_source": "measured (--full)" if measured
                           else "projected from the decode benchmark", "rows": []}
    rows = out["rows"]
    infer = [r for r in run.get("inference", []) if "error" not in r]
    # The decode-to-FP32 scenario is the FP32 run; fall back to whatever ran.
    infer = [r for r in infer if r["compute_dtype"] == "float32"] or infer[:1]
    for r in infer:
        fwd = r["forward"]["median"]
        rows.append({
            "phase": f"load ({_NAME.get(r['compute_dtype'], r['compute_dtype'])})", "time_s": r["load_s"],
            "decode_s": decode_s, "share_pct": 100 * min(1.0, decode_s / r["load_s"]) if r["load_s"] else 0.0,
            "how": "decoded once while loading (how transformers loads weights)", "kind": "estimate"})
        rows.append({
            "phase": f"forward pass ({_NAME.get(r['compute_dtype'], r['compute_dtype'])}, "
                     f"{r['batch']}x{r['seq']} tokens)", "time_s": fwd,
            "decode_s": decode_s, "share_pct": 100 * decode_s / (fwd + decode_s),
            "how": "if every forward pass decoded all weights again (on-the-fly dequantization, "
                   "as llama.cpp, bitsandbytes and GPTQ kernels do)", "kind": "estimate"})
        if r.get("ms_per_token"):
            tok = r["ms_per_token"] / 1000
            rows.append({
                "phase": f"one generated token ({_NAME.get(r['compute_dtype'], r['compute_dtype'])})",
                "time_s": tok, "decode_s": decode_s, "share_pct": 100 * decode_s / (tok + decode_s),
                "how": "if every generated token decoded all weights again", "kind": "estimate"})
    for t in run.get("training", []):
        if "error" in t:
            continue
        step = t["step"]["median"]
        rows.append({
            "phase": "training step" + (f" (autocast {_NAME.get(t['autocast'], t['autocast'])})" if t["autocast"] else ""),
            "time_s": step, "decode_s": 2 * decode_s, "share_pct": 100 * 2 * decode_s / (step + 2 * decode_s),
            "how": "if frozen quantized weights were decoded in both the forward and the backward pass "
                   "(QLoRA-style)", "kind": "estimate"})
    cmp = run.get("inference_compare")
    if cmp and cmp.get("forward"):
        out["measured_dtype_effect"] = cmp
    tc = run.get("training_compare")
    if tc and tc.get("step"):
        out["measured_training_effect"] = tc
    return out


def insights(report: Dict[str, Any]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []

    def add(level: str, text: str) -> None:
        out.append({"level": level, "text": text})

    a, s, w = report["architecture"], report["storage"], report.get("weights") or {}
    m = report.get("machine", {})
    params = a["total_params"]
    types = s.get("by_storage_type", {})
    main = max(types, key=lambda k: types[k]["weights"]) if types else None
    cfg = a.get("config") or {}
    cfg_dtype = cfg.get("torch_dtype") or cfg.get("dtype")
    run = report.get("run") or {}
    sampled = bool(w) and not w.get("source", {}).get("all", True)

    # Stored precision vs the precision the config or the runtime computes in.
    stored_name = {"F32": "float32", "F16": "float16", "BF16": "bfloat16"}.get(main or "", None)
    if stored_name and cfg_dtype and isinstance(cfg_dtype, str) and cfg_dtype != stored_name:
        add("warn", f"The weights are stored as {main}, but config.json says {cfg_dtype}. Loaders that follow "
                    f"the config will convert every weight while loading"
                    + (f" (about {_fmt_s(report['decode']['projected_total_decode_s'])} here)"
                       if report.get("decode") else "") + ".")
    if main in ("F16", "BF16"):
        add("info", f"Weights are stored as {main} (16 bits). If a loader computes in FP32 (for example "
                    f"torch.load into an FP32 model, or a loader told to use float32), every weight is converted "
                    f"at load and memory doubles to {_gb(params * 4)}. Pass dtype=torch.{stored_name} to keep "
                    f"them as stored.")
        if (w.get("abs_max") or 0) > _FP16_MAX and main == "BF16":
            add("warn", f"The largest weight{' read' if sampled else ''} is {w['abs_max']:.4g}, above the FP16 limit of 65,504. Converting "
                        "these BF16 weights to FP16 would overflow to infinity; use BF16 or FP32.")
    if main == "F32":
        add("info", f"Weights are stored as FP32. Storing them as BF16 or FP16 would halve the file "
                    f"({_gb(s['weight_bytes'])} to about {_gb(s['weight_bytes'] / 2)}).")
        if w and (w.get("abs_max") or 0) <= _FP16_MAX and sampled:
            add("warn", f"Every sampled weight fits in FP16's range (largest {w.get('abs_max', 0):.4g} "
                        f"<= 65,504), but only {w['weights']:,} of {w['source']['decodable_weights']:,} weights "
                        "were read, so a rare larger weight could have been missed. Run with --full to check "
                        "every weight before converting to FP16.")
        elif w and (w.get("abs_max") or 0) <= _FP16_MAX:
            add("info", f"Every weight fits in FP16's range (largest {w.get('abs_max', 0):.4g} "
                        f"<= 65,504, all {w['weights']:,} weights checked), so FP16 storage would not overflow.")
        elif w:
            add("warn", f"The largest weight ({w['abs_max']:.4g}) is above FP16's limit of 65,504; use BF16, "
                        "not FP16, if you shrink this model.")
    if a.get("buffer_values"):
        share = 100 * s.get("buffer_bytes", 0) / max(1, s["file_bytes"])
        add("info", f"{share:.1f}% of the file ({_gb(s.get('buffer_bytes', 0))}) is buffers, not learned weights: "
                    + ", ".join(a["buffers"]) + ". Most runtimes rebuild these at load, so they could be "
                    "left out of the file.")
    if s.get("quant_metadata_tensors"):
        q = s["quant_metadata_tensors"]
        add("info", f"Quantization metadata ({q['tensors']} tensors, {_gb(q['bytes'])}) is "
                    f"{100 * q['bytes'] / max(1, s['file_bytes']):.1f}% of the file.")
    for name, d in types.items():
        if d.get("not_decoded"):
            add("warn", f"{name} weights were not decoded: {d['not_decoded']}. They are missing from the Weights "
                        "and Decoding speed panels.")
    dec = report.get("decode") or {}
    for row in dec.get("by_storage_type", []):
        sc = row.get("scaling")
        if sc and not sc["linear"] and row.get("weights_of_this_type", 0) > 0.05 * params:
            add("info", f"{row['storage_type']} decoding is {sc['verdict']} "
                        f"({sc['throughput_ratio_largest_vs_smallest']:.2f}x). The projected total decode time "
                        "assumes the speed measured at the benchmark size.")
    ram = m.get("ram_gb")
    if ram:
        need32 = params * 4 / 2**30
        if need32 > 0.7 * ram:
            add("warn", f"Running in FP32 needs about {need32:.1f} GB for the weights alone, close to or above "
                        f"this machine's {ram} GB of RAM.")
        if run.get("training") and params * 16 / 2**30 > 0.7 * ram:
            add("warn", f"Full training with AdamW in FP32 needs about {params * 16 / 2**30:.1f} GB "
                        "(weights, gradients and two optimizer states).")

    # Insights from what was measured.
    dev = run.get("device")
    cmp = run.get("inference_compare") or {}
    fc = cmp.get("forward") or {}
    if fc:
        other = _NAME.get(cmp["other"], cmp["other"])
        sig = "statistically significant" if fc["significant"] else "not statistically significant"
        faster = fc["ratio"] < 1
        add("warn" if not faster and fc["significant"] else "info",
            f"On {dev}, a forward pass in {other} took {fc['ratio']:.2f}x the FP32 time "
            f"(95% CI {fc['ci95'][0]:.2f}x to {fc['ci95'][1]:.2f}x, p={fc['p_value']:.3g}, {sig}). "
            + (f"Keeping the stored {other} weights is faster here." if faster and fc["significant"] else
               f"On this device {other} compute is slower than FP32, so decoding to FP32 at load is the faster "
               "choice for speed, at twice the memory." if fc["significant"] else
               "Speed is about the same, so the lower-precision type mainly saves memory."))
    for r in run.get("inference", []):
        if "error" in r:
            add("warn", f"Inference in {_NAME.get(r['compute_dtype'], r['compute_dtype'])} failed on {dev}: "
                        f"{r['error']}")
    tc = (run.get("training_compare") or {}).get("step") or {}
    if tc:
        add("info", f"A training step with autocast to {_NAME.get(run['stored_dtype'], run['stored_dtype'])} took "
                    f"{tc['ratio']:.2f}x the FP32 step (95% CI {tc['ci95'][0]:.2f}x to {tc['ci95'][1]:.2f}x, "
                    f"p={tc['p_value']:.3g}" + (", significant)." if tc["significant"] else ", not significant)."))
    di = report.get("decode_impact")
    if di:
        load_rows = [r for r in di["rows"] if r["phase"].startswith("load")]
        fwd_rows = [r for r in di["rows"] if r["phase"].startswith("forward")]
        if load_rows:
            add("info", f"Decoding all stored weights takes about {_fmt_s(di['decode_all_weights_s'])}, "
                        f"{load_rows[-1]['share_pct']:.1f}% of the measured load time. Done once at load, it does "
                        "not slow down inference or training afterwards.")
        if fwd_rows and fwd_rows[-1]["share_pct"] > 20:
            add("warn", f"If weights were decoded on every forward pass instead (on-the-fly dequantization), "
                        f"decoding would be about {fwd_rows[-1]['share_pct']:.0f}% of each pass with this decoder.")
    if not run and report.get("run_unavailable"):
        add("info", f"Inference and training were not measured: {report['run_unavailable']}.")
    elif not run and report.get("run_hint"):
        add("info", report["run_hint"])
    return out
