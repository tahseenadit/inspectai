"""Render an inspection report in the terminal with rich."""

from __future__ import annotations

from typing import Any, Dict, List

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def human_bytes(n: float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TB"


def human_count(n: float) -> str:
    n = float(n)
    for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(n) >= div:
            return f"{n / div:.2f}{suf}"
    return f"{n:.0f}"


def human_time(s: float) -> str:
    if s < 1e-3:
        return f"{s * 1e6:.1f} µs"
    if s < 1:
        return f"{s * 1e3:.2f} ms"
    if s < 120:
        return f"{s:.2f} s"
    return f"{s / 60:.1f} min"


def _bar(frac: float, width: int = 24) -> Text:
    frac = max(0.0, min(1.0, frac))
    full = int(frac * width)
    rest = frac * width - full
    part = " ▏▎▍▌▋▊▉"[int(rest * 8)] if full < width else ""
    return Text("█" * full + part, style="cyan")


def _kv(rows: List[tuple]) -> Table:
    t = Table.grid(padding=(0, 2))
    t.add_column(style="bold")
    t.add_column()
    for k, v in rows:
        if v is None or v == "":
            continue
        t.add_row(str(k), v if isinstance(v, Text) else str(v))
    return t


def _overview(r: Dict[str, Any]) -> Panel:
    a, s, m = r["architecture"], r["storage"], r["model"]
    cfg = a.get("config", {})
    arch = cfg.get("architectures") or cfg.get("architecture") or cfg.get("model_type") or "unknown"
    if isinstance(arch, list):
        arch = ", ".join(arch)
    rows = [
        ("Model", m["path"]),
        ("Format", f"{m['format']}" + (f" ({m['files']} files)" if m["files"] > 1 else "")),
        ("Architecture", arch),
        ("Parameters", f"{human_count(a['total_params'])} ({a['total_params']:,}) learned"),
        ("Buffers", (f"{human_count(a['buffer_values'])} stored values that are not learned parameters: "
                     + ", ".join(f"{k} ({human_count(g['values'])})" for k, g in a["buffers"].items())
                     + f".  Stored in total: {human_count(a['total_stored_values'])}")
         if a.get("buffer_values") else None),
        ("Tensors", f"{a['total_tensors']:,}" + (f" + {a['total_buffer_tensors']} buffers"
                                                 if a.get("total_buffer_tensors") else "")),
        ("Layers", f"{a['total_layers']}" + (f"  ({a['layer_stack']}.N)" if a.get("layer_stack") else "")),
        ("Size on disk", f"{human_bytes(s['file_bytes'])}  ({s['bits_per_weight']:.2f} bits per weight)"),
    ]
    for note in m.get("notes") or []:
        rows.append(("Note", note))
    return Panel(_kv(rows), title="[bold]Model", box=box.ROUNDED, expand=True)


def _machine(r: Dict[str, Any]) -> Panel:
    m = r["machine"]
    rows = [
        ("Machine", m.get("machine")),
        ("Processor", m.get("processor")),
        ("CPU", f"{m.get('physical_cores') or '?'} cores / {m.get('cpu_count')} threads"),
        ("RAM", f"{m['ram_gb']} GB" if "ram_gb" in m else None),
        ("GPU", ", ".join(m["gpus"]) if m.get("gpus") else "none found"),
        ("Python / NumPy", f"{m.get('python')} / {m.get('numpy')}"),
    ]
    return Panel(_kv(rows), title="[bold]Machine", box=box.ROUNDED, expand=True)


def _storage(r: Dict[str, Any]) -> Panel:
    s = r["storage"]
    parts: List[Any] = []
    t = Table(box=box.SIMPLE_HEAD, expand=False, padding=(0, 1))
    has_code = any("code_bits_per_weight" in d for d in s["by_storage_type"].values())
    for c in ("Storage type", "Encoding", "Tensors", "Weights", "Bytes", "Bits/weight", "Code bits",
              "Decoder metadata", "Share"):
        if c == "Code bits" and not has_code:
            continue
        t.add_column(c, justify="left" if c in ("Storage type", "Encoding") else "right",
                     overflow="fold", max_width=44 if c == "Encoding" else None)
    total = sum(d["bytes"] for d in s["by_storage_type"].values()) or 1
    for name, d in s["by_storage_type"].items():
        meta = d.get("decoder_metadata_bytes")
        t.add_row(name, d.get("description", ""), f"{d['tensors']:,}", human_count(d["weights"]),
                  human_bytes(d["bytes"]), f"{d['bits_per_weight']:.3f}",
                  *([str(d.get("code_bits_per_weight", ""))] if has_code else []),
                  (human_bytes(meta) if meta else "none") if meta is not None else "",
                  f"{100 * d['bytes'] / total:.1f}%")
    parts.append(t)
    rows = [
        ("File size", f"{human_bytes(s['file_bytes'])}" + (f" in {len(s['files'])} files" if len(s["files"]) > 1 else "")),
        ("Weights", human_bytes(s["weight_bytes"])),
    ]
    if s.get("buffer_bytes"):
        rows.append(("Buffers", f"{human_bytes(s['buffer_bytes'])} (masks, caches ...; not in the table above, "
                                "see Architecture)"))
    q = s.get("quant_metadata_tensors")
    if q:
        rows.append(("Quantization tensors", f"{q['tensors']} tensors, {human_bytes(q['bytes'])} "
                                             f"(scales, zero points ...: {', '.join(q['examples'])})"))
    rows += [
        ("Decoder metadata, total", human_bytes(s["decoder_metadata_bytes"])),
        ("Headers and other data", human_bytes(s["header_and_other_bytes"])),
        ("Bits per weight", f"{s['bits_per_weight']:.3f}  (weights + decoder metadata)"),
        ("Saving", f"{s['saving_pct_vs_fp32']:.2f}% vs FP32,  {s['saving_pct_vs_fp16']:.2f}% vs FP16"),
    ]
    for name, d in s["by_storage_type"].items():
        if d.get("codebook"):
            cb = d["codebook"]
            rows.append((f"{name} codebook", f"{cb['entries']} entries, {human_bytes(cb['bytes'])} ({cb['where']})"))
        if d.get("not_decoded"):
            rows.append((f"{name} not decoded", d["not_decoded"]))
    qc = s.get("quantization_config")
    if qc:
        rows.append(("quantization_config", ", ".join(f"{k}={v}" for k, v in list(qc.items())[:8])))
    parts.append(_kv(rows))
    return Panel(Group(*parts), title="[bold]Storage", box=box.ROUNDED, expand=True)


def _architecture(r: Dict[str, Any], max_layers: int) -> Panel:
    a = r["architecture"]
    parts: List[Any] = []
    cfg = a.get("config") or {}
    if cfg:
        rows = []
        for k, v in cfg.items():
            if isinstance(v, dict):
                v = ", ".join(f"{kk}={vv}" for kk, vv in list(v.items())[:6])
            elif isinstance(v, list):
                v = ", ".join(str(x) for x in v[:8]) + (" ..." if len(v) > 8 else "")
            rows.append((k, v))
        parts.append(_kv(rows))
        parts.append(Text(""))

    parts.append(Text("Where the parameters are", style="bold"))
    t = Table(box=None, show_header=False, padding=(0, 1))
    t.add_column()
    t.add_column(justify="right")
    t.add_column(justify="right")
    t.add_column()
    for k, d in a["by_category"].items():
        t.add_row(k, human_count(d["params"]), f"{d['pct']:.1f}%", _bar(d["pct"] / 100))
    parts.append(t)
    for line in a.get("summary", [])[:1]:
        parts.append(Text(line, style="dim"))

    layers = a["layers"]
    if layers:
        parts.append(Text(""))
        parts.append(Text(f"Per layer ({a['total_layers']} layers)", style="bold"))
        cats = [c for c in ("attention", "mlp", "norm", "embedding", "other", "buffers")
                if any(c in row for row in layers)]
        lt = Table(box=box.SIMPLE_HEAD, padding=(0, 1))
        lt.add_column("Layer", justify="right")
        lt.add_column("Params", justify="right")
        lt.add_column("Share", justify="right")
        for c in cats:
            lt.add_column(c.capitalize(), justify="right")
        lt.add_column("")
        biggest = max(row["params"] for row in layers) or 1
        shown = layers
        if len(layers) > max_layers:
            half = max_layers // 2
            shown = layers[:half] + [None] + layers[-half:]
        for row in shown:
            if row is None:
                lt.add_row("...", *([""] * (len(cats) + 3)))
                continue
            lt.add_row(str(row["layer"]), human_count(row["params"]), f"{row['pct']:.2f}%",
                       *[human_count(row.get(c, 0)) for c in cats], _bar(row["params"] / biggest, 16))
        parts.append(lt)
        if a.get("layers_uniform"):
            parts.append(Text("Every layer has the same number of parameters.", style="dim"))

    if a.get("buffers"):
        parts.append(Text(""))
        parts.append(Text("Buffers (stored with the model, not learned)", style="bold"))
        bt = Table(box=box.SIMPLE_HEAD, padding=(0, 1))
        for c in ("Kind", "Tensors", "Values", "Bytes", "Type", "Shape", "Example"):
            bt.add_column(c, justify="right" if c in ("Tensors", "Values", "Bytes") else "left", overflow="fold")
        for k, g in a["buffers"].items():
            bt.add_row(k, str(g["tensors"]), human_count(g["values"]), human_bytes(g["bytes"]),
                       ", ".join(g["dtypes"]), ", ".join(g["shapes"]), g["examples"][0])
        parts.append(bt)
        parts.append(Text("Parameter counts, shares and the Weights panel cover learned parameters only.",
                          style="dim"))

    parts.append(Text(""))
    parts.append(Text("Largest tensors", style="bold"))
    tt = Table(box=box.SIMPLE_HEAD, padding=(0, 1))
    for c in ("Tensor", "Shape", "Type", "Params", "Share"):
        tt.add_column(c, justify="right" if c in ("Params", "Share") else "left", overflow="fold")
    for x in a["largest_tensors"]:
        tt.add_row(x["name"], " x ".join(map(str, x["shape"])), x["dtype"], human_count(x["params"]),
                   f"{x['pct']:.2f}%")
    parts.append(tt)
    sc = a.get("shape_counts") or {}
    if sc:
        parts.append(Text("Most common shapes: " + ",  ".join(f"{k} (x{v})" for k, v in list(sc.items())[:6]),
                          style="dim"))
    return Panel(Group(*parts), title="[bold]Architecture", box=box.ROUNDED, expand=True)


def _histogram(hist: Dict[str, int], width: int = 40) -> Table:
    total = sum(hist.values()) or 1
    peak = max(hist.values()) or 1
    t = Table(box=None, show_header=False, padding=(0, 1))
    t.add_column(justify="right", style="dim")
    t.add_column()
    t.add_column(justify="right")
    for label, c in hist.items():
        t.add_row(label, _bar(c / peak, width), f"{100 * c / total:.3f}%")
    return t


def _weights(r: Dict[str, Any]) -> Panel:
    w = r.get("weights") or {}
    if not w:
        return Panel("No weights in this file could be decoded here; layout and storage above are still exact.",
                     title="[bold]Weights", box=box.ROUNDED)
    src = w["source"]
    rows = [
        ("Learned weights read", f"{w['weights']:,}" + (" (all)" if src.get("all") else
                                                f", sampled evenly from {human_count(src['decodable_weights'])}")
         + ", decoded with the model's own format"),
        ("Range", f"{w['min']:.6g} to {w['max']:.6g}"),
        ("Mean / std", f"{w['mean']:.6g} / {w['std']:.6g}"),
        ("Zeros", f"{100 * w['zero_fraction']:.3f}%"),
        ("Outliers beyond 6σ", f"{100 * w['outlier_fraction_6sigma']:.4f}%"),
        ("Distinct values", f"{w['distinct_values']:,}"),
    ]
    if src.get("not_decoded_weights"):
        rows.append(("Not decoded", f"{human_count(src['not_decoded_weights'])} weights (see Storage)"))
    return Panel(Group(_kv(rows), Text(""), Text("Value distribution (in standard deviations from the mean)",
                                                  style="bold"), _histogram(w["histogram_sigma"])),
                 title="[bold]Weights", box=box.ROUNDED, expand=True)


def _scaling_table(title: str, sc: Dict[str, Any]) -> List[Any]:
    st = Table(box=box.SIMPLE_HEAD, padding=(0, 1), title=title, title_justify="left")
    st.add_column("Weights", justify="right")
    st.add_column("Decode", justify="right")
    st.add_column("M weights/s", justify="right")
    for p in sc["points"]:
        st.add_row(f"{p['weights']:,}", f"{p['decode_ms']:.3f} ms", f"{p['million_weights_per_second']:.1f}")
    return [st, Text(f"{sc['verdict']}: throughput at N is {sc['throughput_ratio_largest_vs_smallest']:.2f}x "
                     f"the throughput at N/8; fixed cost {sc['fixed_overhead_ms']:.3f} ms, "
                     f"{sc['ns_per_weight']:.2f} ns per weight", style="dim")]


def _lin(sc: Dict[str, Any]) -> str:
    if not sc:
        return ""
    return ("[green]yes" if sc["linear"] else "[yellow]no") + f" ({sc['throughput_ratio_largest_vs_smallest']:.2f}x)"


def _decode(r: Dict[str, Any]) -> Panel:
    d = r["decode"]
    t = Table(box=box.SIMPLE_HEAD, padding=(0, 1))
    for c, j in (("Storage type", "left"), ("Decoder", "left"), ("Weights timed", "right"),
                 ("Decode (median)", "right"), ("M weights/s", "right"), ("Weights of this type", "right"),
                 ("Time to decode them all", "right"), ("Scales linearly", "left")):
        t.add_column(c, justify=j, overflow="fold")
    for c in d["by_storage_type"]:
        t.add_row(c["storage_type"], c["decoder"], f"{c['weights']:,}", f"{c['decode_median_ms']:.3f} ms",
                  f"{c['million_weights_per_second']:.1f}", human_count(c.get("weights_of_this_type", 0)),
                  human_time(c.get("projected_decode_s_for_all", 0.0)), _lin(c.get("scaling")))
    rows = [("Total weights decoding time", f"{human_time(d['projected_total_decode_s'])} projected for "
             f"{human_count(d['weights_covered'])} weights ({d['projected_million_weights_per_second']:.1f} M weights/s)")]
    m = d.get("measured_total")
    if m:
        rows.append(("Measured (--full)", f"{human_time(m['decode_s'])} ({m['million_weights_per_second']:.1f} M weights/s)"))
    parts: List[Any] = [
        Text(f"{d['source']}; median of {d['repeat']} runs, one CPU thread.", style="dim"), t, _kv(rows)]
    main = max(d["by_storage_type"], key=lambda c: c.get("weights_of_this_type", 0))
    if main.get("scaling"):
        parts += _scaling_table(f"Scaling: {main['storage_type']}", main["scaling"])
    parts.append(Text("Linear means throughput at N stays within 15% of throughput at N/8 (best of 7 runs per size). "
                      "This is the speed of turning stored weights into float32, not token generation speed.",
                      style="dim"))
    return Panel(Group(*parts), title="[bold]Decoding speed", box=box.ROUNDED, expand=True)


def _plugins(r: Dict[str, Any]) -> Panel:
    p = r["plugins"]
    t = Table(box=box.SIMPLE_HEAD, padding=(0, 1))
    for c in ("Codec", "Bits/weight", "Saving vs model", "Metadata", "Decode (median)", "M weights/s",
              "All weights", "Exact", "Scales linearly"):
        t.add_column(c, justify="left" if c == "Codec" else "right")
    for c in p["codecs"]:
        if "error" in c:
            t.add_row(c["codec"], "", "", "", "", "", "", "[red]error", c["error"])
            continue
        meta = c.get("decoder_metadata_bytes")
        t.add_row(c["codec"], f"{c['bits_per_weight']:.3f}", f"{c['saving_pct_vs_model_storage']:.2f}%",
                  "" if meta is None else human_bytes(meta), f"{c['decode_median_ms']:.3f} ms",
                  f"{c['million_weights_per_second']:.1f}", human_time(c.get("projected_decode_s_for_all", 0.0)),
                  "[green]yes" if c["exact"] else "[red]NO", _lin(c.get("scaling")))
    return Panel(Group(Text(f"Input: the first {p['codecs'][0]['weights']:,} {p['storage_type']} weights, "
                            f"{p['input']}.", style="dim"), t),
                 title="[bold]Your codecs", box=box.ROUNDED, expand=True)


_DN = {"float32": "FP32", "float16": "FP16", "bfloat16": "BF16", "float64": "FP64"}


def _ci(st: Dict[str, Any], scale: float = 1000.0, unit: str = "ms") -> str:
    lo, hi = st["ci95_median"]
    return f"{st['median'] * scale:.2f} {unit} (95% CI {lo * scale:.2f} to {hi * scale:.2f}, n={st['n']})"


def _cmp_text(c: Dict[str, Any]) -> str:
    return (f"{c['ratio']:.2f}x (95% CI {c['ci95'][0]:.2f}x to {c['ci95'][1]:.2f}x, p={c['p_value']:.3g}, "
            + ("[green]significant[/green]" if c["significant"] else "not significant") + ")")


def _inference(r: Dict[str, Any]) -> Panel:
    run = r["run"]
    t = Table(box=box.SIMPLE_HEAD, padding=(0, 1))
    for c in ("Compute dtype", "Load", "Forward pass (median, 95% CI)", "Prefill tok/s", "Generate tok/s",
              "ms/token", "Weights in memory", "Memory added"):
        t.add_column(c, justify="left" if c in ("Compute dtype", "Forward pass (median, 95% CI)") else "right",
                     overflow="fold")
    for x in run["inference"]:
        name = _DN.get(x["compute_dtype"], x["compute_dtype"])
        if "error" in x:
            t.add_row(name, "", "[red]failed", "", "", "", "", "")
            continue
        t.add_row(name, human_time(x["load_s"]), _ci(x["forward"]), f"{x['prefill_tokens_per_s']:,.0f}",
                  f"{x['decode_tokens_per_s']:,.1f}" if x.get("decode_tokens_per_s") else "",
                  f"{x['ms_per_token']:.1f}" if x.get("ms_per_token") else "",
                  human_bytes(x["param_bytes_in_memory"]),
                  human_bytes(x["load_memory_added_bytes"] + x["run_memory_added_bytes"]))
    first = next((x for x in run["inference"] if "error" not in x), {})
    parts: List[Any] = [Text(f"Device {run['device']}; {run['inputs']}, batch {first.get('batch', '?')} x "
                             f"{first.get('seq', '?')} tokens; generation {first.get('gen_tokens', 0)} new tokens "
                             "after a 16-token prompt. Weights stored as "
                             f"{_DN.get(run['stored_dtype'], run['stored_dtype'])}.", style="dim"), t]
    for x in run["inference"]:
        if "error" in x:
            parts.append(Text(f"{_DN.get(x['compute_dtype'], x['compute_dtype'])}: {x['error']}", style="red"))
    c = run.get("inference_compare")
    if c and c.get("forward"):
        rows = [(f"{_DN.get(c['other'], c['other'])} vs FP32, forward pass", _cmp_text(c["forward"]))]
        if c.get("generate"):
            rows.append((f"{_DN.get(c['other'], c['other'])} vs FP32, generation", _cmp_text(c["generate"])))
        if c.get("load"):
            rows.append((f"{_DN.get(c['other'], c['other'])} vs FP32, load", f"{c['load']['ratio']:.2f}x (one run)"))
        parts += [Text(""), Text("Measured effect of the compute dtype (time ratio, lower is faster)", style="bold"),
                  _kv(rows)]
    return Panel(Group(*parts), title="[bold]Inference time", box=box.ROUNDED, expand=True)


def _training(r: Dict[str, Any]) -> Panel:
    run = r["run"]
    t = Table(box=box.SIMPLE_HEAD, padding=(0, 1))
    for c in ("Setup", "Forward", "Backward", "Optimizer", "Step (median, 95% CI)", "Tokens/s", "Memory added"):
        t.add_column(c, justify="left" if c in ("Setup", "Step (median, 95% CI)") else "right", overflow="fold")
    for x in run["training"]:
        name = "FP32 weights" + (f" + autocast {_DN.get(x['autocast'], x['autocast'])}" if x.get("autocast") else "")
        if "error" in x:
            t.add_row(name, "", "", "", f"[red]failed: {x['error']}", "", "")
            continue
        t.add_row(name, f"{x['forward']['median'] * 1000:.1f} ms", f"{x['backward']['median'] * 1000:.1f} ms",
                  f"{x['optimizer']['median'] * 1000:.1f} ms", _ci(x["step"]), f"{x['tokens_per_s']:,.0f}",
                  human_bytes(x["memory_added_bytes"]))
    first = next((x for x in run["training"] if "error" not in x), {})
    parts: List[Any] = [Text(f"AdamW, batch {first.get('batch', '?')} x {first.get('seq', '?')} random tokens, "
                             f"{first.get('steps', '?')} timed steps after one warm-up step, on {run['device']}.",
                             style="dim"), t]
    c = run.get("training_compare")
    if c and c.get("step"):
        parts += [_kv([(f"{c['other']} vs FP32, step", _cmp_text(c["step"]))])]
    return Panel(Group(*parts), title="[bold]Training time", box=box.ROUNDED, expand=True)


def _impact(r: Dict[str, Any]) -> Panel:
    d = r["decode_impact"]
    t = Table(box=box.SIMPLE_HEAD, padding=(0, 1))
    for c in ("Phase", "Phase time", "Decode time", "Decode share", "Scenario"):
        t.add_column(c, justify="right" if c in ("Phase time", "Decode time", "Decode share") else "left",
                     overflow="fold")
    for x in d["rows"]:
        t.add_row(x["phase"], human_time(x["time_s"]), human_time(x["decode_s"]), f"{x['share_pct']:.1f}%", x["how"])
    parts: List[Any] = [
        Text(f"Decoding all stored weights to FP32 takes {human_time(d['decode_all_weights_s'])} "
             f"({d['decode_source']}). Phase times are measured; shares are estimates for each scenario.",
             style="dim"), t]
    if d.get("measured_dtype_effect"):
        c = d["measured_dtype_effect"]
        parts.append(_kv([(f"Measured: computing in {_DN.get(c['other'], c['other'])} instead of decoding to FP32",
                           _cmp_text(c["forward"]) + " forward-pass time")]))
    return Panel(Group(*parts), title="[bold]How weight decoding affects inference and training",
                 box=box.ROUNDED, expand=True)


def _insights(r: Dict[str, Any]) -> Panel:
    t = Table.grid(padding=(0, 1))
    t.add_column()
    t.add_column()
    for x in r["insights"]:
        t.add_row("[yellow]![/yellow]" if x["level"] == "warn" else "[cyan]•[/cyan]", x["text"])
    hidden = r.get("warnings_hidden")
    if hidden:
        t.add_row("", Text(f"{hidden} warning(s) hidden by --no-warnings.", style="dim"))
    return Panel(t, title="[bold]Insights", box=box.ROUNDED, expand=True)


def render(report: Dict[str, Any], console: Console = None, max_layers: int = 40) -> None:
    console = console or Console()
    console.print(_overview(report))
    console.print(_machine(report))
    console.print(_storage(report))
    console.print(_architecture(report, max_layers))
    console.print(_weights(report))
    if report.get("decode"):
        console.print(_decode(report))
    if report.get("plugins"):
        console.print(_plugins(report))
    run = report.get("run") or {}
    if run.get("inference"):
        console.print(_inference(report))
    if run.get("training"):
        console.print(_training(report))
    if report.get("decode_impact"):
        console.print(_impact(report))
    if report.get("insights") or report.get("warnings_hidden"):
        console.print(_insights(report))
    console.print(Text(f"Done in {report['seconds']:.1f} s. Add --json for every number.", style="dim"))
