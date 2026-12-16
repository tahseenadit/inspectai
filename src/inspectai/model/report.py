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
        ("Parameters", f"{human_count(a['total_params'])} ({a['total_params']:,})"),
        ("Tensors", f"{a['total_tensors']:,}"),
        ("Layers", f"{a['total_layers']}" + (f"  ({a['layer_stack']}.N)" if a.get("layer_stack") else "")),
        ("Size on disk", f"{human_bytes(s['file_bytes'])}  ({s['bits_per_param_on_disk']:.2f} bits per parameter)"),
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
    parts = []
    t = Table(box=box.SIMPLE_HEAD, expand=False)
    for c in ("Storage type", "Tensors", "Parameters", "Bytes", "Share"):
        t.add_column(c, justify="right" if c != "Storage type" else "left")
    total = s["tensor_bytes"] or 1
    for name, d in s["by_dtype"].items():
        t.add_row(name, f"{d['tensors']:,}", human_count(d["params"]), human_bytes(d["bytes"]),
                  f"{100 * d['bytes'] / total:.1f}%")
    parts.append(t)
    rows = [
        ("Weights", human_bytes(s["tensor_bytes"])),
        ("Headers and other data", human_bytes(s["header_and_other_bytes"])),
        ("Same model at", "   ".join(f"{k} {human_bytes(v)}" for k, v in s["size_at"].items())),
    ]
    pj = s.get("projected")
    if pj:
        base = pj["int8_bytes"] or 1
        rows.append(("Compressed INT8, projected",
                     f"entropy bound {human_bytes(pj['entropy_bound_bytes'])} "
                     f"({100 * (1 - pj['entropy_bound_bytes'] / base):.1f}% smaller)   "
                     f"Huffman {human_bytes(pj['huffman_bytes'])}   "
                     f"INT4/INT8 bitmap {human_bytes(pj['bitmap_int4_int8_bytes'])}"))
    if len(s["files"]) > 1:
        rows.append(("Files", ", ".join(f"{f['file']} ({human_bytes(f['bytes'])})" for f in s["files"][:6])
                     + (" ..." if len(s["files"]) > 6 else "")))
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
        cats = [c for c in ("attention", "mlp", "norm", "embedding", "other") if any(c in row for row in layers)]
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
    # Group the 256 codes into 17 buckets: |q| small values one by one, tails together.
    buckets = [("<= -64", lambda v: v <= -64), ("-63..-32", lambda v: -63 <= v <= -32),
               ("-31..-16", lambda v: -31 <= v <= -16), ("-15..-9", lambda v: -15 <= v <= -9)]
    buckets += [(str(i), (lambda i: lambda v: v == i)(i)) for i in range(-8, 8)]
    buckets += [("8..15", lambda v: 8 <= v <= 15), ("16..31", lambda v: 16 <= v <= 31),
                ("32..63", lambda v: 32 <= v <= 63), (">= 64", lambda v: v >= 64)]
    vals = {int(k): c for k, c in hist.items()}
    total = sum(vals.values()) or 1
    counts = [(label, sum(c for v, c in vals.items() if f(v))) for label, f in buckets]
    peak = max(c for _, c in counts) or 1
    t = Table(box=None, show_header=False, padding=(0, 1))
    t.add_column(justify="right", style="dim")
    t.add_column()
    t.add_column(justify="right")
    for label, c in counts:
        t.add_row(label, _bar(c / peak, width), f"{100 * c / total:.2f}%")
    return t


def _weights(r: Dict[str, Any]) -> Panel:
    w = r.get("weights") or {}
    if not w:
        return Panel("No weights could be decoded from this file (e.g. GGUF K-quants). "
                     "Layout and storage above are still exact.", title="[bold]Weights", box=box.ROUNDED)
    src = w["source"]
    hp, bp = w["huffman"], w["bitmap_int4_int8"]
    rows = [
        ("Weights analysed", f"{w['weights']:,}" + (" (all)" if src.get("full") else
                                                    f" sampled evenly from {human_count(src['decodable_params'])}")),
        ("As INT8", src.get("quantization")),
        ("Zeros", f"{100 * w['zero_fraction']:.2f}%"),
        ("Distinct values", f"{w['unique_values']} of 256"),
        ("Spread", f"mean {w['mean_code']:.2f}, std {w['std_code']:.2f} (in INT8 steps)"),
        ("Entropy", f"{w['entropy_bits_per_weight']:.3f} bits per weight "
                    f"({w['entropy_saving_pct_vs_int8']:.1f}% below INT8 at best)"),
        ("Huffman, projected", f"{hp['bits_per_weight']:.3f} bits per weight, saving {hp['saving_pct_vs_int8']:.2f}%, "
                               f"max code length {hp['max_code_length']}"
                               + (f" (limited from {hp['unlimited_max_code_length']})"
                                  if hp['unlimited_max_code_length'] != hp['max_code_length'] else "") + ", "
                               f"{hp['codebook_symbols']} symbols, "
                               f"codebook {hp['codebook_bytes']} B, lookup table {hp['lookup_table_bytes']:,} B "
                               f"({hp['lookup_table_bits']}-bit)"),
        ("INT4/INT8 bitmap, projected", f"{bp['predicted_bits_per_weight']:.3f} bits per weight, "
                                        f"saving {bp['predicted_saving_pct']:.2f}%, "
                                        f"{100 * bp['signed_int4_fraction']:.1f}% of weights fit in INT4"),
    ]
    if src.get("skipped_tensors"):
        rows.append(("Not decoded", f"{src['skipped_tensors']} tensors (storage type not decodable here)"))
    return Panel(Group(_kv(rows), Text(""), Text("INT8 value distribution", style="bold"), _histogram(w["histogram"])),
                 title="[bold]Weights", box=box.ROUNDED, expand=True)


def _decode(r: Dict[str, Any]) -> Panel:
    d = r["decode"]
    total = r["architecture"]["total_params"]
    t = Table(box=box.SIMPLE_HEAD, padding=(0, 1))
    for c, j in (("Decoder", "left"), ("Bits/weight", "right"), ("Saving", "right"), ("Metadata", "right"),
                 ("Decode (median)", "right"), ("M weights/s", "right"), (f"All {human_count(total)} weights", "right"),
                 ("Exact", "center"), ("Scales linearly", "left")):
        t.add_column(c, justify=j)
    for c in d["codecs"]:
        if "error" in c:
            t.add_row(c["codec"], "", "", "", "", "", "", "[red]error", c["error"])
            continue
        sc = c.get("scaling")
        lin = ""
        if sc:
            lin = ("[green]yes" if sc["linear"] else "[yellow]no") + f" ({sc['throughput_ratio_largest_vs_smallest']:.2f}x)"
        t.add_row(c["codec"], f"{c['bits_per_weight']:.3f}", f"{c['saving_pct_vs_int8']:.2f}%",
                  f"{c['decoder_metadata_bytes']} B", f"{c['decode_median_ms']:.3f} ms",
                  f"{c['million_weights_per_second']:.1f}",
                  human_time(c.get("projected_full_model_decode_s", 0.0)),
                  "[green]yes" if c["exact"] else "[red]NO", lin)
    parts: List[Any] = [
        Text(f"{d['weights']:,} weights ({d['source']}), median of {d['repeat']} runs, one CPU thread.", style="dim"),
        t,
    ]
    # Scaling detail for the bitmap codec (or the first one that has it).
    pick = next((c for c in d["codecs"] if c.get("scaling") and "bitmap" in c["codec"]), None) or \
        next((c for c in d["codecs"] if c.get("scaling")), None)
    if pick:
        sc = pick["scaling"]
        st = Table(box=box.SIMPLE_HEAD, padding=(0, 1), title=f"Scaling: {pick['codec']}", title_justify="left")
        st.add_column("Weights", justify="right")
        st.add_column("Decode", justify="right")
        st.add_column("M weights/s", justify="right")
        for p in sc["points"]:
            st.add_row(f"{p['weights']:,}", f"{p['decode_ms']:.3f} ms", f"{p['million_weights_per_second']:.1f}")
        parts.append(st)
        parts.append(Text(f"{sc['verdict']}; fixed cost {max(0.0, sc['fixed_overhead_ms']):.3f} ms, "
                          f"{sc['ns_per_weight']:.2f} ns per weight", style="dim"))
    parts.append(Text("Linear means throughput at N stays within 15% of throughput at N/8. "
                      "This is weight decoding speed, not token generation speed.", style="dim"))
    return Panel(Group(*parts), title="[bold]Decoding speed", box=box.ROUNDED, expand=True)


def render(report: Dict[str, Any], console: Console = None, max_layers: int = 40) -> None:
    console = console or Console()
    console.print(_overview(report))
    console.print(_machine(report))
    console.print(_storage(report))
    console.print(_architecture(report, max_layers))
    console.print(_weights(report))
    if report.get("decode"):
        console.print(_decode(report))
    console.print(Text(f"Done in {report['seconds']:.1f} s. Add --json for every number.", style="dim"))
