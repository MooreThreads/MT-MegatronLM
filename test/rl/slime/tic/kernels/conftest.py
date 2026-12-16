"""Unified pytest configuration and reporting for RL-align kernel tests."""

from __future__ import annotations

from html import escape
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

_TIC_ROOT = str(Path(__file__).resolve().parent.parent)
if _TIC_ROOT not in sys.path:
    sys.path.insert(0, _TIC_ROOT)

_KERNELS_ROOT = Path(__file__).resolve().parent
_RL_KERNEL_ROOT = _KERNELS_ROOT.parents[5] / "RL-Kernel"
if str(_RL_KERNEL_ROOT) not in sys.path:
    sys.path.insert(0, str(_RL_KERNEL_ROOT))
_IMPL_ORDER = {
    "aligned": 0,
    "megatron": 1,
    "sglang": 2,
    "sglang_masked": 3,
    "sglang_packed": 4,
    "te": 5,
    "torch": 6,
}


def pytest_addoption(parser):
    parser.addoption("--gemm-invariance-impl", choices=("aligned", "mudnn", "torch", "te", "sglang"))
    parser.addoption(
        "--report-dir",
        type=Path,
        default=None,
        help="Directory to write unified summary.md and results.json (default: kernels/runs/<timestamp>)",
    )


def _git_rev(path: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or None
    except Exception:
        return None


def _collect_env_metadata() -> dict:
    meta: dict = {
        "timestamp": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
    }
    for name in ("torch", "torch_musa", "triton"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "__version__"):
            meta[name] = str(mod.__version__)
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "musa"):
        try:
            if torch_mod.musa.is_available():
                idx = torch_mod.musa.current_device()
                meta["device"] = f"musa:{idx} ({torch_mod.musa.get_device_name(idx)})"
        except Exception:
            pass

    repos: dict[str, str] = {}
    titan_rev = _git_rev(_KERNELS_ROOT)
    if titan_rev:
        repos["Megatron-MUSA-Titan"] = titan_rev
    for mod_name, label in (
        ("rl_engine", "RL-Kernel"),
        ("sglang", "sglang"),
        ("megatron", "Megatron-LM"),
        ("transformer_engine", "TransformerEngine"),
    ):
        mod = sys.modules.get(mod_name)
        mod_file = getattr(mod, "__file__", None) if mod is not None else None
        if mod_file:
            rev = _git_rev(Path(mod_file).resolve().parent)
            if rev:
                repos[label] = rev
    meta["repos"] = repos
    return meta


def _parse_nodeid(nodeid: str) -> tuple[str | None, str]:
    marker = "kernels/ops/"
    if marker not in nodeid:
        return None, "other"
    tail = nodeid.split(marker, 1)[1]
    parts = tail.split("/")
    op = parts[0] if parts else "unknown"
    file_part = parts[1].split("::", 1)[0] if len(parts) > 1 else ""
    func_part = nodeid.split("::", 1)[1] if "::" in nodeid else ""
    if "batch_invariant" in file_part or "invariance" in func_part:
        cat = "batch_invariant"
    elif "accuracy" in file_part or "reference" in func_part:
        cat = "accuracy"
    else:
        cat = "other"
    return op, cat


def _normalize_metrics(user_properties: list[tuple[str, object]]) -> list[dict]:
    records: list[dict] = []
    for key, val in user_properties:
        if key == "gemm_error" and isinstance(val, dict):
            records.append({
                "op": "gemm",
                "case": f"({val['m']},{val['k']},{val['n']}) {val.get('case', '')}".strip(),
                "output": "output",
                "impl": val["implementation"],
                "mean_abs_diff": float(val["mean_abs_diff"]),
                "max_abs_diff": float(val["max_abs_diff"]),
                "extra": {"dtype": val.get("dtype"), "layout": val.get("layout")},
            })
        elif key == "rmsnorm_error" and isinstance(val, dict):
            records.append({
                "op": "rmsnorm",
                "case": f"{val.get('operator', 'rmsnorm')} {val.get('input_shape')}",
                "output": val.get("output", "normalized"),
                "impl": val["implementation"],
                "mean_abs_diff": float(val["mean_abs_diff"]),
                "max_abs_diff": float(val["max_abs_diff"]),
                "extra": {"dtype": val.get("dtype")},
            })
        elif key == "rope_error" and isinstance(val, dict):
            records.append({
                "op": "rope",
                "case": f"T={val.get('tokens')} {val.get('positions')}",
                "output": val.get("output", "query"),
                "impl": val["implementation"],
                "mean_abs_diff": float(val["mean_abs_diff"]),
                "max_abs_diff": float(val["max_abs_diff"]),
                "extra": {"shape": val.get("shape")},
            })
        elif key == "topk_error" and isinstance(val, dict):
            extra = {
                "id_slot_mismatches": val.get("id_slot_mismatches"),
                "id_set_mismatch_rows": val.get("id_set_mismatch_rows"),
                "elements": val.get("elements"),
            }
            records.append({
                "op": "topk",
                "case": f"{val.get('input_shape')}",
                "output": val.get("output", "weights"),
                "impl": val["implementation"],
                "mean_abs_diff": float(val["mean_abs_diff"]),
                "max_abs_diff": float(val["max_abs_diff"]),
                "extra": extra,
            })
        elif key == "swiglu_error" and isinstance(val, (tuple, list)) and len(val) == 4:
            m, impl, mean_v, max_v = val
            records.append({
                "op": "swiglu",
                "case": f"M={m}",
                "output": "output",
                "impl": str(impl),
                "mean_abs_diff": float(mean_v),
                "max_abs_diff": float(max_v),
                "extra": {},
            })
        elif key in ("log_softmax_error", "attention_error") and isinstance(val, dict):
            op = key.removesuffix("_error")
            records.append({
                "op": op,
                "case": str(val.get("case", "")),
                "output": str(val.get("output", "output")),
                "impl": str(val.get("implementation", "aligned")),
                "mean_abs_diff": float(val["mean_abs_diff"]),
                "max_abs_diff": float(val["max_abs_diff"]),
                "extra": {
                    k: v
                    for k, v in val.items()
                    if k not in ("case", "output", "implementation", "mean_abs_diff", "max_abs_diff")
                },
            })
    return records


def _fmt_num(x: float) -> str:
    if x == 0.0:
        return "0"
    return f"{x:.2e}"


def _fmt_ratio(passed: int, total: int) -> str:
    if total == 0:
        return "-"
    mark = "PASS" if passed == total else "FAIL"
    return f"{mark} ({passed}/{total})"


def _impl_sort_key(impl: str) -> tuple[int, str]:
    return (_IMPL_ORDER.get(impl, 99), impl)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    op_counts: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: {
            category: {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
            for category in ("accuracy", "batch_invariant", "other")
        }
    )
    metrics: list[dict] = []
    non_passing: list[dict] = []
    any_kernel_test = False

    for outcome in ("passed", "failed", "error", "skipped"):
        for report in terminalreporter.stats.get(outcome, []):
            op, cat = _parse_nodeid(report.nodeid)
            if op is None:
                continue
            if outcome == "passed" and report.when != "call":
                continue
            any_kernel_test = True
            op_counts[op][cat][outcome] += 1
            if report.when == "call":
                metrics.extend(_normalize_metrics(report.user_properties))
            if outcome != "passed":
                non_passing.append({
                    "op": op,
                    "category": cat,
                    "nodeid": report.nodeid,
                    "outcome": outcome,
                    "when": report.when,
                })

    if not any_kernel_test:
        return

    meta = _collect_env_metadata()

    by_op: dict[str, list[dict]] = defaultdict(list)
    for row in metrics:
        by_op[row["op"]].append(row)

    lines = [
        "# RL-Align Kernel Test Summary",
        "",
        "## Environment & Versions",
        "",
        f"- **Timestamp**: `{meta['timestamp']}`",
        f"- **Python**: `{meta['python']}`",
    ]
    for k in ("device", "torch", "torch_musa", "triton"):
        if k in meta:
            lines.append(f"- **{k}**: `{meta[k]}`")
    if meta.get("repos"):
        repo_str = ", ".join(f"`{k}@{v}`" for k, v in meta["repos"].items())
        lines.append(f"- **Repos**: {repo_str}")

    overview = ["| Operator | Accuracy | Batch-Invariant |", "| --- | ---: | ---: |"]
    for op in sorted(op_counts):
        accuracy = op_counts[op]["accuracy"]
        bi = op_counts[op]["batch_invariant"]
        overview.append(
            f"| `{op}` | {_fmt_ratio(accuracy['passed'], sum(accuracy.values()))} "
            f"| {_fmt_ratio(bi['passed'], sum(bi.values()))} |"
        )

    op_impl_max: dict[str, dict[str, float]] = defaultdict(dict)
    op_impl_mean_max: dict[str, dict[str, float]] = defaultdict(dict)
    overview_rows = defaultdict(list)
    for op in sorted(by_op):
        groups = defaultdict(list)
        for row in by_op[op]:
            path = row["case"].partition(" ")[0] if op == "attention" else ""
            groups[row["impl"], path].append(row)
        for impl, path in sorted(groups, key=lambda group: _impl_sort_key(group[0])):
            rows = groups[impl, path]
            mean_diff = max(r["mean_abs_diff"] for r in rows)
            max_diff = max(r["max_abs_diff"] for r in rows)
            # JSON aggregates both attention paths under the original implementation name.
            op_impl_mean_max[op][impl] = max(op_impl_mean_max[op].get(impl, 0.0), mean_diff)
            op_impl_max[op][impl] = max(op_impl_max[op].get(impl, 0.0), max_diff)
            if op == "gemm" and impl in ("te", "torch"):
                continue
            if op == "swiglu" and impl == "sglang_packed":
                continue
            label = "sglang" if impl == "sglang_masked" else impl
            if path:
                label += f" (MATE {path})"
            elif op == "gemm" and impl == "aligned":
                label += " (muDNN batch-invariant torch.mm)"
            overview_rows[op].append((label, _fmt_num(mean_diff), _fmt_num(max_diff)))

    lines.extend(["", "## Operator Overview", "", *overview])
    if overview_rows:
        lines.extend([
            "",
            "For each comparable case and output, aligned mean and maximum absolute errors must each be "
            "less than 10 times the corresponding Megatron and SGLang errors against FP64. "
            "A zero baseline requires zero aligned error.",
            "",
            "Each row shows the largest mean and maximum absolute errors across recorded cases and outputs, relative to FP64.",
            "",
            "<table>",
            "<thead><tr><th>Operator</th><th>Implementation</th><th>Mean Abs Diff</th><th>Max Abs Diff</th></tr></thead>",
            "<tbody>",
        ])
        for op, entries in overview_rows.items():
            op_cell = f'<td rowspan="{len(entries)}" align="center" valign="middle"><code>{escape(op)}</code></td>'
            for label, mean_s, max_s in entries:
                lines.append(
                    f'<tr>{op_cell}<td>{escape(label)}</td>'
                    f'<td align="right"><code>{mean_s}</code></td><td align="right"><code>{max_s}</code></td></tr>'
                )
                op_cell = ""
        lines.extend(["</tbody>", "</table>"])

    if by_op:
        lines.extend(["", "## Per-Operator Accuracy Details (mean / max abs diff vs FP64)"])
        for op in sorted(by_op):
            rows = by_op[op]
            impls = sorted({r["impl"] for r in rows}, key=_impl_sort_key)
            pivoted: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
            for r in rows:
                pivoted[(r["case"], r["output"])][r["impl"]] = r
            lines.extend([
                "",
                f"### `{op}`",
                "",
                "| Case | Output | " + " | ".join(impls) + " |",
                "| --- | --- | " + " | ".join("---:" for _ in impls) + " |",
            ])
            for (case, out_name) in sorted(pivoted):
                cells = []
                for impl in impls:
                    rec = pivoted[(case, out_name)].get(impl)
                    if rec is None:
                        cells.append("-")
                    else:
                        cell = f"{_fmt_num(rec['mean_abs_diff'])} / {_fmt_num(rec['max_abs_diff'])}"
                        slot_mm = rec.get("extra", {}).get("id_slot_mismatches")
                        if slot_mm:
                            cell += f" (id_mm={slot_mm})"
                        cells.append(cell)
                lines.append(f"| `{case}` | `{out_name}` | " + " | ".join(cells) + " |")

    lines.extend(["", "## Failed / Errored / Skipped Cases", ""])
    if non_passing:
        for item in non_passing:
            lines.append(f"- `{item['nodeid']}`: **{item['outcome']}** ({item['when']})")
    else:
        lines.append("None.")

    report_dir = config.getoption("--report-dir")
    if report_dir is None:
        runs_root = _KERNELS_ROOT / "runs"
        runs_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
        report_dir = Path(tempfile.mkdtemp(prefix=f"run-{stamp}-", dir=runs_root))
    else:
        report_dir = Path(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)

    md_path = report_dir / "summary.md"
    json_path = report_dir / "results.json"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "metadata": meta,
                "counts": {op: dict(cats) for op, cats in op_counts.items()},
                "worst_mean_abs_diff": dict(op_impl_mean_max),
                "worst_max_abs_diff": dict(op_impl_max),
                "metrics": metrics,
                "non_passing": non_passing,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    terminalreporter.write_sep("=", "RL-Align Kernel Summary")
    for line in overview:
        terminalreporter.write_line(line)
    if overview_rows:
        terminalreporter.write_line("| Operator | Implementation | Mean Abs Diff | Max Abs Diff |")
        for op, entries in overview_rows.items():
            for label, mean_s, max_s in entries:
                terminalreporter.write_line(f"| {op} | {label} | {mean_s} | {max_s} |")
    terminalreporter.write_line(f"Markdown report: {md_path}")
    terminalreporter.write_line(f"JSON report:     {json_path}")
