"""Team leaderboard for NIST_eval_v1 runs.

Usage:
    python scripts/leaderboard.py                         # all runs, one ranking per (val_set, mode, payloads)
    python scripts/leaderboard.py --mode main --val_set nist_bench
    python scripts/leaderboard.py --bom                   # UTF-8 BOM for Excel; Google Sheets does not need it

Reads  <runs_dir>/*/summary.json (written by scripts/score.py).
Writes <runs_dir>/leaderboard.csv  one row per run, ready for Google Sheets (File > Import, or paste)
       <runs_dir>/leaderboard.md   one table per (val_set, mode, payloads)

Runs from different (val_set, mode, payloads) groups are never ranked together: main uses 158 settings,
all adds diag/ext, and a run embedded with --payload_lengths 256 sets its threshold from 256-bit
negatives only. Ranking inside a group: TPR@1%FPR desc, then BER(det) asc, then AUC-ROC desc;
missing values sort last.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BENCH_ROOT = Path(__file__).resolve().parents[1]
PSNR_WARN_DB = 40.0
CATEGORIES = "ABCDEFGH"
MODE_ORDER = ("all", "main", "custom")
VAL_SET_ORDER = ("nist_bench", "custom")
LEVEL_COLUMNS = (("L1", "tpr_L1"), ("L2", "tpr_L2"), ("L3", "tpr_L3"), ("ICIP", "tpr_ICIP"))

CSV_COLUMNS = [
    "rank", "tag", "model", "val_set", "mode", "payloads", "n_images", "n_settings",
    "psnr", "ssim", "lpips", "r_lpips", "quality_flag", "comparable",
    "tpr_at_1pct_fpr", "fpr", "tpr_setting_tau", "auc_roc", "brier",
    "ber_detected", "bit_acc_detected", "ber_all", "exact_64_recovery", "exact_256_recovery",
    "tpr_L1", "tpr_L2", "tpr_L3", "tpr_ICIP",
    "tpr_0bit", "tpr_64bit", "tpr_256bit", "ber_64_det", "ber_256_det",
    "cat_A", "cat_B", "cat_C", "cat_D", "cat_E", "cat_F", "cat_G", "cat_H",
    "timestamp_utc",
]
def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _comparable(summary: Dict[str, Any], meta: Dict[str, Any]) -> Optional[bool]:
    """comparable flag. Recomputed from kit_integrity: library versions never count (kit v1.1)."""
    record = summary.get("kit_integrity") or meta.get("kit_integrity")
    if record:
        try:
            from kit_integrity import comparable  # same scripts/ folder
            return comparable(record)
        except ImportError:
            pass
    return summary.get("comparable", meta.get("comparable"))


def flatten(summary: Dict[str, Any], run_dir: Path) -> Dict[str, Any]:
    """One leaderboard row from a score.py summary.json (score_v2; older summaries degrade to blanks)."""
    meta = summary.get("meta") or {}
    adapter = meta.get("adapter_metadata") or {}
    ov = summary.get("overall_main_AH_equal_weight") or {}
    by_len = summary.get("overall_by_payload_length") or ov.get("by_payload_length") or {}
    fid = summary.get("fidelity_overall") or (summary.get("fidelity") or {}).get("overall") or {}
    cats = summary.get("by_category") or {}
    psnr = _num(fid.get("psnr"))
    warn = summary.get("quality_warning")
    if warn is None and psnr is not None:
        warn = psnr < PSNR_WARN_DB
    row = {
        "tag": summary.get("tag") or meta.get("tag") or run_dir.name,
        "model": summary.get("model") or adapter.get("model") or summary.get("tag") or run_dir.name,
        "val_set": summary.get("val_set") or meta.get("val_set") or "unknown",
        "mode": summary.get("mode") or meta.get("mode") or "unknown",
        "payloads": "/".join(str(x) for x in (meta.get("payload_lengths") or (0, 64, 256))),
        "n_images": summary.get("n_images", meta.get("n_images")),
        "n_settings": summary.get("n_settings_evaluated", meta.get("n_settings")),
        "psnr": psnr,
        "ssim": _num(fid.get("ssim")),
        "lpips": _num(fid.get("lpips")),
        "r_lpips": _num(fid.get("r_lpips")),
        "quality_flag": "" if warn is None else ("PSNR<40" if warn else "OK"),
        # Team kit integrity: "no" = protected files or run options differ (see summary.json). Versions: warning only.
        # Empty = not checked (no kit_manifest.json, e.g. runs from the internal bench).
        "comparable": {True: "yes", False: "no"}.get(_comparable(summary, meta), ""),
        "timestamp_utc": summary.get("timestamp_utc") or meta.get("timestamp_utc") or "",
    }
    for k in ("tpr_at_1pct_fpr", "fpr", "tpr_setting_tau", "auc_roc", "brier",
              "ber_detected", "bit_acc_detected", "ber_all", "exact_64_recovery", "exact_256_recovery"):
        row[k] = _num(ov.get(k))
    levels = summary.get("by_level") or {}
    for level, col in LEVEL_COLUMNS:
        row[col] = _num((levels.get(level) or {}).get("tpr_at_1pct_fpr"))
    for pl, col in ((0, "tpr_0bit"), (64, "tpr_64bit"), (256, "tpr_256bit")):
        row[col] = _num((by_len.get(str(pl)) or {}).get("tpr_at_1pct_fpr"))
    for pl in (64, 256):
        row[f"ber_{pl}_det"] = _num((by_len.get(str(pl)) or {}).get("ber_detected", ov.get(f"ber_{pl}_detected")))
    for c in CATEGORIES:
        row[f"cat_{c}"] = _num((cats.get(c) or {}).get("tpr_at_1pct_fpr"))
    row["_run_dir"] = str(run_dir)
    return row


def sort_key(row: Dict[str, Any]) -> Tuple:
    def desc(v):
        return (0, -v) if v is not None else (1, 0.0)

    def asc(v):
        return (0, v) if v is not None else (1, 0.0)

    return (desc(row["tpr_at_1pct_fpr"]), asc(row["ber_detected"]), desc(row["auc_roc"]), row["tag"])


def group_order(key: Tuple[str, str, str]) -> Tuple:
    vs, mode, payloads = key
    vs_i = VAL_SET_ORDER.index(vs) if vs in VAL_SET_ORDER else len(VAL_SET_ORDER)
    mode_i = MODE_ORDER.index(mode) if mode in MODE_ORDER else len(MODE_ORDER)
    return (vs_i, vs, mode_i, mode, -len(payloads), payloads)


def load_rows(runs_dir: Path, modes: Optional[List[str]], val_sets: Optional[List[str]]) -> List[Dict[str, Any]]:
    rows = []
    for path in sorted(runs_dir.glob("*/summary.json")):
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"skip {path}: {exc}", file=sys.stderr)
            continue
        row = flatten(summary, path.parent)
        if modes and row["mode"] not in modes:
            continue
        if val_sets and row["val_set"] not in val_sets:
            continue
        rows.append(row)
    return rows


def rank_groups(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str, str], List[Dict[str, Any]]]:
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["val_set"], r["mode"], r["payloads"])].append(r)
    ranked = {}
    for key in sorted(groups, key=group_order):
        g = sorted(groups[key], key=sort_key)
        for i, r in enumerate(g, start=1):
            r["rank"] = i
        ranked[key] = g
    return ranked


def _cell(v: Optional[float], pct: bool, digits: int = 4) -> str:
    if v is None:
        return "-"
    return f"{v * 100:.2f}%" if pct else f"{v:.{digits}f}"


def _csv_value(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.6f}"
    return v


def write_csv(path: Path, ranked: Dict[Tuple[str, str, str], List[Dict[str, Any]]], bom: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig" if bom else "utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for rows in ranked.values():
            for r in rows:
                w.writerow({k: _csv_value(r.get(k)) for k in CSV_COLUMNS})


def _md_escape(text: Any) -> str:
    return str(text).replace("|", "\\|")


def write_md(path: Path, ranked: Dict[Tuple[str, str, str], List[Dict[str, Any]]], filters: str) -> None:
    n_runs = sum(len(v) for v in ranked.values())
    md = [
        "# NIST_eval_v1 Team Leaderboard",
        "",
        f"{n_runs} runs in {len(ranked)} groups{filters}. Each table ranks one (val_set, mode, payloads) group: "
        "TPR@1%FPR desc, then BER(det) asc, then AUC-ROC desc. ⚠️ marks mean PSNR < 40 dB (warning only). "
        "`⚠ NOT COMPARABLE` marks runs with modified protected kit files, non-standard "
        "run options or an incomplete submission (see `kit_integrity` in their summary.json). Library version differences are warnings only (kit v1.1).",
        "Rates are A–H equal-weight overall values from `score.py`. Flat CSV: `runs/leaderboard.csv`.",
    ]
    if not ranked:
        md += ["", "_No runs with summary.json found._"]
    for (vs, mode, payloads), rows in ranked.items():
        md += [
            "",
            f"## val_set `{vs}` · mode `{mode}` · payloads `{payloads}`",
            "",
            "| # | Tag | Model | PSNR | SSIM | LPIPS | R-LPIPS | TPR@1%FPR | FPR | AUC | Brier | BER(det) | BER(all) "
            "| 64b Exact | 256b Exact | TPR L1/L2/L3/ICIP | TPR 0/64/256 | Imgs | Date |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|",
        ]
        for r in rows:
            badge = " ⚠️" if r["quality_flag"] == "PSNR<40" else ""
            tag = _md_escape(r["tag"]) + (" ⚠ NOT COMPARABLE" if r["comparable"] == "no" else "")
            per_len = " / ".join(_cell(r[c], True) for c in ("tpr_0bit", "tpr_64bit", "tpr_256bit"))
            per_level = " / ".join(_cell(r[c], True) for _, c in LEVEL_COLUMNS)
            md.append(
                f"| {r['rank']} | {tag} | {_md_escape(r['model'])} | {_cell(r['psnr'], False, 2)}{badge} | "
                f"{_cell(r['ssim'], False)} | {_cell(r['lpips'], False)} | {_cell(r['r_lpips'], False)} | "
                f"**{_cell(r['tpr_at_1pct_fpr'], True)}** | {_cell(r['fpr'], True)} | {_cell(r['auc_roc'], False)} | "
                f"{_cell(r['brier'], False)} | {_cell(r['ber_detected'], True)} | {_cell(r['ber_all'], True)} | "
                f"{_cell(r['exact_64_recovery'], True)} | {_cell(r['exact_256_recovery'], True)} | "
                f"{per_level} | {per_len} | {r['n_images'] if r['n_images'] is not None else '-'} | {(r['timestamp_utc'] or '-')[:10]} |"
            )
        sizes = {(r["n_images"], r["n_settings"]) for r in rows}
        if len(sizes) > 1:
            md.append("")
            md.append(f"> Note: runs in this group used different (images, settings): {sorted(sizes, key=str)}. "
                      "Compare those rows with care.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench_root", type=Path, default=BENCH_ROOT)
    ap.add_argument("--runs_dir", type=Path, default=None, help="default: <bench_root>/runs")
    ap.add_argument("--mode", nargs="+", default=None, help="keep only these modes (all main custom)")
    ap.add_argument("--val_set", nargs="+", default=None, help="keep only these val sets (nist_bench custom ...)")
    ap.add_argument("--out_csv", type=Path, default=None, help="default: <runs_dir>/leaderboard.csv")
    ap.add_argument("--out_md", type=Path, default=None, help="default: <runs_dir>/leaderboard.md")
    ap.add_argument("--bom", action="store_true", help="write the CSV as UTF-8 with BOM (Excel)")
    args = ap.parse_args(argv)

    runs_dir = (args.runs_dir or args.bench_root / "runs").resolve()
    rows = load_rows(runs_dir, args.mode, args.val_set)
    ranked = rank_groups(rows)
    filters = ""
    if args.mode or args.val_set:
        filters = f" (filter: mode={args.mode or 'any'}, val_set={args.val_set or 'any'})"
    out_csv = args.out_csv or runs_dir / "leaderboard.csv"
    out_md = args.out_md or runs_dir / "leaderboard.md"
    write_csv(out_csv, ranked, args.bom)
    write_md(out_md, ranked, filters)
    print(f"{len(rows)} runs, {len(ranked)} groups -> {out_csv}, {out_md}")
    for (vs, mode, payloads), g in ranked.items():
        top = g[0]
        print(f"  [{vs}/{mode}/{payloads}] #1 {top['tag']} TPR@1%FPR={_cell(top['tpr_at_1pct_fpr'], True)} ({len(g)} runs)")


if __name__ == "__main__":
    main()
