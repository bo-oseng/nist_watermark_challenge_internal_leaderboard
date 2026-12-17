"""Standalone NIST GenAI 2026 Phase 1 / NIST_eval_v1 scorer (EvalPlan v1 §6 + Appendix A + ATTACK_SPEC §4).

Usage:
    python score.py <run_dir> [<run_dir> ...]

Reads:
    <run_dir>/outputs/results_all_attacks.csv.gz   (raw per-setting detection & extraction predictions)
    <run_dir>/fidelity.json                        (optional: PSNR, SSIM, LPIPS, R-LPIPS per topic)
    <run_dir>/meta.json                            (optional: tag, mode, val_set, adapter_metadata, ...)

Writes:
    <run_dir>/summary.json
    <run_dir>/per_setting.csv
    <run_dir>/report.md

Metric definitions (ATTACK_SPEC §4):
    global tau      99th percentile (numpy linear) of ALL negative scores in groups clean+main, pooled over
                    payload lengths 0/64/256. detected <=> score > tau.
    TPR@1%FPR       per setting, share of positives with score > tau.
    FPR             per setting, share of negatives (same attack on the original) with score > tau.
    TPR(setting τ)  per setting, TPR at that setting's own negative 99th percentile.
    AUC-ROC         per setting, positives vs negatives (ties count 1/2, equals sklearn roc_auc_score).
    Brier           per setting, mean (score - label)^2 over positives and negatives.
    BER(det)        64/256-bit positives with score > tau only; bit-pooled (errors / bits).
                    None when the setting detected nothing; such settings drop out of means and are counted
                    in n_settings_no_detection.
    BER(all)        all 64/256-bit positives regardless of detection.
    exact recovery  share of 64-bit (256-bit) positives whose payload is fully correct, detection ignored.
Aggregation: setting -> attack (mean over levels) -> category (mean over attacks) -> overall = mean of the
A-H categories (group "main" only). by_level averages settings directly. Every aggregate also carries a
by_payload_length breakdown (0, 64, 256) built the same way. Diag (S) and ext (X) never enter the overall.
"""
import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

SCORE_VERSION = "score_v2"
CATEGORIES = ["A", "B", "C", "D", "E", "F", "G", "H"]
CAT_NAMES = {
    "A": "압축·재인코딩",
    "B": "리사이즈·리샘플링",
    "C": "기하(크롭·회전·패딩)",
    "D": "광도(밝기·대비·색상)",
    "E": "노이즈·필터",
    "F": "SNS 이미지 필터",
    "G": "포맷·색공간·재저장",
    "H": "다단계 파이프라인",
}
PAYLOAD_LENGTHS = (0, 64, 256)
LEVELS = ("clean", "L1", "L2", "L3", "ICIP", "diag", "ext")
PSNR_WARN_DB = 40.0
FIDELITY_SPLITS = ("overall", "Camera_Capture", "Synthetic", "len_0", "len_64", "len_256")

DET_KEYS = ("tpr_at_1pct_fpr", "fpr", "tpr_setting_tau", "auc_roc", "brier")
PAY_KEYS = ("ber_detected", "bit_acc_detected", "ber_all", "bit_acc_all")
# Keys averaged (None ignored) when aggregating settings -> attack -> category -> overall.
MEAN_KEYS = DET_KEYS + PAY_KEYS + (
    "ber_64_detected", "ber_256_detected", "ber_64_all", "ber_256_all",
    "exact_64_recovery", "exact_256_recovery", "tpr_len0", "tpr_len64", "tpr_len256",
)
PL_MEAN_KEYS = {0: DET_KEYS, 64: DET_KEYS + PAY_KEYS + ("exact_recovery",), 256: DET_KEYS + PAY_KEYS + ("exact_recovery",)}
# Keys summed when aggregating.
SUM_KEYS = ("n_settings", "n_detected_settings", "n_settings_no_detection", "n_pos", "n_neg", "n_detected")


# --------------------------------------------------------------------------------------------------
# primitives
# --------------------------------------------------------------------------------------------------
def _mean_or_none(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    return float(np.mean(clean)) if clean else None


def _bit_errors(gt: str, pred: str) -> tuple:
    """(bit errors, payload length). A length mismatch counts missing/extra bits as errors, capped at len(gt)."""
    n = len(gt)
    if n == 0:
        return 0, 0
    g = np.frombuffer(gt.encode("ascii"), dtype=np.uint8)
    p = np.frombuffer(pred.encode("ascii"), dtype=np.uint8)
    m = min(n, p.size)
    errs = int(np.count_nonzero(g[:m] != p[:m])) + abs(n - p.size)
    return min(errs, n), n


def _auc(pos: np.ndarray, neg: np.ndarray) -> Optional[float]:
    """Mann-Whitney AUC with average ranks for ties (identical to sklearn.metrics.roc_auc_score)."""
    if pos.size == 0 or neg.size == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    _, inv, counts = np.unique(allv[order], return_inverse=True, return_counts=True)
    upper = np.cumsum(counts)
    avg_rank = (upper - counts + 1 + upper) / 2.0  # 1-based average rank of each tie block
    ranks = np.empty(allv.size, dtype=np.float64)
    ranks[order] = avg_rank[inv]
    u = ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2.0
    return float(u / (pos.size * neg.size))


def _quantile99(x: np.ndarray) -> Optional[float]:
    return float(np.quantile(x, 0.99)) if x.size else None


def _detection_metrics(ps: np.ndarray, ns: np.ndarray, tau: float) -> Dict[str, Any]:
    s_tau = _quantile99(ns)
    if ps.size + ns.size:
        y = np.concatenate([np.ones(ps.size), np.zeros(ns.size)])
        brier = float(np.mean((np.concatenate([ps, ns]) - y) ** 2))
    else:
        brier = None
    return {
        "n_pos": int(ps.size),
        "n_neg": int(ns.size),
        "tpr_at_1pct_fpr": float(np.mean(ps > tau)) if ps.size else None,
        "fpr": float(np.mean(ns > tau)) if ns.size else None,
        "setting_tau": s_tau,
        "tpr_setting_tau": float(np.mean(ps > s_tau)) if (ps.size and s_tau is not None) else None,
        "auc_roc": _auc(ps, ns),
        "brier": brier,
    }


def _payload_metrics(det: np.ndarray, errs: np.ndarray, nbits: np.ndarray, tau: float) -> Dict[str, Any]:
    """BER/bit accuracy over detected and all multi-bit positives, bit-pooled."""
    if det.size == 0:
        return {"n_detected": 0, "ber_detected": None, "bit_acc_detected": None,
                "ber_all": None, "bit_acc_all": None, "exact_recovery": None}
    mask = det > tau
    det_bits = int(nbits[mask].sum())
    all_bits = int(nbits.sum())
    ber_det = float(errs[mask].sum() / det_bits) if det_bits else None
    ber_all = float(errs.sum() / all_bits) if all_bits else None
    return {
        "n_detected": int(mask.sum()),
        "ber_detected": ber_det,
        "bit_acc_detected": None if ber_det is None else 1.0 - ber_det,
        "ber_all": ber_all,
        "bit_acc_all": None if ber_all is None else 1.0 - ber_all,
        "exact_recovery": float(np.mean(errs == 0)),
    }


def _detection_flags(n_multibit_pos: int, n_detected: int) -> Dict[str, int]:
    has = n_multibit_pos > 0
    return {"n_detected_settings": int(has and n_detected > 0), "n_settings_no_detection": int(has and n_detected == 0)}


# --------------------------------------------------------------------------------------------------
# per-setting scoring
# --------------------------------------------------------------------------------------------------
class _SettingRows:
    __slots__ = ("pos_det", "pos_len", "pos_err", "pos_bits", "neg_det", "neg_len")

    def __init__(self) -> None:
        self.pos_det: List[float] = []
        self.pos_len: List[int] = []
        self.pos_err: List[int] = []
        self.pos_bits: List[int] = []
        self.neg_det: List[float] = []
        self.neg_len: List[int] = []


def _score_setting(rows: _SettingRows, tau: float) -> Dict[str, Any]:
    pd_, pl_ = np.asarray(rows.pos_det, dtype=np.float64), np.asarray(rows.pos_len, dtype=np.int64)
    pe_, pb_ = np.asarray(rows.pos_err, dtype=np.int64), np.asarray(rows.pos_bits, dtype=np.int64)
    nd_, nl_ = np.asarray(rows.neg_det, dtype=np.float64), np.asarray(rows.neg_len, dtype=np.int64)

    out: Dict[str, Any] = {"n_settings": 1, **_detection_metrics(pd_, nd_, tau)}
    multi = pl_ > 0
    pay = _payload_metrics(pd_[multi], pe_[multi], pb_[multi], tau)
    out.update({k: pay[k] for k in ("n_detected",) + PAY_KEYS})
    out.update(_detection_flags(int(multi.sum()), pay["n_detected"]))

    by_len: Dict[str, Dict[str, Any]] = {}
    for pl in PAYLOAD_LENGTHS:
        pm, nm = pl_ == pl, nl_ == pl
        if not pm.any() and not nm.any():
            continue
        entry: Dict[str, Any] = {"n_settings": 1, **_detection_metrics(pd_[pm], nd_[nm], tau)}
        if pl > 0:
            p = _payload_metrics(pd_[pm], pe_[pm], pb_[pm], tau)
            entry.update(p)
            entry.update(_detection_flags(int(pm.sum()), p["n_detected"]))
        by_len[str(pl)] = entry
    out["by_payload_length"] = by_len

    for pl in (64, 256):
        e = by_len.get(str(pl), {})
        out[f"ber_{pl}_detected"] = e.get("ber_detected")
        out[f"ber_{pl}_all"] = e.get("ber_all")
        out[f"exact_{pl}_recovery"] = e.get("exact_recovery")
        out[f"n_detected_{pl}"] = e.get("n_detected")
    for pl in PAYLOAD_LENGTHS:
        e = by_len.get(str(pl), {})
        out[f"tpr_len{pl}"] = e.get("tpr_at_1pct_fpr")
        out[f"fpr_len{pl}"] = e.get("fpr")
    return out


# --------------------------------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------------------------------
def _aggregate(children: List[Dict[str, Any]], mean_keys: Sequence[str] = MEAN_KEYS, nested: bool = True) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in SUM_KEYS:
        if any(k in c for c in children):
            out[k] = int(sum(int(c.get(k) or 0) for c in children))
    for k in mean_keys:
        out[k] = _mean_or_none([c.get(k) for c in children])
    if nested:
        by_len = {}
        for pl in PAYLOAD_LENGTHS:
            sub = [c["by_payload_length"][str(pl)] for c in children if str(pl) in c.get("by_payload_length", {})]
            if sub:
                by_len[str(pl)] = _aggregate(sub, PL_MEAN_KEYS[pl], nested=False)
        out["by_payload_length"] = by_len
    return out


# --------------------------------------------------------------------------------------------------
# fidelity / meta helpers
# --------------------------------------------------------------------------------------------------
def _quality_check(fidelity: Dict[str, Any]) -> Dict[str, Any]:
    fsum = fidelity.get("summary", {}) if isinstance(fidelity, dict) else {}
    psnr = (fsum.get("overall") or {}).get("psnr")
    if psnr is None:
        return {"quality_warning": None, "quality_message": "fidelity.json missing: PSNR not checked",
                "psnr_warn_threshold_db": PSNR_WARN_DB, "quality_splits_below_threshold": [],
                "n_topics_psnr_below_threshold": None, "n_topics_fidelity": None}
    splits = [s for s in FIDELITY_SPLITS if (fsum.get(s) or {}).get("psnr") is not None and fsum[s]["psnr"] < PSNR_WARN_DB]
    per_topic = fidelity.get("per_topic") or []
    n_below = sum(1 for r in per_topic if r.get("psnr") is not None and r["psnr"] < PSNR_WARN_DB)
    warn = bool(psnr < PSNR_WARN_DB)
    if warn:
        msg = f"Mean PSNR {psnr:.2f} dB < {PSNR_WARN_DB:.0f} dB: quality warning (not disqualifying)."
    else:
        msg = f"Mean PSNR {psnr:.2f} dB >= {PSNR_WARN_DB:.0f} dB."
    if per_topic:
        msg += f" {n_below}/{len(per_topic)} topics below {PSNR_WARN_DB:.0f} dB."
    if splits and splits != ["overall"]:
        msg += " Splits below: " + ", ".join(s for s in splits if s != "overall") + "."
    return {"quality_warning": warn, "quality_message": msg, "psnr_warn_threshold_db": PSNR_WARN_DB,
            "quality_splits_below_threshold": splits, "n_topics_psnr_below_threshold": n_below if per_topic else None,
            "n_topics_fidelity": len(per_topic) if per_topic else None}


def _fmt(v: Optional[float], pct: bool = False, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if pct:
        return f"{v * 100:.2f}%"
    return f"{v:.{digits}f}"


def _integrity_warnings(run_meta: Dict[str, Any]) -> List[str]:
    """Warning texts for summary.json: debug subset (--limit_imgs) + every kit integrity warning (kit v1.1)."""
    out: List[str] = []
    if run_meta.get("limit_imgs"):
        out.append(f"--limit_imgs {run_meta['limit_imgs']}: debug subset of the images; scores are NOT COMPARABLE "
                   "(with very few images many numbers look odd, e.g. equal TPRs across groups)")
    ki = run_meta.get("kit_integrity")
    if ki:
        try:
            from kit_integrity import warning_texts  # same scripts/ folder
            texts = warning_texts(ki)
        except ImportError:
            texts = list(ki.get("warnings") or [])
        # --limit_imgs is already explained above.
        out += [t for t in texts if not (run_meta.get("limit_imgs") and "--limit_imgs" in t)]
    return out


def _comparable(run_meta: Dict[str, Any]) -> Optional[bool]:
    """comparable flag; recomputed from kit_integrity so that version differences never count (kit v1.1)."""
    ki = run_meta.get("kit_integrity")
    if ki:
        try:
            from kit_integrity import comparable
            return comparable(ki)
        except ImportError:
            pass
    return run_meta.get("comparable")


def _image_coverage(run_dir: Path, topics: set, run_meta: Dict[str, Any]) -> tuple:
    """(coverage dict or None, incomplete-submission message or None). Kit v1.2: fewer images than the full val
    set, evaluated without --limit_imgs, makes the run NOT comparable."""
    try:
        from kit_integrity import debug_subset, image_coverage  # same scripts/ folder
    except ImportError:
        return None, None
    coverage = image_coverage(run_dir / "inputs" / "instructions.xml", topics)
    if not coverage or coverage["complete"] or debug_subset(run_meta.get("kit_integrity"), run_meta.get("limit_imgs")):
        return coverage, None
    return coverage, coverage["message"]


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _score_value(raw: str, field: str, line: int, skey: str) -> float:
    try:
        v = float(raw)
    except ValueError as exc:
        raise ValueError(f"line {line} ({skey}): {field} is not a number: {raw!r}") from exc
    if not math.isfinite(v) or not 0.0 <= v <= 1.0:
        raise ValueError(f"line {line} ({skey}): {field} must be finite in [0, 1], got {raw!r}")
    return v


# --------------------------------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------------------------------
def score_run(run_dir: Path) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    raw_path = run_dir / "outputs" / "results_all_attacks.csv.gz"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing {raw_path}")

    rows_by_setting: Dict[str, _SettingRows] = defaultdict(_SettingRows)
    setting_meta: Dict[str, Dict[str, str]] = {}
    neg_clean_main: List[float] = []
    neg_all: List[float] = []
    pos_imgs, pos_topics = set(), set()

    with gzip.open(raw_path, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for line, row in enumerate(reader, start=2):
            skey = row["setting_key"]
            grp = row["group"]
            if skey not in setting_meta:
                setting_meta[skey] = {
                    "setting_key": skey,
                    "group": grp,
                    "cat": row["cat"],
                    "attack_id": row["attack_id"],
                    "attack_name": row.get("attack_name", ""),
                    "level": row["level"],
                    "desc": row.get("desc", ""),
                }
            det = _score_value(row["Watermark Detection Score"], "Watermark Detection Score", line, skey)
            pl = int(row["payload_length"])
            if pl not in PAYLOAD_LENGTHS:
                raise ValueError(f"line {line} ({skey}): unsupported payload_length {pl}")
            if row["Payload Extraction Score"] != "":
                _score_value(row["Payload Extraction Score"], "Payload Extraction Score", line, skey)
            rec = rows_by_setting[skey]
            if int(row["is_watermarked"]) == 1:
                errs, nbits = _bit_errors(row["gt_payload"], row["Extracted Payload"]) if pl > 0 else (0, 0)
                rec.pos_det.append(det)
                rec.pos_len.append(pl)
                rec.pos_err.append(errs)
                rec.pos_bits.append(nbits)
                pos_imgs.add(row["img_idx"])
                pos_topics.add(row["topic_id"])
            else:
                rec.neg_det.append(det)
                rec.neg_len.append(pl)
                neg_all.append(det)
                if grp in ("clean", "main"):
                    neg_clean_main.append(det)

    if neg_clean_main:
        tau_source, neg_arr = "clean+main negatives", np.asarray(neg_clean_main, dtype=np.float64)
    elif neg_all:
        tau_source, neg_arr = "all negatives (no clean/main settings in this run)", np.asarray(neg_all, dtype=np.float64)
    else:
        raise ValueError("No negative samples found: cannot set the detection threshold")
    global_tau = float(np.quantile(neg_arr, 0.99))
    global_emp_fpr = float(np.mean(neg_arr > global_tau))

    per_setting: Dict[str, Dict[str, Any]] = {
        skey: {**meta, **_score_setting(rows_by_setting[skey], global_tau)} for skey, meta in setting_meta.items()
    }

    # Hierarchical aggregation on group == "main": setting -> attack -> category (A..H) -> overall
    attacks_by_cat: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    unknown_cats = sorted({d["cat"] for d in per_setting.values() if d["group"] == "main" and d["cat"] not in CATEGORIES})
    for d in per_setting.values():
        if d["group"] == "main" and d["cat"] in CATEGORIES:
            attacks_by_cat[d["cat"]][d["attack_id"]].append(d)

    per_attack: Dict[str, Dict[str, Any]] = {}
    per_category: Dict[str, Dict[str, Any]] = {}
    for cat in CATEGORIES:
        if cat not in attacks_by_cat:
            continue
        atk_aggs = []
        for aid, slist in sorted(attacks_by_cat[cat].items()):
            a = _aggregate(slist)
            per_attack[aid] = {"cat": cat, "attack_id": aid, "attack_name": slist[0]["attack_name"],
                               "levels": sorted({s["level"] for s in slist}), **a}
            atk_aggs.append(a)
        per_category[cat] = {"cat": cat, "name": CAT_NAMES.get(cat, cat), "n_attacks": len(atk_aggs), **_aggregate(atk_aggs)}

    cat_aggs = [per_category[c] for c in CATEGORIES if c in per_category]
    overall_main = {"n_categories": len(cat_aggs), "n_attacks": len(per_attack), **_aggregate(cat_aggs)} if cat_aggs else {}
    missing_cats = [c for c in CATEGORIES if c not in per_category]

    by_level: Dict[str, Dict[str, Any]] = {}
    for lv_name, pred in [
        ("clean", lambda d: d["group"] == "clean"),
        ("L1", lambda d: d["group"] == "main" and d["level"] == "L1"),
        ("L2", lambda d: d["group"] == "main" and d["level"] == "L2"),
        ("L3", lambda d: d["group"] == "main" and d["level"] == "L3"),
        ("ICIP", lambda d: d["group"] == "main" and d["level"] == "ICIP"),
        ("diag", lambda d: d["group"] == "diag"),
        ("ext", lambda d: d["group"] == "ext"),
    ]:
        sub = [d for d in per_setting.values() if pred(d)]
        if sub:
            by_level[lv_name] = _aggregate(sub)

    fidelity = _read_json(run_dir / "fidelity.json")
    run_meta = _read_json(run_dir / "meta.json")
    adapter_meta = run_meta.get("adapter_metadata") or {}
    quality = _quality_check(fidelity)
    fid_overall = (fidelity.get("summary", {}) or {}).get("overall") or {}

    warnings: List[str] = []
    if tau_source != "clean+main negatives":
        warnings.append(f"global tau from {tau_source}")
    if missing_cats and cat_aggs:
        warnings.append(f"overall averages {len(cat_aggs)} categories; missing {missing_cats}")
    if unknown_cats:
        warnings.append(f"main settings with unknown categories ignored: {unknown_cats}")
    if run_meta.get("n_settings") is not None and int(run_meta["n_settings"]) != len(per_setting):
        warnings.append(f"meta.json n_settings={run_meta['n_settings']} but {len(per_setting)} settings in results")
    # Kit v1.2: incomplete submission (fewer images than the full set, no --limit_imgs) -> NOT comparable.
    coverage, incomplete = _image_coverage(run_dir, pos_topics, run_meta)
    integrity_record = run_meta.get("kit_integrity")
    if incomplete and integrity_record:
        from kit_integrity import mark_incomplete

        integrity_record = mark_incomplete(integrity_record, incomplete)
    scored_meta = {**run_meta, "kit_integrity": integrity_record}
    warnings += _integrity_warnings(scored_meta)
    if incomplete and not integrity_record:
        warnings.append(f"{incomplete} (NOT COMPARABLE)")

    summary = {
        "score_version": SCORE_VERSION,
        "spec_version": run_meta.get("spec_version", "NIST_eval_v1"),
        "run_dir": str(run_dir),
        "tag": run_meta.get("tag", run_dir.name),
        "mode": run_meta.get("mode", "unknown"),
        "val_set": run_meta.get("val_set", "unknown"),
        "model": adapter_meta.get("model"),
        "team": adapter_meta.get("teamName"),
        "n_images": len(pos_imgs),
        "n_topics": len(pos_topics),
        "n_settings_evaluated": len(per_setting),
        "n_main_settings": sum(1 for d in per_setting.values() if d["group"] == "main"),
        "is_full_topics": run_meta.get("is_full_topics"),
        "timestamp_utc": run_meta.get("timestamp_utc"),
        # Team kit integrity (scripts/kit_integrity.py). Copied from meta.json; scoring does not use it.
        "comparable": False if incomplete else _comparable(scored_meta),
        "kit_integrity": integrity_record,
        "image_coverage": coverage,
        "global_threshold_tau": global_tau,
        "tau_source": tau_source,
        "global_neg_count_clean_main": len(neg_clean_main),
        "global_neg_count_used": int(neg_arr.size),
        "global_empirical_fpr_clean_main": global_emp_fpr,
        "fidelity_overall": {k: fid_overall.get(k) for k in ("psnr", "ssim", "lpips", "r_lpips")},
        **quality,
        "warnings": warnings,
        "fidelity": fidelity.get("summary", fidelity) if fidelity else {},
        "overall_main_AH_equal_weight": overall_main,
        "overall_by_payload_length": overall_main.get("by_payload_length", {}),
        "by_level": by_level,
        "by_category": per_category,
        "by_attack": per_attack,
        "meta": run_meta,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_cols = [
        "setting_key", "group", "cat", "attack_id", "attack_name", "level", "desc",
        "n_pos", "n_neg", "n_detected", "tpr_at_1pct_fpr", "fpr", "setting_tau", "tpr_setting_tau",
        "auc_roc", "brier", "ber_detected", "bit_acc_detected", "ber_all", "bit_acc_all",
        "ber_64_detected", "ber_256_detected", "ber_64_all", "ber_256_all",
        "exact_64_recovery", "exact_256_recovery",
        "tpr_len0", "tpr_len64", "tpr_len256", "fpr_len0", "fpr_len64", "fpr_len256",
        "n_detected_64", "n_detected_256",
    ]
    with (run_dir / "per_setting.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_cols)
        w.writeheader()
        for skey in setting_meta:
            w.writerow({k: per_setting[skey].get(k) for k in csv_cols})

    (run_dir / "report.md").write_text(_report(run_dir, summary, per_setting), encoding="utf-8")
    ov = overall_main
    print(f"SCORED {summary['tag']} [{summary['val_set']}/{summary['mode']}]: "
          f"TPR@1%FPR={_fmt(ov.get('tpr_at_1pct_fpr'), True)}, AUC={_fmt(ov.get('auc_roc'))}, "
          f"Brier={_fmt(ov.get('brier'))}, BER(det)={_fmt(ov.get('ber_detected'), True)}, "
          f"64bExact={_fmt(ov.get('exact_64_recovery'), True)}, PSNR={_fmt(fid_overall.get('psnr'), False, 2)}"
          f"{' [PSNR<40dB WARNING]' if quality['quality_warning'] else ''}")
    return summary


def _report(run_dir: Path, s: Dict[str, Any], per_setting: Dict[str, Dict[str, Any]]) -> str:
    ov = s["overall_main_AH_equal_weight"]
    md = [
        f"# NIST_eval_v1 Report — `{s['tag']}`",
        "",
        f"- **Val set / mode**: `{s['val_set']}` / `{s['mode']}` "
        f"({s['n_images']} images, {s['n_topics']} topics, {s['n_settings_evaluated']} settings, "
        f"full topics: {s['is_full_topics']})",
        f"- **Model**: {s['model'] or '-'} (team {s['team'] or '-'}), spec `{s['spec_version']}`, scorer `{s['score_version']}`",
        f"- **Global τ** (99th pct of {s['tau_source']}, N={s['global_neg_count_used']}): "
        f"`{s['global_threshold_tau']:.6f}` (empirical FPR `{s['global_empirical_fpr_clean_main'] * 100:.3f}%`)",
        f"- **Quality**: {'⚠️ ' if s['quality_warning'] else ''}{s['quality_message']}",
    ]
    if s.get("comparable") is False:
        ki = s.get("kit_integrity") or {}
        why = [f"modified: {', '.join(ki.get('modified_files') or [])}" if ki.get("modified_files") else "",
               f"options: {', '.join(ki.get('nonstandard_options') or [])}" if ki.get("nonstandard_options") else "",
               "kit check failed" if ki.get("error") or ki.get("errors") else ""]
        cov = s.get("image_coverage") or {}
        if ki.get("incomplete_submission") or (cov.get("message") and cov.get("complete") is False):
            why.append(ki.get("incomplete_submission") or cov["message"])
        md.append(f"- **⚠ NOT COMPARABLE** (kit integrity): {'; '.join(w for w in why if w)}")
    if s["mode"] not in ("main", "all", "unknown"):
        md.append(f"- **Note**: `{s['mode']}` scores use a subset of settings/images; compare only with the same mode.")
    for wmsg in s["warnings"]:
        md.append(f"- **Warning**: {wmsg}")
    md += [
        "",
        "## 1. Perceptual Fidelity (Watermarked vs Original)",
        "| Split | N | PSNR (dB) | SSIM | LPIPS (alex) | R-LPIPS (linf) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sp_key in FIDELITY_SPLITS:
        f = (s["fidelity"] or {}).get(sp_key)
        if f:
            flag = " ⚠️" if f.get("psnr") is not None and f["psnr"] < PSNR_WARN_DB else ""
            md.append(f"| {sp_key} | {f.get('n', '-')} | {_fmt(f.get('psnr'), False, 2)}{flag} | {_fmt(f.get('ssim'))} | "
                      f"{_fmt(f.get('lpips'))} | {_fmt(f.get('r_lpips'))} |")

    head = ("| Group | #Settings | TPR@1%FPR | FPR | TPR(set τ) | AUC-ROC | Brier | BER(det) | BitAcc(det) | "
            "BER(all) | 64b Exact | 256b Exact | no-det settings |")
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"

    def row(name: str, d: Dict[str, Any], bold: bool = False) -> str:
        tpr = _fmt(d.get("tpr_at_1pct_fpr"), True)
        return (f"| {name} | {d.get('n_settings', '-')} | {f'**{tpr}**' if bold else tpr} | {_fmt(d.get('fpr'), True)} | "
                f"{_fmt(d.get('tpr_setting_tau'), True)} | {_fmt(d.get('auc_roc'))} | {_fmt(d.get('brier'))} | "
                f"{_fmt(d.get('ber_detected'), True)} | {_fmt(d.get('bit_acc_detected'), True)} | "
                f"{_fmt(d.get('ber_all'), True)} | {_fmt(d.get('exact_64_recovery'), True)} | "
                f"{_fmt(d.get('exact_256_recovery'), True)} | {d.get('n_settings_no_detection', '-')} |")

    md += ["", "## 2. Overall & By-Level Summary", head, sep]
    if ov:
        md.append(row("**Main Overall (A–H eq)**", ov, bold=True))
    for lv_name in LEVELS:
        if lv_name in s["by_level"]:
            md.append(row(lv_name, s["by_level"][lv_name]))

    md += [
        "",
        "## 3. By Payload Length (Main Overall, A–H equal weight)",
        "| Payload | TPR@1%FPR | FPR | TPR(set τ) | AUC-ROC | Brier | BER(det) | BitAcc(det) | BER(all) | Exact | detected / pos | no-det settings |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pl in PAYLOAD_LENGTHS:
        d = s["overall_by_payload_length"].get(str(pl))
        if not d:
            continue
        det_pos = f"{d.get('n_detected')}/{d.get('n_pos')}" if pl else "-"
        md.append(f"| {pl}-bit | {_fmt(d.get('tpr_at_1pct_fpr'), True)} | {_fmt(d.get('fpr'), True)} | "
                  f"{_fmt(d.get('tpr_setting_tau'), True)} | {_fmt(d.get('auc_roc'))} | {_fmt(d.get('brier'))} | "
                  f"{_fmt(d.get('ber_detected'), True)} | {_fmt(d.get('bit_acc_detected'), True)} | "
                  f"{_fmt(d.get('ber_all'), True)} | {_fmt(d.get('exact_recovery'), True)} | {det_pos} | "
                  f"{d.get('n_settings_no_detection', '-') if pl else '-'} |")

    md += [
        "",
        "## 4. By Category (A–H, Main Only)",
        "| Cat | Name | #Attacks | #Settings | TPR@1%FPR | FPR | TPR(set τ) | AUC-ROC | Brier | BER(det) | 64b Exact | TPR 0/64/256 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for cat in CATEGORIES:
        d = s["by_category"].get(cat)
        if d:
            per_len = " / ".join(_fmt(d.get(f"tpr_len{pl}"), True) for pl in PAYLOAD_LENGTHS)
            md.append(f"| {cat} | {d['name']} | {d['n_attacks']} | {d.get('n_settings')} | {_fmt(d['tpr_at_1pct_fpr'], True)} | "
                      f"{_fmt(d['fpr'], True)} | {_fmt(d['tpr_setting_tau'], True)} | {_fmt(d['auc_roc'])} | "
                      f"{_fmt(d['brier'])} | {_fmt(d['ber_detected'], True)} | {_fmt(d['exact_64_recovery'], True)} | {per_len} |")

    md += [
        "",
        "## 5. By Attack (Main Only, mean over levels)",
        "| Attack | Cat | Name | Levels | TPR@1%FPR | FPR | AUC-ROC | BER(det) | 64b Exact |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for aid, d in s["by_attack"].items():
        md.append(f"| {aid} | {d['cat']} | {d['attack_name']} | {','.join(d['levels'])} | {_fmt(d['tpr_at_1pct_fpr'], True)} | "
                  f"{_fmt(d['fpr'], True)} | {_fmt(d['auc_roc'])} | {_fmt(d['ber_detected'], True)} | "
                  f"{_fmt(d['exact_64_recovery'], True)} |")

    md += [
        "",
        "Detected = score > global τ. BER(det) pools bits of detected 64/256-bit topics; settings with no detection "
        "are left out of BER(det) means and counted in `no-det settings`. Overall = mean of A–H category means "
        "(category = mean of attacks, attack = mean of levels). Diag/ext settings are reported separately.",
    ]
    return "\n".join(md) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Re-score NIST_eval_v1 run directories.")
    parser.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    for rd in args.run_dirs:
        score_run(rd.resolve())


if __name__ == "__main__":
    main()
