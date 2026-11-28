"""洗窗班备水安排互换试改工具（试改不入台账）。

用途：查哪些读数若被抄偏（整升、不超出各日误差上限），会让同一组改动把
指定的待预测日 ``--flip-up`` 转为“需协调”、同时把 ``--flip-down`` 转为
“常规备水”。配法按“先比改动天数、再比改动总升数”取最省，并给出可核对
的最省证明；找到配法仅供班组核对，本工具不修改台账与数据库。

方法：七日点预测对实测读数是线性映射（ Holt–Winters 更新全程线性，工具会
随机抽查验证），据此建立两阶段混合整数规划（HiGHS，带最优性/不可行证明）；
阶段一求最少改动天数，阶段二在该天数下求最少总升数。最终配法再用完整的
重拟合与滚动回测（``src.domain.project.analyze``）复核后才写入报告。

用法（在 backend 目录下）::

    python -m scripts.swap_probe --csv 台账.csv \
        --flip-up 2026-11-19 --flip-down 2026-11-20 --error-limit 100 \
        [--error-limits 逐日上限.csv] [--settings '{"alpha": 0.35}'] \
        [--out-dir swap_probe_out] [--resume] [--time-limit 300]

逐日上限 CSV 表头为 ``date,liters``，覆盖 --error-limit 的统一值；只允许
引用已有实测的日期（待预测周没有读数可改）。

中断恢复：各阶段结果写入 ``<out-dir>/checkpoint.json``，中断后加 ``--resume``
接着算；求解阶段内部的中断只重算该阶段，已完成阶段不重算。

退出码：0 找到最省配法；4 已证明无解；3 求解超时未证明（可加大时限续算）；
2 中断；1 输入或校验错误。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import lil_matrix

from src.domain.project import analyze
from src.domain.records import normalize_rows
from src.domain.settings import DAYS_PER_WEEK, MAX_LITERS, SPEC, parse_settings
from src.domain.smoothing import HoltWinters
from src.utils.csv_files import read_rows

WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
ACTION_REGULAR = "常规备水"
ACTION_COORD = "需协调"

# 交班判定为 staging = ceil(round(forecast, 6))，需协调 <=> staging > limit。
# 抬升日需 forecast' > limit - 5e-7，压限日需 forecast' <= limit + 5e-7；
# 求解时分别收紧到 1e-4 / 4e-7 以内，最终由完整 analyze 复核兜底。
EPS_UP = 1e-4
EPS_DOWN = 4e-7
LINEARITY_SAMPLES = 256
LINEARITY_TOL = 1e-6
RANDOM_SEED = 26112595


def eprint(*args):
    print(*args, file=sys.stderr, flush=True)


def log(message):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------- 输入与口径

def load_ledger(path: Path) -> list[dict]:
    """按与台账导入完全相同的口径读取并校验 CSV。"""
    text = path.read_text(encoding="utf-8")
    return normalize_rows(read_rows(text, SPEC["columns"]))


def load_limits(args, observed: list[dict]) -> dict[str, int]:
    """各日误差上限：统一值加逐日覆盖，只允许引用已有实测的日期。"""
    limits = {row["date"]: args.error_limit for row in observed}
    if args.error_limits:
        text = Path(args.error_limits).read_text(encoding="utf-8-sig")
        source = csv.DictReader(io.StringIO(text))
        if source.fieldnames != ["date", "liters"]:
            raise ValueError("逐日误差上限 CSV 表头应为 date,liters")
        for line, row in enumerate(source, start=2):
            day = (row["date"] or "").strip()
            if day not in limits:
                raise ValueError(f"逐日误差上限第 {line} 行日期 {day} 不在实测区段内。")
            try:
                value = int((row["liters"] or "").strip())
            except ValueError:
                raise ValueError(f"逐日误差上限第 {line} 行升数须为整数。") from None
            if not 0 <= value <= MAX_LITERS:
                raise ValueError(f"逐日误差上限第 {line} 行升数须为 0 至 {MAX_LITERS}。")
            limits[day] = value
    return limits


def fingerprint(args, settings: dict) -> str:
    payload = {
        "csv": Path(args.csv).read_text(encoding="utf-8"),
        "flip_up": args.flip_up, "flip_down": args.flip_down,
        "error_limit": args.error_limit,
        "error_limits": Path(args.error_limits).read_text(encoding="utf-8") if args.error_limits else None,
        "settings": settings,
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- 预测与权重

def fit_forecasts(values: list[float], train_count: int, options: dict) -> list[float]:
    """与 analyze 同一路径：训练集初始化，随后逐条吸收，给出七日点预测。"""
    model = HoltWinters.fit(values[:train_count], options["alpha"], options["beta"], options["gamma"])
    for value in values[train_count:]:
        model.update(value)
    return model.week_ahead()


def probe_weights(values, train_count, options):
    """逐条读数 +1 升探针，得到七日预测对每条读数的精确线性权重。"""
    base = np.array(fit_forecasts(list(values), train_count, options))
    weights = np.zeros((len(values), DAYS_PER_WEEK))
    for index in range(len(values)):
        perturbed = list(values)
        perturbed[index] += 1.0
        weights[index] = np.array(fit_forecasts(perturbed, train_count, options)) - base
    return base, weights


def check_linearity(values, train_count, options, base, weights, lower, upper) -> float:
    """在误差上限盒内随机整升试改，复核线性假设（max(0,·) 未激活）。"""
    rng = np.random.default_rng(RANDOM_SEED)
    worst = 0.0
    for _ in range(LINEARITY_SAMPLES):
        deltas = rng.integers(lower, upper + 1)
        direct = np.array(fit_forecasts(list(values + deltas), train_count, options))
        worst = max(worst, float(np.max(np.abs(direct - (base + deltas @ weights)))))
    return worst


# ---------------------------------------------------------------- 断点

class Checkpoint:
    """阶段级断点：已证明的阶段结果落盘，--resume 时跳过，接着算。"""

    def __init__(self, path: Path, tag: str, resume: bool):
        self.path = path
        self.data = {"fingerprint": tag, "phases": {}, "outcome": None}
        if resume and path.exists():
            stored = json.loads(path.read_text(encoding="utf-8"))
            if stored.get("fingerprint") != tag:
                raise ValueError("断点文件与本次输入不一致，拒绝恢复；请核对参数或更换 --out-dir。")
            self.data = stored
            done = "、".join(sorted(self.data["phases"])) or "无"
            log(f"从断点恢复（已完成阶段：{done}），接着算。")
        elif resume:
            log("未找到断点文件，从头开始。")

    def phase(self, name):
        return self.data["phases"].get(name)

    def save_phase(self, name, payload):
        self.data["phases"][name] = payload
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)


# ---------------------------------------------------------------- 求解

def build_model(wa, wb, lower, upper, limits, need_up, need_down, day_cap=None):
    """变量 x = [d(整升改动), z(是否改动), u(|d|)]；两约束为两日交班条件。"""
    n = len(wa)
    row_count = 2 + 4 * n + (day_cap is not None)
    matrix = lil_matrix((row_count, 3 * n))
    lo = np.full(row_count, -np.inf)
    hi = np.full(row_count, np.inf)
    matrix[0, :n] = wa
    lo[0] = need_up + EPS_UP
    matrix[1, :n] = wb
    hi[1] = need_down + EPS_DOWN
    row = 2
    for i in range(n):
        limit = limits[i]
        matrix[row, i] = 1; matrix[row, n + i] = -limit; hi[row] = 0; row += 1
        matrix[row, i] = -1; matrix[row, n + i] = -limit; hi[row] = 0; row += 1
        matrix[row, 2 * n + i] = 1; matrix[row, i] = -1; lo[row] = 0; row += 1
        matrix[row, 2 * n + i] = 1; matrix[row, i] = 1; lo[row] = 0; row += 1
    if day_cap is not None:
        matrix[row, n:2 * n] = 1
        hi[row] = day_cap
    lb = np.concatenate([lower, np.zeros(n), np.zeros(n)])
    ub = np.concatenate([upper, np.ones(n), np.maximum(-lower, upper)])
    constraints = LinearConstraint(matrix.tocsr(), lo, hi)
    return constraints, Bounds(lb, ub), np.ones(3 * n)


def run_milp(objective, constraints, bounds, integrality, time_limit):
    started = time.perf_counter()
    result = milp(objective, integrality=integrality, bounds=bounds, constraints=constraints,
                  options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    return result, time.perf_counter() - started


def solve_swap(wa, wb, lower, upper, limits, need_up, need_down, time_limit, checkpoint, dates):
    """两阶段字典序求解：先最少改动天数，再该天数下最少总升数。"""
    n = len(wa)
    phase1 = checkpoint.phase("min_days")
    if phase1 and phase1["status"] in ("optimal", "infeasible"):
        log(f"阶段一（比改动天数）：沿用断点结果 {phase1['status']}。")
    else:
        log("阶段一（比改动天数）：求解最少改动天数……")
        constraints, bounds, integrality = build_model(wa, wb, lower, upper, limits, need_up, need_down)
        objective = np.concatenate([np.zeros(n), np.ones(n), np.zeros(n)])
        result, seconds = run_milp(objective, constraints, bounds, integrality, time_limit)
        if result.status == 2:
            phase1 = {"status": "infeasible", "seconds": round(seconds, 3)}
        elif result.status == 0:
            phase1 = {"status": "optimal", "days": int(round(result.fun)), "seconds": round(seconds, 3)}
        else:
            phase1 = {"status": "unproven", "message": str(result.message), "seconds": round(seconds, 3)}
        checkpoint.save_phase("min_days", phase1)
        log(f"阶段一结果：{phase1['status']}"
            + (f"，最少改动 {phase1['days']} 天。" if phase1["status"] == "optimal" else ""))
    if phase1["status"] != "optimal":
        return phase1, None

    phase2 = checkpoint.phase("min_liters")
    if phase2 and phase2["status"] == "optimal":
        log("阶段二（比改动总升数）：沿用断点结果。")
        return phase1, phase2
    log(f"阶段二（比改动总升数）：在 {phase1['days']} 天内求最少总升数……")
    constraints, bounds, integrality = build_model(wa, wb, lower, upper, limits, need_up, need_down,
                                                   day_cap=phase1["days"])
    objective = np.concatenate([np.zeros(n), np.zeros(n), np.ones(n)])
    result, seconds = run_milp(objective, constraints, bounds, integrality, time_limit)
    if result.status == 0:
        deltas = np.rint(result.x[:n]).astype(int)
        phase2 = {"status": "optimal", "liters": int(round(result.fun)),
                  "deltas": {dates[i]: int(deltas[i]) for i in range(n) if deltas[i] != 0},
                  "seconds": round(seconds, 3)}
    elif result.x is not None and np.isfinite(result.fun):
        deltas = np.rint(result.x[:n]).astype(int)
        phase2 = {"status": "unproven", "message": str(result.message),
                  "incumbent_liters": int(round(result.fun)),
                  "incumbent_deltas": {dates[i]: int(deltas[i]) for i in range(n) if deltas[i] != 0},
                  "seconds": round(seconds, 3)}
    else:
        phase2 = {"status": "unproven", "message": str(result.message), "seconds": round(seconds, 3)}
    checkpoint.save_phase("min_liters", phase2)
    log(f"阶段二结果：{phase2['status']}"
        + (f"，最少总升数 {phase2['liters']} 升。" if phase2["status"] == "optimal" else ""))
    return phase1, phase2


def lift_certificate(wa, wb, lower, upper, need_down):
    """无解证书：连续松弛下抬升日的最大可达抬升（放开整升与天数限制）。"""
    result = linprog(-wa, A_ub=wb.reshape(1, -1), b_ub=[need_down + EPS_DOWN],
                     bounds=list(zip(lower, upper)), method="highs")
    return float(-result.fun) if result.status == 0 else None


# ---------------------------------------------------------------- 复核与报告

def handover_of(result):
    table = next(t for t in result["tables"] if t["key"] == "staging_handover")
    return table["rows"]


def verify_trial(rows, settings, deltas, flip_up, flip_down):
    """完整重拟合并照常滚动，复核同一组改动是否让指定两日安排互换。"""
    trial = []
    for row in rows:
        changed = dict(row)
        if row["liters"] is not None and row["date"] in deltas:
            changed["liters"] = row["liters"] + deltas[row["date"]]
        trial.append(changed)
    result = analyze(trial, settings)
    actions = {row["date"]: row["action"] for row in handover_of(result)}
    ok = actions[flip_up] == ACTION_COORD and actions[flip_down] == ACTION_REGULAR
    return ok, result


def weekday_of(day: str) -> str:
    return WEEKDAYS[datetime.strptime(day, "%Y-%m-%d").weekday()]


def handover_lines(before_rows, after_rows, flip_up, flip_down):
    lines = ["  日期        星期  基线整升  基线安排    试改整升  试改安排    备注"]
    for before, after in zip(before_rows, after_rows):
        marks = []
        if before["date"] == flip_up:
            marks.append("指定抬升日")
        if before["date"] == flip_down:
            marks.append("指定压限日")
        if before["action"] != after["action"] and not marks:
            marks.append("安排变化")
        lines.append(f"  {before['date']}  {before['weekday']}  "
                     f"{before['staging_liters']:>6}    {before['action']:<6}  "
                     f"{after['staging_liters']:>6}    {after['action']:<6}  {'  '.join(marks)}")
    return lines


def write_reports(out_dir: Path, report: dict, text: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "swap_probe_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "swap_probe_report.txt").write_text(text, encoding="utf-8")


# ---------------------------------------------------------------- 主流程

def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="swap_probe",
        description="查哪些读数抄偏（整升、不超出各日误差上限）会让指定两天的备水安排互换；"
                    "按先改动天数、再改动总升数取最省配法，试改不入台账。")
    parser.add_argument("--csv", required=True, help="台账 CSV 导出件（date,split,liters）")
    parser.add_argument("--flip-up", required=True, metavar="DATE", help="指定转为需协调的待预测日")
    parser.add_argument("--flip-down", required=True, metavar="DATE", help="指定转为常规备水的待预测日")
    parser.add_argument("--error-limit", type=int, required=True, metavar="LITERS",
                        help="统一的每日误差上限（整升）")
    parser.add_argument("--error-limits", metavar="CSV", help="逐日误差上限覆盖文件（date,liters）")
    parser.add_argument("--settings", default="{}", help="运行参数 JSON，默认与系统默认一致")
    parser.add_argument("--out-dir", default="swap_probe_out", help="报告与断点输出目录")
    parser.add_argument("--resume", action="store_true", help="从断点接着算")
    parser.add_argument("--time-limit", type=float, default=300.0, help="每个求解阶段的时限（秒）")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        settings = json.loads(args.settings)
        options = parse_settings(settings)
        if not 0 <= args.error_limit <= MAX_LITERS:
            raise ValueError(f"统一误差上限须为 0 至 {MAX_LITERS} 的整数。")
        rows = load_ledger(Path(args.csv))
        observed, pending = rows[:-DAYS_PER_WEEK], rows[-DAYS_PER_WEEK:]
        limits = load_limits(args, observed)
        out_dir = Path(args.out_dir)
        checkpoint = Checkpoint(out_dir / "checkpoint.json", fingerprint(args, settings), args.resume)
    except (ValueError, json.JSONDecodeError, FileNotFoundError) as error:
        eprint(f"输入有误：{error}")
        return 1

    pending_dates = [row["date"] for row in pending]
    for flag, day in (("--flip-up", args.flip_up), ("--flip-down", args.flip_down)):
        if day not in pending_dates:
            eprint(f"{flag} 日期 {day} 不在待预测周内（{pending_dates[0]} 至 {pending_dates[-1]}）。")
            return 1
    if args.flip_up == args.flip_down:
        eprint("--flip-up 与 --flip-down 须为不同日期。")
        return 1

    try:
        return run(args, rows, observed, pending, options, limits, out_dir, checkpoint)
    except KeyboardInterrupt:
        checkpoint.save()
        eprint(f"已中断，进度已保存；加 --resume 接着算（断点：{checkpoint.path}）。")
        return 2
    except ValueError as error:
        eprint(f"计算中止：{error}")
        return 1


def run(args, rows, observed, pending, options, limits, out_dir, checkpoint) -> int:
    limit = options["staging_limit_liters"]
    dates = [row["date"] for row in observed]
    values = np.array([row["liters"] for row in observed], dtype=float)
    train_count = sum(row["split"] == "train" for row in observed)
    per_day_limits = np.array([limits[day] for day in dates], dtype=float)
    lower = np.maximum(-per_day_limits, np.ceil(-values))
    upper = np.minimum(per_day_limits, np.floor(MAX_LITERS - values))

    log("基线重拟合与滚动回测……")
    baseline = analyze(rows, options)
    baseline_rows = handover_of(baseline)
    base_action = {row["date"]: row["action"] for row in baseline_rows}
    if base_action[args.flip_up] != ACTION_REGULAR:
        raise ValueError(f"指定抬升日 {args.flip_up} 基线已是{base_action[args.flip_up]}，无需抬升。")
    if base_action[args.flip_down] != ACTION_COORD:
        raise ValueError(f"指定压限日 {args.flip_down} 基线已是{base_action[args.flip_down]}，无需压限。")

    log("计算读数对七日预测的线性权重……")
    base_forecast, weights = probe_weights(values, train_count, options)
    worst = check_linearity(values, train_count, options, base_forecast, weights, lower, upper)
    if worst > LINEARITY_TOL:
        raise ValueError(f"线性假设复核失败（最大偏差 {worst:.3e} 升），请改用完整重跑逐组试改。")
    horizon_up = [row["date"] for row in pending].index(args.flip_up)
    horizon_down = [row["date"] for row in pending].index(args.flip_down)
    need_up = limit - float(base_forecast[horizon_up])
    need_down = limit - float(base_forecast[horizon_down])
    wa, wb = weights[:, horizon_up], weights[:, horizon_down]
    log(f"需抬升 {args.flip_up} 预测超过 {need_up:.6f} 升，需压下 {args.flip_down} 预测至少 {-need_down:.6f} 升。")

    phase1, phase2 = solve_swap(wa, wb, lower, upper, per_day_limits, need_up, need_down,
                                args.time_limit, checkpoint, dates)

    context = {
        "csv": str(Path(args.csv).resolve()),
        "checksum": hashlib_sha256_rows(rows),
        "counts": {split: sum(row["split"] == split for row in rows) for split in ("train", "holdout", "pending")},
        "settings": options,
        "error_limit": args.error_limit,
        "error_limit_overrides": sum(1 for day in dates if limits[day] != args.error_limit),
        "flip_up": args.flip_up, "flip_down": args.flip_down,
        "need_up_liters": round(need_up, 6), "need_down_liters": round(need_down, 6),
        "linearity_max_error": worst,
        "baseline_handover": baseline_rows,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }

    if phase1["status"] == "infeasible":
        certificate = lift_certificate(wa, wb, lower, upper, need_down)
        checkpoint.data["outcome"] = "infeasible"
        checkpoint.save()
        report = {**context, "outcome": "infeasible",
                  "proof": {"milp": "阶段一在全部实测读数、任意改动天数下不可行（求解器证明）",
                            "max_lift_relaxation_liters": None if certificate is None else round(certificate, 6)}}
        text = render_no_solution(report, certificate)
        write_reports(out_dir, report, text)
        print(text)
        return 4
    if phase1["status"] == "unproven" or (phase2 and phase2["status"] == "unproven"):
        checkpoint.data["outcome"] = "unproven"
        checkpoint.save()
        report = {**context, "outcome": "unproven", "min_days": phase1, "min_liters": phase2}
        text = render_unproven(report)
        write_reports(out_dir, report, text)
        print(text)
        return 3

    deltas = {day: liters for day, liters in phase2["deltas"].items()}
    log("用完整重拟合与滚动回测复核配法……")
    ok, trial_result = verify_trial(rows, options, deltas, args.flip_up, args.flip_down)
    if not ok:
        raise ValueError("配法未通过完整复核（线性近似与取整边界不符），请上报维护。")
    trial_rows = handover_of(trial_result)
    checkpoint.data["outcome"] = "found"
    checkpoint.save()
    report = {**context, "outcome": "found",
              "solution": {"changed_days": len(deltas), "total_liters": phase2["liters"],
                           "deltas": deltas},
              "proof": {"min_days": phase1, "min_liters": phase2},
              "trial_handover": trial_rows}
    text = render_found(report, rows, limits)
    write_reports(out_dir, report, text)
    print(text)
    return 0


def hashlib_sha256_rows(rows) -> str:
    encoded = json.dumps(rows, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def render_header(report) -> list[str]:
    counts = report["counts"]
    s = report["settings"]
    lines = [
        "=" * 68,
        "洗窗回水备水安排互换 · 试改报告（仅供班组核对，试改不入台账）",
        f"生成时间: {report['generated_at']}",
        "-" * 68,
        "[输入口径]",
        f"  台账文件: {report['csv']}",
        f"  台账校验和(sha256): {report['checksum']}",
        f"  记录: 实测 {counts['train']} 天 / 留出 {counts['holdout']} 天 / 待预测 {counts['pending']} 天",
        f"  运行参数: alpha={s['alpha']} beta={s['beta']} gamma={s['gamma']} "
        f"早班上限={s['staging_limit_liters']} 升",
        f"  试改口径: 整升改动；每日误差上限 ±{report['error_limit']} 升"
        + (f"（另有 {report['error_limit_overrides']} 天逐日覆盖）" if report["error_limit_overrides"] else "（统一）"),
    ]
    actions = {row["date"]: row for row in report["baseline_handover"]}
    up, down = actions[report["flip_up"]], actions[report["flip_down"]]
    lines += [
        f"  指定互换: {up['date']} {up['weekday']} {up['action']}({up['staging_liters']} 升) → 需协调",
        f"            {down['date']} {down['weekday']} {down['action']}({down['staging_liters']} 升) → 常规备水",
        "-" * 68,
    ]
    return lines


def render_found(report, rows, limits) -> str:
    lines = render_header(report)
    solution = report["solution"]
    lines.append(f"[结论] 找到配法：改动 {solution['changed_days']} 天，合计 {solution['total_liters']} 升"
                 "（已证明最省，先比改动天数、再比改动总升数）")
    lines.append("  试改明细（试改日期与升数，未入台账）:")
    lines.append("    日期        星期  区段     原读数      试改读数    改动升数")
    by_date = {row["date"]: row for row in rows}
    for day, delta in sorted(report["solution"]["deltas"].items()):
        row = by_date[day]
        lines.append(f"    {day}  {weekday_of(day)}  {row['split']:<7}  "
                     f"{row['liters']:>9.1f}  →  {row['liters'] + delta:>9.1f}    {delta:+d}")
    lines.append("-" * 68)
    lines.append("[七日交班对照]（完整重拟合 + 照常滚动回测复核）")
    lines += handover_lines(report["baseline_handover"], report["trial_handover"],
                            report["flip_up"], report["flip_down"])
    lines.append("-" * 68)
    p1, p2 = report["proof"]["min_days"], report["proof"]["min_liters"]
    lines += [
        "[最省证明]",
        f"  1. 七日点预测对实测读数为线性映射（{LINEARITY_SAMPLES} 组随机整升试改复核，"
        f"最大偏差 {report['linearity_max_error']:.3e} 升）。",
        f"  2. 先比改动天数：在每日误差上限内，任意少于 {p1['days']} 天的改动组合均不可行"
        f"（混合整数规划证明，耗时 {p1['seconds']} 秒）。",
        f"  3. 再比改动总升数：在 {p1['days']} 天改动内，总升数最小为 {p2['liters']} 升"
        f"（混合整数规划证明，耗时 {p2['seconds']} 秒）。",
        "  4. 配法已经完整重拟合与滚动回测复核，指定两日安排互换成立。",
        "  注：最省配法可能不唯一，本报告给出其中之一。",
        "-" * 68,
        "[复核与定案]",
        "  本报告仅供班组核对；台账与数据库未被修改（试改不入台账）。",
        "  核对无误后，由值班员在台账系统正式更正读数并重跑复核，方可定案。",
        "=" * 68,
    ]
    return "\n".join(lines)


def render_no_solution(report, certificate) -> str:
    lines = render_header(report)
    lines.append("[结论] 无解（已证明换不了）")
    lines.append(f"  在每日误差上限内，不存在任何整升改动组合（不限改动天数）能使")
    lines.append(f"  {report['flip_up']} 转为需协调且 {report['flip_down']} 转为常规备水。")
    lines.append("  证明:")
    lines.append(f"    1. {report['proof']['milp']}。")
    if certificate is not None:
        lines.append(f"    2. 连续松弛上界：即使放开整升限制、任意天数组合，{report['flip_up']} 预测")
        lines.append(f"       最多抬升 {certificate:.2f} 升，仍低于所需 {report['need_up_liters']:.2f} 升。")
    lines += [
        "-" * 68,
        "[复核与定案]",
        "  台账与数据库未被修改（试改不入台账）。如需放宽误差上限后重查，调整参数再跑即可。",
        "=" * 68,
    ]
    return "\n".join(lines)


def render_unproven(report) -> str:
    lines = render_header(report)
    lines.append("[结论] 未能在求解时限内证明（既未找到已证明最省的配法，也未证明无解）")
    lines.append(f"  阶段一（比改动天数）: {report['min_days']['status']} {report['min_days'].get('message', '')}")
    if report.get("min_liters"):
        lines.append(f"  阶段二（比改动总升数）: {report['min_liters']['status']} "
                     f"{report['min_liters'].get('message', '')}")
        if report["min_liters"].get("incumbent_deltas"):
            lines.append(f"  已有未证明可行的候选（{report['min_liters']['incumbent_liters']} 升），"
                         "仅供班组参考，最省性未证明。")
    lines.append("  处理: 加大 --time-limit 后用 --resume 接着算；已完成阶段不会重算。")
    lines.append("=" * 68)
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
