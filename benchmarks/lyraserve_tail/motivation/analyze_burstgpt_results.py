#!/usr/bin/env python3
"""Summarize BurstGPT results as lock-in waste, raw throughput, and goodput."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


DEFAULT_INPUT = Path("benchmark_results/motivation")
RESULT_DIR_RE = re.compile(r"results_(?:fixed0[789]_)?scale(?P<scale>\d+)$")
TREATMENT_ORDER = {
    "default_fcfs": 0,
    "fixed_admission_07": 1,
    "fixed_admission_08": 2,
    "fixed_admission_09": 3,
}


def load_rows(
    input_dir: Path,
    *,
    scales: set[int] | None = None,
    repetition: int | None = None,
    measurement_window_s: float | None = None,
) -> list[dict[str, Any]]:
    records_by_key: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for result_dir in input_dir.glob("results_*scale*"):
        match = RESULT_DIR_RE.fullmatch(result_dir.name)
        manifest_path = result_dir / "manifest.json"
        if match is None or not manifest_path.is_file():
            continue
        directory_scale = int(match.group("scale"))
        if scales is not None and directory_scale not in scales:
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for record in manifest.get("records", []):
            if repetition is not None and int(record.get("repetition", 0)) != repetition:
                continue
            treatment = str(record.get("treatment"))
            if treatment not in TREATMENT_ORDER:
                continue
            scale = int(match.group("scale"))
            summary = record["summary"]
            attribution = record["attribution"]
            makespan = float(summary["makespan_s"])
            useful = float(attribution["useful_progress_tokens"])
            recomputed = float(attribution["recomputed_tokens"])
            successful = int(summary["successful"])
            p95_ttft = float(summary["p95_ttft_s"])
            p95_latency = float(summary["p95_latency_s"])
            output_throughput = float(summary["output_throughput_tokens_per_s"])
            if measurement_window_s is not None:
                result_path = Path(record["result"])
                result = json.loads(result_path.read_text(encoding="utf-8"))
                timeseries = result["z_timeseries"]
                eligible = [
                    sample
                    for sample in timeseries
                    if float(sample["elapsed_s"]) <= measurement_window_s
                ]
                if not eligible or float(timeseries[-1]["elapsed_s"]) < measurement_window_s:
                    raise ValueError(
                        f"{result_path} does not cover the requested "
                        f"{measurement_window_s}s measurement window"
                    )
                end = eligible[-1]
                final = timeseries[-1]
                baseline_useful = float(final["useful_progress_tokens"]) - float(
                    attribution["useful_progress_tokens"]
                )
                baseline_recomputed = float(final["recomputed_tokens"]) - float(
                    attribution["recomputed_tokens"]
                )
                useful = float(end["useful_progress_tokens"]) - baseline_useful
                recomputed = float(end["recomputed_tokens"]) - baseline_recomputed
                makespan = float(end["elapsed_s"])
                measurement_start = float(result.get("measurement_start_s") or 0.0)
                measured_requests = [
                    request
                    for request in result["requests"]
                    if not request.get("warmup", False)
                    and 0.0
                    <= float(request["at_s"]) - measurement_start
                    <= measurement_window_s
                    and request.get("status") == 200
                ]
                successful = len(measured_requests)
                ttfts = sorted(float(request["ttft_s"]) for request in measured_requests)
                latencies = sorted(
                    float(request["latency_s"]) for request in measured_requests
                )

                def p95(values: list[float]) -> float:
                    return values[min(int(0.95 * len(values)), len(values) - 1)]

                p95_ttft = p95(ttfts)
                p95_latency = p95(latencies)
                output_throughput = (
                    sum(float(request["output_tokens"]) for request in measured_requests)
                    / makespan
                )
            executed = useful + recomputed
            records_by_key.setdefault((scale, treatment), []).append(
                {
                "arrival_scale": scale,
                "treatment": treatment,
                "successful_requests": successful,
                "makespan_s": makespan,
                "capacity_preemptions": int(attribution["capacity_preemptions"]),
                "useful_progress_tokens": int(useful),
                "recomputed_tokens": int(recomputed),
                "recompute_amplification": executed / useful,
                "raw_compute_throughput_tps": executed / makespan,
                "goodput_tps": useful / makespan,
                "waste_throughput_tps": recomputed / makespan,
                "goodput_fraction": useful / executed,
                "output_throughput_tps": output_throughput,
                "p95_ttft_s": p95_ttft,
                "p95_latency_s": p95_latency,
                }
            )
    rows: list[dict[str, Any]] = []
    for (scale, treatment), records in records_by_key.items():
        row: dict[str, Any] = {
            "arrival_scale": scale,
            "treatment": treatment,
            "repetitions": len(records),
        }
        for field in records[0]:
            if field in ("arrival_scale", "treatment"):
                continue
            row[field] = statistics.fmean(float(record[field]) for record in records)
        rows.append(row)
    rows.sort(
        key=lambda row: (
            int(row["arrival_scale"]),
            TREATMENT_ORDER[str(row["treatment"])],
        )
    )
    if not rows:
        raise ValueError(f"no results_scale*/manifest.json found under {input_dir}")
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(
    rows: list[dict[str, Any]],
    path: Path,
    *,
    measurement_window_s: float | None = None,
) -> None:
    lines = [
        "# BurstGPT motivation：lock-in、重算浪费与 goodput",
        "",
        "口径：`raw compute throughput = (useful progress + recomputed tokens) / makespan`；",
        "`goodput = useful progress / makespan`。因此二者的差值就是被重算吞噬的服务能力。",
        "这里的 output throughput 只统计返回的 output token，不等同于包含重算的 raw compute throughput。",
        "实验使用 DeepSeek-R1-Distill-Llama-8B 并关闭 prefix caching；基线为默认 FCFS，对照为固定 0.7/0.8/0.9 准入上限；表中数值按已完成 repetitions 取均值。",
        "",
        "| Scale | Treatment | N | Preemptions | Recomputed tokens | Raw compute tok/s | Goodput tok/s | Waste tok/s | Goodput fraction | Amplification | P95 TTFT | P95 latency |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if measurement_window_s is not None:
        lines.insert(
            6,
            f"吞吐与重算量在 warmup 后统一的 {measurement_window_s:g}s 观测窗口内计算；延迟统计覆盖该窗口内到达的成功请求。",
        )
    for row in rows:
        lines.append(
            f"| {row['arrival_scale']} | {row['treatment']} | {row['repetitions']} | "
            f"{row['capacity_preemptions']:.1f} | {row['recomputed_tokens']:,.0f} | "
            f"{row['raw_compute_throughput_tps']:.1f} | {row['goodput_tps']:.1f} | "
            f"{row['waste_throughput_tps']:.1f} | {row['goodput_fraction']:.1%} | "
            f"{row['recompute_amplification']:.3f}× | {row['p95_ttft_s']:.1f}s | "
            f"{row['p95_latency_s']:.1f}s |"
        )
    native_rows = [row for row in rows if row["treatment"] == "default_fcfs"]
    fixed_rows = [
        row for row in rows if str(row["treatment"]).startswith("fixed_admission_")
    ]
    by_scale = {int(row["arrival_scale"]): row for row in native_rows}
    lines.extend(["", "## 读图结论", ""])
    if 40 in by_scale and 48 in by_scale:
        low, high = by_scale[40], by_scale[48]
        raw_delta = float(high["raw_compute_throughput_tps"]) - float(
            low["raw_compute_throughput_tps"]
        )
        good_delta = float(high["goodput_tps"]) - float(low["goodput_tps"])
        waste_share = 1.0 - good_delta / raw_delta
        lines.append(
            f"- 抢占拐点出现在 scale 40→48：抢占从 {low['capacity_preemptions']} 增至 "
            f"{high['capacity_preemptions']:.1f}，重算从 {low['recomputed_tokens']:,.0f} 增至 "
            f"{high['recomputed_tokens']:,.0f} token。raw compute 增量中 {waste_share:.1%} "
            "进入了重算而非新的有效进展。"
        )
    worst = min(native_rows, key=lambda row: float(row["goodput_fraction"]))
    lines.append(
        f"- 有效占比最低点是 scale {worst['arrival_scale']}：只有 "
        f"{worst['goodput_fraction']:.1%} 的执行形成新进展，放大系数为 "
        f"{worst['recompute_amplification']:.3f}×。"
    )
    if fixed_rows:
        lines.extend(["", "## 固定准入阈值 0.7/0.8/0.9 对比", ""])
        for treatment in TREATMENT_ORDER:
            if treatment == "default_fcfs":
                continue
            fixed_by_scale = {
                int(row["arrival_scale"]): row
                for row in fixed_rows
                if row["treatment"] == treatment
            }
            threshold = treatment.rsplit("_", 1)[-1]
            threshold = f"0.{threshold[-1]}"
            for scale in sorted(set(by_scale) & set(fixed_by_scale)):
                native, fixed = by_scale[scale], fixed_by_scale[scale]
                lines.append(
                    f"- Threshold {threshold}, scale {scale}: preemptions "
                    f"{native['capacity_preemptions']}→{fixed['capacity_preemptions']}，"
                    f"goodput {native['goodput_tps']:.1f}→"
                    f"{fixed['goodput_tps']:.1f} tok/s，P95 latency "
                    f"{native['p95_latency_s']:.1f}→{fixed['p95_latency_s']:.1f}s。"
                )
    lines.append(
        "- P95 TTFT/latency 与重算爆发同步恶化，说明被重复执行吞噬的容量没有用于推进新 token。"
    )
    plateau_scales = [scale for scale in (48, 56, 64, 72) if scale in by_scale]
    if measurement_window_s is not None and len(plateau_scales) >= 3:
        plateau = [by_scale[scale] for scale in plateau_scales]
        lines.append(
            "- 固定窗口下，FCFS goodput 在 scale "
            + "/".join(str(scale) for scale in plateau_scales)
            + " 分别为 "
            + "/".join(f"{row['goodput_tps']:.1f}" for row in plateau)
            + " tok/s，已经形成平台；同期 raw compute 为 "
            + "/".join(f"{row['raw_compute_throughput_tps']:.1f}" for row in plateau)
            + " tok/s。"
        )
        if 72 in by_scale and 64 in by_scale:
            lines.append(
                "- Scale 72 的 raw compute 相比 scale 64 略有回落，但仍有 "
                f"{by_scale[72]['waste_throughput_tps']:.1f} tok/s、"
                f"{1.0-by_scale[72]['goodput_fraction']:.1%} 的执行用于重算。"
                "该非单调性来自 BurstGPT 固定窗口内的 burst phase。"
            )
        fixed_by_treatment = {
            treatment: {
                int(row["arrival_scale"]): row
                for row in fixed_rows
                if row["treatment"] == treatment
            }
            for treatment in TREATMENT_ORDER
            if treatment != "default_fcfs"
        }
        if all(64 in values for values in fixed_by_treatment.values()):
            at_64 = {key: values[64] for key, values in fixed_by_treatment.items()}
            lines.append(
                "- 阈值存在副作用：scale 64 时，0.7 的 P95 TTFT 为 "
                f"{at_64['fixed_admission_07']['p95_ttft_s']:.1f}s，明显高于 0.8 的 "
                f"{at_64['fixed_admission_08']['p95_ttft_s']:.1f}s；0.9 延迟最低，"
                f"但仍产生 {at_64['fixed_admission_09']['recomputed_tokens']:,.0f} 个重算 token。"
            )
    else:
        lines.append(
            "- 全程 makespan 口径会被固定请求总量和 Trace horizon 影响；若要判断平台期，"
            "应使用 `--measurement-window-s` 统一观测窗口。"
        )
    lines.extend(
        [
            "",
            "## 机制链",
            "",
            "vLLM 的 recompute preemption 会记录请求当前 `num_computed_tokens`，释放 KV，"
            "并把 `num_computed_tokens` 重置为 0。此前进展形成 lock-in，一旦抢占只能重新执行。"
            "BurstGPT 在拐点后产生大量 capacity preemption；累计重算量随之放大，raw compute "
            "中越来越大的部分不形成 useful progress，最终表现为 goodput 平台和尾延迟恶化。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def plot(rows: list[dict[str, Any]], path: Path) -> None:
    width, height = 1500, 1050
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.load_default(size=25)
    font = ImageFont.load_default(size=19)
    small = ImageFont.load_default(size=16)
    left, right = 105, width - 45
    scales = sorted({int(row["arrival_scale"]) for row in rows})
    treatments = [
        treatment
        for treatment in TREATMENT_ORDER
        if any(row["treatment"] == treatment for row in rows)
    ]
    by_key = {
        (int(row["arrival_scale"]), str(row["treatment"])): row for row in rows
    }
    xs = {
        scale: left + (right - left) * (index + 0.5) / len(scales)
        for index, scale in enumerate(scales)
    }

    def panel(box: tuple[int, int, int, int], ymax: float, ylabel: str) -> None:
        x0, y0, x1, y1 = box
        draw.rectangle(box, outline="#333333", width=2)
        for fraction in (0, 0.25, 0.5, 0.75, 1):
            y = y1 - (y1 - y0) * fraction
            draw.line((x0, y, x1, y), fill="#DDDDDD")
            draw.text((x0 - 65, y - 9), f"{ymax*fraction:.0f}", font=small, fill="#333333")
        draw.text((x0, y0 - 25), ylabel, font=small, fill="#333333")

    throughput_box = (left, 90, right, 500)
    latency_box = (left, 625, right, 970)
    max_raw = max(float(row["raw_compute_throughput_tps"]) for row in rows)
    raw_axis = ((max_raw // 500) + 1) * 500
    panel(throughput_box, raw_axis, "Token execution rate (tok/s)")
    palette = {
        "default_fcfs": ("#4477AA", "#CC6677"),
        "fixed_admission_07": ("#228833", "#EEAA33"),
        "fixed_admission_08": ("#663399", "#DDAA33"),
        "fixed_admission_09": ("#117777", "#CC66AA"),
    }
    group_width = min(170, (right - left) / len(scales) * 0.72)
    bar_width = group_width / len(treatments)
    for scale in scales:
        center = xs[scale]
        for treatment_index, treatment in enumerate(treatments):
            row = by_key.get((scale, treatment))
            if row is None:
                continue
            x = center + (treatment_index - (len(treatments) - 1) / 2) * bar_width
            good = float(row["goodput_tps"])
            waste = float(row["waste_throughput_tps"])
            y_good = throughput_box[3] - (throughput_box[3] - throughput_box[1]) * good / raw_axis
            y_raw = throughput_box[3] - (throughput_box[3] - throughput_box[1]) * (good + waste) / raw_axis
            good_color, waste_color = palette[treatment]
            draw.rectangle((x-bar_width*0.42, y_good, x+bar_width*0.42, throughput_box[3]), fill=good_color)
            draw.rectangle((x-bar_width*0.42, y_raw, x+bar_width*0.42, y_good), fill=waste_color)
            draw.text((x-24, y_raw-21), f"{good+waste:.0f}", font=small, fill="#222222")
        draw.text((center-18, throughput_box[3]+10), str(scale), font=font, fill="#222222")
    draw.text((left, 25), "BurstGPT: lock-in waste separates raw compute from goodput", font=title_font, fill="#111111")
    legend_x = left + 15
    for treatment in treatments:
        good_color, waste_color = palette[treatment]
        label = (
            "FCFS"
            if treatment == "default_fcfs"
            else f"Fixed 0.{treatment[-1]}"
        )
        draw.rectangle((legend_x, 105, legend_x+25, 126), fill=good_color)
        draw.rectangle((legend_x+25, 105, legend_x+50, 126), fill=waste_color)
        draw.text((legend_x+58, 104), f"{label}: goodput + waste", font=font, fill="#222222")
        legend_x += 300

    max_latency = max(float(row["p95_latency_s"]) for row in rows)
    latency_axis = ((max_latency // 20) + 1) * 20
    panel(latency_box, latency_axis, "Tail latency (s)")
    latency_colors = {
        "default_fcfs": "#AA3377",
        "fixed_admission_07": "#228833",
        "fixed_admission_08": "#663399",
        "fixed_admission_09": "#117777",
    }
    legend_x = left + 20
    for treatment in treatments:
        treatment_label = (
            "FCFS" if treatment == "default_fcfs" else f"Fixed 0.{treatment[-1]}"
        )
        color = latency_colors[treatment]
        points = []
        for scale in scales:
            row = by_key.get((scale, treatment))
            if row is None:
                continue
            value = float(row["p95_latency_s"])
            y = latency_box[3] - (latency_box[3] - latency_box[1]) * value / latency_axis
            points.append((xs[scale], y))
            draw.ellipse((xs[scale]-6, y-6, xs[scale]+6, y+6), fill=color)
        if len(points) > 1:
            draw.line(points, fill=color, width=4)
        draw.line((legend_x, 646, legend_x+35, 646), fill=color, width=5)
        draw.text((legend_x+43, 636), f"{treatment_label} P95 latency", font=small, fill="#222222")
        legend_x += 260
    for scale in scales:
        draw.text((xs[scale]-18, latency_box[3]+10), str(scale), font=font, fill="#222222")
    draw.text((width//2-55, 1012), "Arrival scale", font=font, fill="#222222")

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--scales", type=int, nargs="+")
    parser.add_argument("--repetition", type=int)
    parser.add_argument(
        "--measurement-window-s",
        type=float,
        help="Use a common post-warmup window for token rates and latency cohorts.",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.repetition is not None and args.repetition < 1:
        parser.error("--repetition must be at least 1")
    if args.measurement_window_s is not None and args.measurement_window_s <= 0:
        parser.error("--measurement-window-s must be positive")
    rows = load_rows(
        args.input_dir,
        scales=set(args.scales) if args.scales else None,
        repetition=args.repetition,
        measurement_window_s=args.measurement_window_s,
    )
    output_dir = args.output_dir or args.input_dir / "analysis"
    write_csv(rows, output_dir / "burstgpt_mechanism_summary.csv")
    (output_dir / "burstgpt_mechanism_summary.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    write_report(
        rows,
        output_dir / "BURSTGPT_ANALYSIS.md",
        measurement_window_s=args.measurement_window_s,
    )
    plot(rows, output_dir / "burstgpt_mechanism.png")
    print(f"Wrote BurstGPT analysis to {output_dir}")


if __name__ == "__main__":
    main()
