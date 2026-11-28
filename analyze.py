"""Citi Bike 2025-09: field profiling, QA and station-hour aggregation.

Run:
    python analyze.py

Input : data/202509-citibike-tripdata.zip
Output: data/processed/202509_start_station_hour.parquet
        outputs/field_profile.csv, analysis_summary.json, anomaly_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ModuleNotFoundError:
    # Local fallback used in this project; a normal env can just `pip install pyarrow`.
    vendor = Path(__file__).resolve().parent / "vendor"
    if vendor.exists():
        sys.path.insert(0, str(vendor))
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "缺少 pyarrow，无法写 parquet。请先运行: pip install pyarrow"
        ) from exc

# Service area sanity box, deliberately wider than NYC's five boroughs so that
# legitimate boundary stations (e.g. Yonkers / Hudson County) are not removed.
NYC_BBOX = {"lat_min": 40.45, "lat_max": 41.10, "lng_min": -74.35, "lng_max": -73.55}
MAX_DURATION_MIN = 24 * 60
ANALYSIS_START = pd.Timestamp("2025-09-01 00:00:00")
ANALYSIS_END = pd.Timestamp("2025-10-01 00:00:00")

COLUMN_MEANINGS = {
    "ride_id": "骑行记录唯一标识",
    "rideable_type": "车辆类型（电动/经典）",
    "started_at": "骑行开始时间（纽约当地时间，无时区）",
    "ended_at": "骑行结束时间（纽约当地时间，无时区）",
    "start_station_name": "起始站点名称",
    "start_station_id": "起始站点编号",
    "end_station_name": "结束站点名称",
    "end_station_id": "结束站点编号",
    "start_lat": "起始站点纬度",
    "start_lng": "起始站点经度",
    "end_lat": "结束站点纬度",
    "end_lng": "结束站点经度",
    "member_casual": "用户类型（会员/临时用户）",
}

ID_COLUMNS = {
    "ride_id",
    "rideable_type",
    "start_station_name",
    "start_station_id",
    "end_station_name",
    "end_station_id",
    "member_casual",
}


def fmt_int(n: Any) -> str:
    return f"{int(n):,}"


def fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def fmt_num(x: Any, nd: int = 5) -> str:
    if pd.isna(x):
        return "缺失"
    return f"{float(x):.{nd}f}"


def inspect_zip(zip_path: Path) -> list[str]:
    if not zip_path.exists():
        raise FileNotFoundError(f"找不到数据文件: {zip_path}")
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP 完整性检查失败，首个损坏文件: {bad}")
        names = [
            n
            for n in zf.namelist()
            if n.lower().endswith(".csv") and not n.startswith("__MACOSX/")
        ]
    if not names:
        raise RuntimeError("ZIP 中没有 CSV 文件")
    # Citi Bike 2025 files may be split into several part files inside one ZIP.
    return sorted(names)


def load_data(zip_path: Path) -> tuple[pd.DataFrame, list[str]]:
    members = inspect_zip(zip_path)
    print(f"[load] ZIP 内 CSV 分片 ({len(members)}): {members}")

    frames: list[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path) as zf:
        for member in members:
            with zf.open(member) as fh:
                part = pd.read_csv(
                    fh,
                    dtype={c: "string" for c in ID_COLUMNS},
                    parse_dates=["started_at", "ended_at"],
                    low_memory=False,
                )
            print(f"[load]   {member}: {len(part):,} 行")
            frames.append(part)

    df = pd.concat(frames, ignore_index=True)
    del frames

    print(f"[load] 合计 {len(df):,} 行 × {df.shape[1]} 列")
    print(f"[load] 实际列名: {list(df.columns)}")

    required = {
        "ride_id",
        "rideable_type",
        "started_at",
        "ended_at",
        "start_station_name",
        "start_station_id",
        "end_station_name",
        "end_station_id",
        "start_lat",
        "start_lng",
        "end_lat",
        "end_lng",
        "member_casual",
    }
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise RuntimeError(
            "字段与预期不一致，缺少: "
            + ", ".join(missing_cols)
            + "。实际列名: "
            + ", ".join(df.columns)
        )
    return df, members


def haversine_km(lat1: pd.Series, lng1: pd.Series, lat2: pd.Series, lng2: pd.Series) -> pd.Series:
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lng2 - lng1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def geo_flags(df: pd.DataFrame, prefix: str) -> dict[str, pd.Series]:
    lat = pd.to_numeric(df[f"{prefix}_lat"], errors="coerce")
    lng = pd.to_numeric(df[f"{prefix}_lng"], errors="coerce")
    missing = lat.isna() | lng.isna()
    zero_zero = (lat == 0) & (lng == 0)
    zero_one = ((lat == 0) | (lng == 0)) & ~zero_zero & ~missing
    legal = (
        lat.notna()
        & lng.notna()
        & lat.between(-90, 90)
        & lng.between(-180, 180)
    )
    in_bbox = (
        legal
        & lat.between(NYC_BBOX["lat_min"], NYC_BBOX["lat_max"])
        & lng.between(NYC_BBOX["lng_min"], NYC_BBOX["lng_max"])
    )
    outside_bbox = legal & ~in_bbox
    return {
        "missing": missing,
        "zero_zero": zero_zero,
        "zero_one_coord": zero_one,
        "illegal_range": ~legal & ~missing,
        "outside_bbox": outside_bbox,
        "valid": in_bbox & ~zero_zero,
    }


def profile_columns(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    n = len(df)
    for col in df.columns:
        s = df[col]
        non_null = int(s.notna().sum())
        missing = n - non_null
        item: dict[str, Any] = {
            "字段": col,
            "含义": COLUMN_MEANINGS.get(col, "CSV 新增字段（需核对数据字典）"),
            "pandas数据类型": str(s.dtype),
            "缺失数": missing,
            "缺失率": f"{missing / n * 100:.2f}%" if n else "n/a",
            "非空唯一值数": int(s.nunique(dropna=True)) if non_null else 0,
        }

        if pd.api.types.is_datetime64_any_dtype(s):
            valid = s.dropna()
            item["取值范围/示例"] = (
                f"{valid.min():%Y-%m-%d %H:%M:%S} ~ {valid.max():%Y-%m-%d %H:%M:%S}"
                if len(valid)
                else "全部缺失"
            )
        elif col == "ride_id":
            examples = list(s.dropna().head(2))
            item["取值范围/示例"] = (
                "示例: " + ", ".join(examples) + "（16位十六进制；全表唯一）"
                if examples
                else "全部缺失"
            )
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            valid = s.dropna()
            if len(valid):
                item["取值范围/示例"] = (
                    f"min={valid.min():.5f}, p50={valid.median():.5f}, "
                    f"max={valid.max():.5f}"
                )
            else:
                item["取值范围/示例"] = "全部缺失"
        else:
            vc = s.value_counts(dropna=True).head(3)
            if len(vc):
                item["取值范围/示例"] = "; ".join(
                    f"{str(k)[:40]} ({v:,}, {v / n * 100:.1f}%)" for k, v in vc.items()
                )
            else:
                item["取值范围/示例"] = "全部缺失"
        rows.append(item)
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        vals = [str(row[c]).replace("|", "\\|") for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> int:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=base / "data" / "202509-citibike-tripdata.zip")
    parser.add_argument("--outdir", type=Path, default=base / "data" / "processed")
    parser.add_argument("--report-dir", type=Path, default=base / "outputs")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. 读取原始数据 ===")
    df, zip_members = load_data(args.zip)
    raw_columns = list(df.columns)

    print("\n=== 2. 字段画像 ===")
    profile = profile_columns(df)
    profile.to_csv(args.report_dir / "field_profile.csv", index=False, encoding="utf-8-sig")
    print(markdown_table(profile))

    # Convert low-cardinality text columns after profiling to keep groupby memory low.
    low_card = [
        "rideable_type",
        "start_station_name",
        "start_station_id",
        "end_station_name",
        "end_station_id",
        "member_casual",
    ]
    for col in low_card:
        df[col] = df[col].astype("category")

    print("\n=== 3. 总量与时间跨度 ===")
    raw_rows = len(df)
    started_min, started_max = df["started_at"].min(), df["started_at"].max()
    ended_min, ended_max = df["ended_at"].min(), df["ended_at"].max()
    start_ids = int(df["start_station_id"].nunique(dropna=True))
    end_ids = int(df["end_station_id"].nunique(dropna=True))
    start_names = int(df["start_station_name"].nunique(dropna=True))
    end_names = int(df["end_station_name"].nunique(dropna=True))
    dup_ride_ids = int(df["ride_id"].duplicated().sum())

    print(f"总记录数: {fmt_int(raw_rows)}")
    print(f"started_at 范围: {started_min} ~ {started_max}")
    print(f"ended_at   范围: {ended_min} ~ {ended_max}")
    print(f"独立起始站点: {fmt_int(start_ids)} (按 ID), {fmt_int(start_names)} (按名称)")
    print(f"独立结束站点: {fmt_int(end_ids)} (按 ID), {fmt_int(end_names)} (按名称)")
    print(f"重复 ride_id: {fmt_int(dup_ride_ids)}")

    print("\n=== 4. 经纬度与行程质量检查 ===")
    start_geo = geo_flags(df, "start")
    end_geo = geo_flags(df, "end")

    df["duration_min"] = (
        df["ended_at"] - df["started_at"]
    ).dt.total_seconds() / 60.0

    pre_window = int((df["started_at"] < ANALYSIS_START).sum())
    post_window = int((df["started_at"] >= ANALYSIS_END).sum())
    checks = {
        "started_at 缺失": int(df["started_at"].isna().sum()),
        "ended_at 缺失": int(df["ended_at"].isna().sum()),
        "started_at 早于 2025-09-01": pre_window,
        "started_at 不早于 2025-10-01": post_window,
        "duration <= 0 或结束早于开始": int((df["duration_min"] <= 0).sum()),
        "duration > 24h": int((df["duration_min"] > MAX_DURATION_MIN).sum()),
        "起始站点ID缺失": int(df["start_station_id"].isna().sum()),
        "起始站点名缺失": int(df["start_station_name"].isna().sum()),
        "结束站点ID缺失": int(df["end_station_id"].isna().sum()),
        "结束站点名缺失": int(df["end_station_name"].isna().sum()),
        "起点坐标缺失": int(start_geo["missing"].sum()),
        "终点坐标缺失": int(end_geo["missing"].sum()),
        "起点恰为(0,0)": int(start_geo["zero_zero"].sum()),
        "终点恰为(0,0)": int(end_geo["zero_zero"].sum()),
        "起点含单个0坐标": int(start_geo["zero_one_coord"].sum()),
        "终点含单个0坐标": int(end_geo["zero_one_coord"].sum()),
        "起点经纬度超出合法范围": int(start_geo["illegal_range"].sum()),
        "终点经纬度超出合法范围": int(end_geo["illegal_range"].sum()),
        "起点超出纽约合理性范围": int(start_geo["outside_bbox"].sum()),
        "终点超出纽约合理性范围": int(end_geo["outside_bbox"].sum()),
    }
    for k, v in checks.items():
        print(f"{k}: {fmt_int(v)}")

    print("\n--- 坐标分位数 ---")
    quant_rows = []
    for side in ("start", "end"):
        for axis in ("lat", "lng"):
            s = pd.to_numeric(df[f"{side}_{axis}"], errors="coerce")
            q = s.quantile([0, 0.001, 0.5, 0.999, 1])
            quant_rows.append(
                {
                    "字段": f"{side}_{axis}",
                    "min": fmt_num(q.loc[0]),
                    "p0.1%": fmt_num(q.loc[0.001]),
                    "p50": fmt_num(q.loc[0.5]),
                    "p99.9%": fmt_num(q.loc[0.999]),
                    "max": fmt_num(q.loc[1]),
                }
            )
    quant_df = pd.DataFrame(quant_rows)
    print(markdown_table(quant_df))

    # Station coordinate consistency (same ID should normally map to one point).
    valid_start = df.loc[start_geo["valid"] & df["start_station_id"].notna()]
    coord_nunique = valid_start.groupby("start_station_id", observed=True)[
        ["start_lat", "start_lng"]
    ].nunique()
    inconsistent_coord_ids = int(
        ((coord_nunique["start_lat"] > 1) | (coord_nunique["start_lng"] > 1)).sum()
    )
    print(f"同一 start_station_id 出现多个坐标的站点数: {fmt_int(inconsistent_coord_ids)}")

    outside_examples: list[dict[str, Any]] = []
    for side, flags in (("start", start_geo), ("end", end_geo)):
        mask = flags["outside_bbox"] | flags["zero_zero"] | flags["illegal_range"]
        if mask.any():
            cols = [f"{side}_station_name", f"{side}_lat", f"{side}_lng"]
            for _, row in df.loc[mask, cols].head(5).iterrows():
                outside_examples.append(
                    {
                        "side": side,
                        "station": str(row[cols[0]]),
                        "lat": None if pd.isna(row[cols[1]]) else float(row[cols[1]]),
                        "lng": None if pd.isna(row[cols[2]]) else float(row[cols[2]]),
                    }
                )

    print("\n=== 5. 清洗并聚合 ===")
    # Cleaning rule: September starts only, valid time, 0<duration<=24h, valid
    # NYC-area origin, identifiable start station. Destination validity is kept
    # as a separate flag because the station-hour demand table only needs an origin.
    in_window = df["started_at"].ge(ANALYSIS_START) & df["started_at"].lt(ANALYSIS_END)
    valid_data = (
        df["started_at"].notna()
        & df["ended_at"].notna()
        & df["duration_min"].gt(0)
        & df["duration_min"].le(MAX_DURATION_MIN)
        & start_geo["valid"]
        & df["start_station_id"].notna()
        & df["start_station_name"].notna()
    )
    clean_mask = in_window & valid_data

    # Sequential drop accounting (no double counting).
    pre_mask = ~in_window
    missing_start = in_window & (
        df["start_station_id"].isna() | df["start_station_name"].isna()
    )
    bad_duration = (
        in_window
        & ~missing_start
        & (df["duration_min"].le(0) | df["duration_min"].gt(MAX_DURATION_MIN))
    )
    bad_start_geo = in_window & ~missing_start & ~bad_duration & ~start_geo["valid"]
    drop_reasons = {
        "非2025-09起租": int(pre_mask.sum()),
        "起点站点ID/名缺失": int(missing_start.sum()),
        "时长<=0或>24h": int(bad_duration.sum()),
        "起点坐标异常": int(bad_start_geo.sum()),
    }
    if sum(drop_reasons.values()) != int((~clean_mask).sum()):
        raise AssertionError("清洗原因分解与总剔除数不一致")

    end_ok = (
        end_geo["valid"]
        & df["end_station_id"].notna()
        & df["end_station_name"].notna()
    )
    clean = df.loc[clean_mask].copy()
    clean["od_valid"] = end_ok.loc[clean_mask].to_numpy()
    clean_rows = len(clean)
    dropped = raw_rows - clean_rows
    retention = clean_rows / raw_rows if raw_rows else 0

    print("清洗规则: 2025-09 起租 + 时间完整 + 0 < 时长 <= 24h + 起点在 bbox 内 + 起始站点ID/名非空")
    print(f"保留记录: {fmt_int(clean_rows)}")
    print(f"剔除记录: {fmt_int(dropped)} ({fmt_pct(1 - retention)})")
    print("剔除构成: " + ", ".join(f"{k}={fmt_int(v)}" for k, v in drop_reasons.items()))
    print(f"保留率: {fmt_pct(retention)}")
    print(f"其中起终点均可用于OD分析的记录: {fmt_int(int(clean['od_valid'].sum()))}")

    clean["date"] = clean["started_at"].dt.normalize()
    clean["hour"] = clean["started_at"].dt.hour.astype("int8")
    clean["is_member"] = clean["member_casual"].eq("member")
    clean["is_casual"] = clean["member_casual"].eq("casual")
    clean["is_ebike"] = clean["rideable_type"].str.contains("electric", case=False, na=False)
    clean["is_classic"] = clean["rideable_type"].str.contains("classic", case=False, na=False)

    grouped = clean.groupby(
        ["start_station_id", "date", "hour"], observed=True, sort=True
    ).agg(
        start_station_name=("start_station_name", "first"),
        start_lat=("start_lat", "median"),
        start_lng=("start_lng", "median"),
        trip_count=("ride_id", "size"),
        member_count=("is_member", "sum"),
        casual_count=("is_casual", "sum"),
        ebike_count=("is_ebike", "sum"),
        classic_count=("is_classic", "sum"),
        od_valid_count=("od_valid", "sum"),
        avg_duration_min=("duration_min", "mean"),
        unique_end_stations=("end_station_id", "nunique"),
    ).reset_index()

    grouped["date"] = pd.to_datetime(grouped["date"]).dt.date
    for c in (
        "trip_count",
        "member_count",
        "casual_count",
        "ebike_count",
        "classic_count",
        "od_valid_count",
        "unique_end_stations",
    ):
        grouped[c] = grouped[c].astype("int32")
    grouped["hour"] = grouped["hour"].astype("int8")
    grouped["avg_duration_min"] = grouped["avg_duration_min"].astype("float32")
    grouped = grouped[
        [
            "date",
            "hour",
            "start_station_id",
            "start_station_name",
            "start_lat",
            "start_lng",
            "trip_count",
            "member_count",
            "casual_count",
            "ebike_count",
            "classic_count",
            "od_valid_count",
            "avg_duration_min",
            "unique_end_stations",
        ]
    ].sort_values(["date", "hour", "start_station_id"], ignore_index=True)

    if int(grouped["trip_count"].sum()) != clean_rows:
        raise AssertionError("聚合后的 trip_count 总和不等于清洗后记录数")

    out_parquet = args.outdir / "202509_start_station_hour.parquet"
    table = pa.Table.from_pandas(grouped, preserve_index=False)
    date_idx = table.schema.get_field_index("date")
    table = table.set_column(date_idx, "date", pa.array(grouped["date"], type=pa.date32()))
    pq.write_table(table, out_parquet, compression="zstd")

    # Read back: guarantees the delivered file is actually usable.
    check = pd.read_parquet(out_parquet, columns=["trip_count", "date", "hour"])
    if len(check) != len(grouped) or int(check["trip_count"].sum()) != clean_rows:
        raise AssertionError("parquet 回读校验失败")
    size_mb = out_parquet.stat().st_size / 1024**2

    print(f"聚合表行数: {fmt_int(len(grouped))}")
    print(f"聚合表站点数: {fmt_int(grouped['start_station_id'].nunique())}")
    print(f"覆盖日期数: {fmt_int(grouped['date'].nunique())}")
    print(f"trip_count 合计: {fmt_int(int(grouped['trip_count'].sum()))}")
    print(f"已写入并回读校验: {out_parquet} ({size_mb:.1f} MiB)")

    print("\n--- 聚合表前 5 行 ---")
    print(grouped.head(5).to_string(index=False))

    summary = {
        "source_url": "https://s3.amazonaws.com/tripdata/202509-citibike-tripdata.zip",
        "zip_path": str(args.zip.resolve()),
        "zip_size_bytes": args.zip.stat().st_size,
        "csv_in_zip": zip_members,
        "csv_part_count": len(zip_members),
        "raw_rows": raw_rows,
        "columns": raw_columns,
        "analysis_window": "2025-09-01 00:00:00 ~ 2025-10-01 00:00:00 (America/New_York, naive)",
        "started_at_min": str(started_min),
        "started_at_max": str(started_max),
        "ended_at_min": str(ended_min),
        "ended_at_max": str(ended_max),
        "unique_start_station_ids": start_ids,
        "unique_start_station_names": start_names,
        "unique_end_station_ids": end_ids,
        "unique_end_station_names": end_names,
        "duplicate_ride_ids": dup_ride_ids,
        "bbox": NYC_BBOX,
        "checks": checks,
        "inconsistent_start_coordinate_station_ids": inconsistent_coord_ids,
        "outside_examples": outside_examples,
        "cleaning_rule": "started in 2025-09 & time complete & 0<duration<=1440min & start in NYC bbox & start station id/name non-null",
        "drop_reasons": drop_reasons,
        "clean_rows": clean_rows,
        "dropped_rows": dropped,
        "retention_rate": retention,
        "od_ready_rows": int(clean["od_valid"].sum()),
        "station_hour_rows": len(grouped),
        "station_hour_stations": int(grouped["start_station_id"].nunique()),
        "station_hour_dates": int(grouped["date"].nunique()),
        "station_hour_trip_sum": int(grouped["trip_count"].sum()),
        "parquet_path": str(out_parquet.resolve()),
        "parquet_size_bytes": out_parquet.stat().st_size,
        "trip_count_by_type": {
            str(k): int(v) for k, v in df["rideable_type"].value_counts(dropna=False).items()
        },
        "trip_count_by_user": {
            str(k): int(v) for k, v in df["member_casual"].value_counts(dropna=False).items()
        },
    }
    with open(args.report_dir / "analysis_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    with open(args.report_dir / "anomaly_report.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "checks": checks,
                "coordinate_quantiles": quant_rows,
                "outside_examples": outside_examples,
                "inconsistent_start_coordinate_station_ids": inconsistent_coord_ids,
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\n[done] 字段画像: {args.report_dir / 'field_profile.csv'}")
    print(f"[done] 汇总 JSON: {args.report_dir / 'analysis_summary.json'}")
    print(f"[done] 异常 JSON: {args.report_dir / 'anomaly_report.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
