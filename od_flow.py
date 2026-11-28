"""Build the September 2025 Citi Bike OD flow table and summary.

Reuses the cleaning functions/constants from analyze.py and reads the 6 raw CSV
parts exactly once. Both the station-hour check and the OD table are derived
from the same `clean` DataFrame.

Run:
    python od_flow.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

# analyze.py is guarded by `if __name__ == "__main__"`, so importing is safe.
from analyze import (
    ANALYSIS_END,
    ANALYSIS_START,
    MAX_DURATION_MIN,
    load_data,
    geo_flags,
)

BASE = Path(__file__).resolve().parent
ZIP = BASE / "data" / "202509-citibike-tripdata.zip"
STATION_HOUR = BASE / "data" / "processed" / "202509_start_station_hour.parquet"
OD_OUT = BASE / "data" / "processed" / "202509_od_flow.parquet"
SUMMARY_OUT = BASE / "outputs" / "od_summary.json"
ANALYSIS_SUMMARY = BASE / "outputs" / "analysis_summary.json"

EXPECTED_CLEAN = 5_283_461
EXPECTED_OD = 5_271_840
EXPECTED_INVALID_END = 11_621


def require(condition: bool, message: str, examples: pd.DataFrame | None = None) -> None:
    """Fail loudly, printing the mismatch and sample rows instead of passing."""
    if condition:
        return
    print("\n[ASSERTION FAILED]", message, file=sys.stderr)
    if examples is not None and len(examples):
        print("示例行（前 10 行）:", file=sys.stderr)
        print(examples.head(10).to_string(index=False), file=sys.stderr)
    raise AssertionError(message)


def json_int(value: Any) -> int:
    return int(value)


def station_lookup(flow: pd.DataFrame) -> pd.DataFrame:
    """One name/coordinate per station, using both origin and destination sides."""
    origins = flow[
        ["start_station_id", "start_station_name", "start_lat", "start_lng"]
    ].rename(
        columns={
            "start_station_id": "station_id",
            "start_station_name": "station_name",
            "start_lat": "lat",
            "start_lng": "lng",
        }
    )
    destinations = flow[
        ["end_station_id", "end_station_name", "end_lat", "end_lng"]
    ].rename(
        columns={
            "end_station_id": "station_id",
            "end_station_name": "station_name",
            "end_lat": "lat",
            "end_lng": "lng",
        }
    )
    points = pd.concat([origins, destinations], ignore_index=True)
    return (
        points.groupby("station_id", observed=True)
        .agg(
            station_name=("station_name", "first"),
            lat=("lat", "median"),
            lng=("lng", "median"),
        )
    )


def top_rows(
    frame: pd.DataFrame,
    value_col: str,
    n: int,
    extra_cols: list[str],
) -> list[dict[str, Any]]:
    ordered = frame.sort_values(
        [value_col, "station_id"], ascending=[False, True]
    ).head(n)
    out: list[dict[str, Any]] = []
    for rank, (_, row) in enumerate(ordered.iterrows(), start=1):
        item = {
            "rank": rank,
            "station_id": str(row["station_id"]),
            "station_name": str(row["station_name"]),
            "lat": round(float(row["lat"]), 6),
            "lng": round(float(row["lng"]), 6),
            value_col: json_int(row[value_col]),
        }
        for col in extra_cols:
            item[col] = json_int(row[col])
        out.append(item)
    return out


def main() -> int:
    print("=== 1. 读取原始数据并清洗（只读一次） ===")
    df, parts = load_data(ZIP)
    print(f"[load] {len(parts)} 个 CSV 分片，共 {len(df):,} 行")

    df["duration_min"] = (
        df["ended_at"] - df["started_at"]
    ).dt.total_seconds() / 60.0
    start_geo = geo_flags(df, "start")
    end_geo = geo_flags(df, "end")

    in_window = df["started_at"].ge(ANALYSIS_START) & df["started_at"].lt(ANALYSIS_END)
    clean_mask = (
        in_window
        & df["started_at"].notna()
        & df["ended_at"].notna()
        & df["duration_min"].gt(0)
        & df["duration_min"].le(MAX_DURATION_MIN)
        & start_geo["valid"]
        & df["start_station_id"].notna()
        & df["start_station_name"].notna()
    )
    clean = df.loc[clean_mask].copy()
    clean["hour"] = clean["started_at"].dt.hour.astype("int8")
    print(f"[clean] 起点有效记录: {len(clean):,}")

    # Same clean DataFrame; this reproduces the station-hour table total without
    # reading the raw ZIP again. It is a validation aggregate, not a second ingest.
    station_hour_check = (
        clean.assign(date=clean["started_at"].dt.normalize())
        .groupby(["start_station_id", "date", "hour"], observed=True)
        .size()
        .reset_index(name="trip_count")
    )
    station_hour_sum = int(station_hour_check["trip_count"].sum())
    print(f"[check] 站点-小时表行数: {len(station_hour_check):,}; trip_sum: {station_hour_sum:,}")

    existing_sh = pd.read_parquet(STATION_HOUR, columns=["trip_count"])
    existing_sh_sum = int(existing_sh["trip_count"].sum())
    print(f"[check] 已落盘站点-小时表: {len(existing_sh):,} 行; trip_sum: {existing_sh_sum:,}")

    # 2. OD-valid subset: exactly the analyze.py `od_ready_rows` definition.
    end_ok = (
        end_geo["valid"]
        & df["end_station_id"].notna()
        & df["end_station_name"].notna()
    )
    od_mask = clean_mask & end_ok
    od_clean = df.loc[od_mask].copy()
    od_clean["hour"] = od_clean["started_at"].dt.hour.astype("int8")
    invalid_end = clean.loc[~end_ok.loc[clean.index]]
    print(f"[od] OD 可用记录: {len(od_clean):,}; 终点无效: {len(invalid_end):,}")

    # Some destination IDs lose a trailing zero in the source (e.g. end 5980.1
    # for start 5980.10). Canonicalize only when the zero-padded ID is an actual
    # start station with the same name. This avoids merging legitimate one-decimal
    # stations such as 3576.1 with a non-existent 3576.10.
    start_ids = set(clean["start_station_id"].dropna().astype(str))
    start_names = (
        clean.groupby("start_station_id", observed=True)["start_station_name"]
        .first()
        .astype(str)
        .to_dict()
    )
    end_name_map = (
        od_clean.groupby("end_station_id", observed=True)["end_station_name"]
        .first()
        .astype(str)
        .to_dict()
    )

    def canonical_end_id(end_id: str, end_name: str) -> str:
        end_id = str(end_id)
        if end_id in start_ids:
            return end_id
        if re.fullmatch(r"\d+\.\d", end_id):
            padded = end_id + "0"
            if padded in start_ids and start_names.get(padded) == str(end_name):
                return padded
        return end_id

    end_id_map = {
        end_id: canonical_end_id(end_id, end_name)
        for end_id, end_name in end_name_map.items()
    }
    remapped = {k: v for k, v in end_id_map.items() if k != v}
    od_clean["end_station_id"] = (
        od_clean["end_station_id"].astype(str).map(end_id_map).astype("string")
    )
    print(
        f"[od] 终点 ID 规范化: {len(remapped):,} 个 ID 合并到起始站点 ID "
        f"(例如 {list(remapped.items())[:3]})"
    )

    # 3. Assertions, with explicit mismatch/example output.
    if ANALYSIS_SUMMARY.exists():
        analysis = json.loads(ANALYSIS_SUMMARY.read_text(encoding="utf-8"))
        expected_od = int(analysis["od_ready_rows"])
        expected_clean = int(analysis["clean_rows"])
        expected_sh = int(analysis["station_hour_trip_sum"])
        print(
            f"[expected] analysis_summary: clean={expected_clean:,}, "
            f"od_ready={expected_od:,}, station_hour_sum={expected_sh:,}"
        )
    else:
        expected_od = EXPECTED_OD
        expected_clean = EXPECTED_CLEAN
        expected_sh = EXPECTED_CLEAN

    require(
        expected_od == EXPECTED_OD,
        f"analysis_summary.od_ready_rows={expected_od:,}，期望 {EXPECTED_OD:,}",
    )
    require(
        len(clean) == expected_clean,
        f"clean 行数 {len(clean):,} != analysis_summary.clean_rows {expected_clean:,}; "
        f"差值 {len(clean) - expected_clean:+,}",
        invalid_end.head(10),
    )
    require(
        station_hour_sum == expected_sh,
        f"重算站点-小时 trip_sum={station_hour_sum:,} != expected {expected_sh:,}; "
        f"差值 {station_hour_sum - expected_sh:+,}",
        station_hour_check.head(10),
    )
    require(
        existing_sh_sum == expected_sh,
        f"已落盘站点-小时 trip_sum={existing_sh_sum:,} != expected {expected_sh:,}; "
        f"差值 {existing_sh_sum - expected_sh:+,}",
    )
    require(
        len(od_clean) == expected_od,
        f"OD 可用记录 {len(od_clean):,} != analysis_summary.od_ready_rows {expected_od:,}; "
        f"差值 {len(od_clean) - expected_od:+,}",
        invalid_end.head(10),
    )
    require(
        len(clean) - len(od_clean) == EXPECTED_INVALID_END,
        f"终点无效差值={len(clean) - len(od_clean):,} != {EXPECTED_INVALID_END:,}",
        invalid_end.head(10),
    )

    # 4. Aggregate OD pairs by hour across the whole month.
    od_clean["is_member"] = od_clean["member_casual"].eq("member")
    od_clean["is_casual"] = od_clean["member_casual"].eq("casual")
    od_flow = (
        od_clean.groupby(
            ["start_station_id", "end_station_id", "hour"], observed=True
        )
        .agg(
            start_station_name=("start_station_name", "first"),
            start_lat=("start_lat", "median"),
            start_lng=("start_lng", "median"),
            end_station_name=("end_station_name", "first"),
            end_lat=("end_lat", "median"),
            end_lng=("end_lng", "median"),
            trip_count=("ride_id", "size"),
            member_count=("is_member", "sum"),
            casual_count=("is_casual", "sum"),
        )
        .reset_index()
    )
    od_flow = od_flow[
        [
            "start_station_id",
            "start_station_name",
            "start_lat",
            "start_lng",
            "end_station_id",
            "end_station_name",
            "end_lat",
            "end_lng",
            "hour",
            "trip_count",
            "member_count",
            "casual_count",
        ]
    ]
    for col in ("trip_count", "member_count", "casual_count"):
        od_flow[col] = od_flow[col].astype("int32")
    od_flow["hour"] = od_flow["hour"].astype("int8")
    for col in ("start_station_id", "start_station_name", "start_lat",
                "start_lng", "end_station_id", "end_station_name",
                "end_lat", "end_lng"):
        if col.endswith("_id") or col.endswith("_name"):
            od_flow[col] = od_flow[col].astype("string")
    od_flow = od_flow.sort_values(
        ["hour", "start_station_id", "end_station_id"], ignore_index=True
    )

    od_sum = int(od_flow["trip_count"].sum())
    od_pair_count = int(
        od_flow[["start_station_id", "end_station_id"]].drop_duplicates().shape[0]
    )
    require(
        od_sum == expected_od,
        f"OD trip_count 合计 {od_sum:,} != {expected_od:,}; "
        f"差值 {od_sum - expected_od:+,}",
        od_flow.head(10),
    )
    require(
        od_sum == station_hour_sum - EXPECTED_INVALID_END,
        f"OD trip_count {od_sum:,} != 站点-小时 {station_hour_sum:,} - "
        f"终点无效 {EXPECTED_INVALID_END:,}",
        od_flow.head(10),
    )
    require(
        od_sum == existing_sh_sum - EXPECTED_INVALID_END,
        f"OD trip_count {od_sum:,} != 已落盘站点-小时 {existing_sh_sum:,} - "
        f"终点无效 {EXPECTED_INVALID_END:,}",
        od_flow.head(10),
    )
    print(f"[od] pairs={od_pair_count:,}; rows={len(od_flow):,}; trip_sum={od_sum:,}")

    # 5. Write the requested OD Parquet.
    OD_OUT.parent.mkdir(parents=True, exist_ok=True)
    od_flow.to_parquet(OD_OUT, engine="pyarrow", compression="zstd", index=False)

    # 6. Summary JSON.
    top_flows_by_hour: dict[str, list[dict[str, Any]]] = {}
    for hour, group in od_flow.groupby("hour", observed=True):
        top = group.sort_values(
            ["trip_count", "start_station_id", "end_station_id"],
            ascending=[False, True, True],
        ).head(20)
        top_flows_by_hour[str(int(hour))] = [
            {
                "rank": rank,
                "start_station_id": str(row.start_station_id),
                "start_station_name": str(row.start_station_name),
                "start_lat": round(float(row.start_lat), 6),
                "start_lng": round(float(row.start_lng), 6),
                "end_station_id": str(row.end_station_id),
                "end_station_name": str(row.end_station_name),
                "end_lat": round(float(row.end_lat), 6),
                "end_lng": round(float(row.end_lng), 6),
                "trip_count": json_int(row.trip_count),
            }
            for rank, row in enumerate(top.itertuples(index=False), start=1)
        ]

    lookup = station_lookup(od_flow)

    def peak_net(start_hour: int, end_hour: int, direction: str) -> list[dict[str, Any]]:
        peak = od_flow[od_flow["hour"].between(start_hour, end_hour)]
        outflow = peak.groupby("start_station_id", observed=True)["trip_count"].sum()
        inflow = peak.groupby("end_station_id", observed=True)["trip_count"].sum()
        station_ids = sorted(set(outflow.index) | set(inflow.index))
        stats = pd.DataFrame(index=pd.Index(station_ids, name="station_id"))
        stats["outflow"] = outflow.reindex(stats.index, fill_value=0)
        stats["inflow"] = inflow.reindex(stats.index, fill_value=0)
        stats = stats.join(lookup, how="left")
        stats["net_outflow"] = stats["outflow"] - stats["inflow"]
        stats["net_inflow"] = stats["inflow"] - stats["outflow"]
        value_col = "net_outflow" if direction == "outflow" else "net_inflow"
        return top_rows(
            stats.reset_index(),
            value_col,
            10,
            extra_cols=["outflow", "inflow"],
        )

    summary = {
        "od_pair_count": od_pair_count,
        "total_rows": len(od_flow),
        "trip_sum": od_sum,
        "top_flows_by_hour": top_flows_by_hour,
        "morning_peak_net_outflow_top10": peak_net(7, 9, "outflow"),
        "evening_peak_net_inflow_top10": peak_net(17, 19, "inflow"),
    }
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 7. Read-back validation.
    readback = pd.read_parquet(OD_OUT, columns=["trip_count", "hour"])
    require(
        len(readback) == len(od_flow) and int(readback["trip_count"].sum()) == od_sum,
        "Parquet 回读校验失败",
    )
    print(f"[write] {OD_OUT} ({OD_OUT.stat().st_size / 1024**2:.1f} MiB)")
    print(f"[write] {SUMMARY_OUT}")
    print(
        f"[done] pairs={od_pair_count:,}, rows={len(od_flow):,}, "
        f"trip_sum={od_sum:,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
