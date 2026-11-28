"""Minimal, runnable Citi Bike 2025-09 field exploration + station-hour table."""
from pathlib import Path
import sys
import urllib.request
import zipfile

import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ModuleNotFoundError:
    vendor = Path(__file__).resolve().parent / "vendor"
    if vendor.exists():
        sys.path.insert(0, str(vendor))
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise SystemExit("缺少 pyarrow，请先运行 pip install pyarrow") from exc

BASE = Path(__file__).resolve().parent
ZIP = BASE / "data" / "202509-citibike-tripdata.zip"
URL = "https://s3.amazonaws.com/tripdata/202509-citibike-tripdata.zip"
OUT = BASE / "data" / "processed" / "202509_start_station_hour_quickstart.parquet"
BBOX = dict(lat_min=40.45, lat_max=41.10, lng_min=-74.35, lng_max=-73.55)


def main() -> None:
    if not ZIP.exists():
        ZIP.parent.mkdir(parents=True, exist_ok=True)
        print("downloading ...")
        urllib.request.urlretrieve(URL, ZIP)

    # 2025 files are split into several CSVs inside one ZIP.
    with zipfile.ZipFile(ZIP) as zf:
        parts = sorted(n for n in zf.namelist() if n.endswith(".csv"))
        frames = []
        for name in parts:
            with zf.open(name) as fh:
                frames.append(
                    pd.read_csv(
                        fh,
                        dtype={
                            "ride_id": "string",
                            "start_station_id": "string",
                            "end_station_id": "string",
                        },
                        parse_dates=["started_at", "ended_at"],
                        low_memory=False,
                    )
                )
        df = pd.concat(frames, ignore_index=True)
    print("files:", parts)
    print("columns:", list(df.columns))
    print("rows:", len(df))

    # 1) Field profile
    profile = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_n": df.isna().sum(),
            "missing_rate": (df.isna().mean() * 100).round(2).astype(str) + "%",
            "n_unique": df.nunique(dropna=True),
        }
    )
    print(profile.to_string())
    profile.to_csv(BASE / "outputs" / "quickstart_profile.csv", encoding="utf-8-sig")

    # 2) Basic counts and time span
    print("started_at:", df.started_at.min(), "~", df.started_at.max())
    print("start stations (id):", df.start_station_id.nunique())
    print("end stations (id):", df.end_station_id.nunique())

    # 3) Coordinate QA
    for side in ("start", "end"):
        lat, lng = df[f"{side}_lat"], df[f"{side}_lng"]
        missing = lat.isna() | lng.isna()
        zero_zero = (lat == 0) & (lng == 0)
        outside = (
            ~missing
            & ~zero_zero
            & (
                ~lat.between(BBOX["lat_min"], BBOX["lat_max"])
                | ~lng.between(BBOX["lng_min"], BBOX["lng_max"])
            )
        )
        print(f"{side}: missing={missing.sum()}, (0,0)={zero_zero.sum()}, outside={outside.sum()}")

    # 4) Clean + aggregate
    df["duration_min"] = (df.ended_at - df.started_at).dt.total_seconds() / 60
    start_ok = (
        df.start_lat.notna()
        & df.start_lng.notna()
        & df.start_lat.between(BBOX["lat_min"], BBOX["lat_max"])
        & df.start_lng.between(BBOX["lng_min"], BBOX["lng_max"])
    )
    in_sep = df.started_at.ge("2025-09-01") & df.started_at.lt("2025-10-01")
    clean = df[
        in_sep
        & start_ok
        & df.duration_min.gt(0)
        & df.duration_min.le(24 * 60)
        & df.start_station_id.notna()
        & df.start_station_name.notna()
    ].copy()
    clean["date"] = clean.started_at.dt.normalize()
    clean["hour"] = clean.started_at.dt.hour.astype("int8")
    clean["is_member"] = clean.member_casual.eq("member")
    clean["is_casual"] = clean.member_casual.eq("casual")
    clean["is_ebike"] = clean.rideable_type.eq("electric_bike")
    clean["is_classic"] = clean.rideable_type.eq("classic_bike")

    table = (
        clean.groupby(["start_station_id", "date", "hour"], observed=True)
        .agg(
            start_station_name=("start_station_name", "first"),
            start_lat=("start_lat", "median"),
            start_lng=("start_lng", "median"),
            trip_count=("ride_id", "size"),
            member_count=("is_member", "sum"),
            casual_count=("is_casual", "sum"),
            ebike_count=("is_ebike", "sum"),
            classic_count=("is_classic", "sum"),
            avg_duration_min=("duration_min", "mean"),
            unique_end_stations=("end_station_id", "nunique"),
        )
        .reset_index()
    )
    table["date"] = table.date.dt.date

    OUT.parent.mkdir(parents=True, exist_ok=True)
    arrow_table = pa.Table.from_pandas(table, preserve_index=False)
    idx = arrow_table.schema.get_field_index("date")
    arrow_table = arrow_table.set_column(idx, "date", pa.array(table.date, type=pa.date32()))
    pq.write_table(arrow_table, OUT, compression="zstd")
    print("clean:", len(clean), "aggregated:", len(table))
    print("trip sum:", int(table.trip_count.sum()), "->", OUT)


if __name__ == "__main__":
    main()
