import streamlit as st
import tempfile
import os
import time
from datetime import datetime

import polars as pl
from yxdb.yxdb_reader import YxdbReader
from yxdb import spatial
import base64


# -------------------------------------------------------------------
# Formatter Functions (top-level → picklable & safe)
# -------------------------------------------------------------------

def fmt_spatial_geojson(v):
    return "" if v is None else spatial.to_geojson(v)

def fmt_spatial_bytes(v):
    if v is None:
        return ""
    if isinstance(v, (bytes, bytearray)):
        return v.decode("latin1", errors="ignore")
    return str(v)

def fmt_skip(v):
    return ""

def fmt_blob_base64(v):
    if v is None:
        return ""
    if isinstance(v, (bytes, bytearray)):
        return base64.b64encode(v).decode("ascii")
    return base64.b64encode(str(v).encode("utf-8", errors="ignore")).decode("ascii")

def fmt_blob_hex(v):
    if v is None:
        return ""
    if isinstance(v, (bytes, bytearray)):
        return v.hex()
    return str(v).encode("utf-8", errors="ignore").hex()

def fmt_blob_bytes(v):
    if v is None:
        return ""
    if isinstance(v, (bytes, bytearray)):
        return v.decode("latin1", errors="ignore")
    return str(v)

def fmt_date(v):
    return "" if v is None else v.isoformat(sep=" ")

def fmt_generic(v):
    return "" if v is None else str(v)


FORMATTER_MAP = {
    "spatial_geojson": fmt_spatial_geojson,
    "spatial_bytes": fmt_spatial_bytes,
    "skip": fmt_skip,
    "blob_base64": fmt_blob_base64,
    "blob_hex": fmt_blob_hex,
    "blob_bytes": fmt_blob_bytes,
    "date": fmt_date,
    "generic": fmt_generic,
}


# -------------------------------------------------------------------
# Build formatter IDs based on metadata
# -------------------------------------------------------------------

def build_formatter_ids(meta_fields, spatial_mode: str, blob_mode: str):
    ids = []

    spatial_key = f"spatial_{spatial_mode}" if f"spatial_{spatial_mode}" in FORMATTER_MAP else "spatial_geojson"
    blob_key = f"blob_{blob_mode}" if f"blob_{blob_mode}" in FORMATTER_MAP else "blob_base64"

    for m in meta_fields:
        dt = getattr(m, "data_type", "")
        if dt == "SpatialObj":
            ids.append(spatial_key if spatial_mode != "skip" else "skip")
        elif dt == "Blob":
            ids.append("skip" if blob_mode == "skip" else blob_key)
        elif dt in ("Date", "DateTime"):
            ids.append("date")
        else:
            ids.append("generic")

    return ids


# -------------------------------------------------------------------
# Core Polars Conversion Engine (No multiprocessing)
# Progress + ETA Supported
# -------------------------------------------------------------------

def convert_yxdb_to_csv_with_progress(
    input_path,
    output_path,
    delimiter,
    spatial_mode,
    blob_mode,
    batch_size,
    progress_bar,
    eta_placeholder,
    status_placeholder
):
    start_time = time.time()

    # ---------------------------
    # PASS 1: Count rows
    # ---------------------------
    reader = YxdbReader(path=input_path)
    total_rows = reader.num_records
    reader.close()

    progress_bar.progress(0)
    eta_placeholder.write("Estimating ETA...")
    status_placeholder.write(f"Total rows: {total_rows:,}")

    # ---------------------------
    # PASS 2: Actual conversion
    # ---------------------------
    reader = YxdbReader(path=input_path)

    fields = reader.list_fields()
    meta = reader._fields
    header = [f.name for f in fields]

    # Build formatter mappings
    formatter_ids = build_formatter_ids(meta, spatial_mode, blob_mode)
    formatters = [FORMATTER_MAP[fid] for fid in formatter_ids]

    next_record = reader.next
    read_index = reader.read_index
    num_fields = len(formatters)

    processed = 0
    first_write = True
    batch = []

    while next_record():
        raw = [read_index(i) for i in range(num_fields)]
        row = [fmt(v) for fmt, v in zip(formatters, raw)]
        batch.append(row)
        processed += 1

        # Write batch
        if len(batch) >= batch_size:
            df = pl.DataFrame(batch, schema=header)
            df.write_csv(
                output_path,
                include_header=first_write,
                separator=delimiter,
                append=not first_write
            )
            first_write = False
            batch.clear()

        # Progress update
        progress = processed / total_rows
        progress_bar.progress(progress)

        elapsed = time.time() - start_time
        if progress > 0:
            eta_seconds = (elapsed / progress) - elapsed
            eta_placeholder.write(f"⏳ ETA: {int(eta_seconds)} seconds")

        status_placeholder.write(f"Processed {processed:,} / {total_rows:,} rows")

    # Final batch
    if batch:
        df = pl.DataFrame(batch, schema=header)
        df.write_csv(
            output_path,
            include_header=first_write,
            separator=delimiter
        )

    reader.close()
    status_placeholder.write("✔ Conversion Complete!")


# -------------------------------------------------------------------
# STREAMLIT UI
# -------------------------------------------------------------------

st.title("🚀 Ultra-Fast YXDB → CSV Converter (Polars, No Multiprocessing)")
st.write("Upload a `.yxdb` file and convert it with **speed**, **stability**, and a **live progress bar** + ETA.")

uploaded_file = st.file_uploader("Upload YXDB file", type=["yxdb"])

if uploaded_file is not None:
    st.success(f"Uploaded: {uploaded_file.name}")

    batch_size = st.number_input("Batch Size", min_value=5000, max_value=200000, value=50000, step=5000)

    if st.button("Start Conversion"):
        # Save input temp file
        temp_in = tempfile.NamedTemporaryFile(delete=False, suffix=".yxdb")
        temp_in.write(uploaded_file.getvalue())
        temp_in.close()

        # Output temp file
        temp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        temp_out.close()

        progress_bar = st.progress(0)
        eta_placeholder = st.empty()
        status_placeholder = st.empty()

        convert_yxdb_to_csv_with_progress(
            input_path=temp_in.name,
            output_path=temp_out.name,
            delimiter=",",
            spatial_mode="geojson",
            blob_mode="base64",
            batch_size=batch_size,
            progress_bar=progress_bar,
            eta_placeholder=eta_placeholder,
            status_placeholder=status_placeholder
        )

        st.success("🎉 Conversion completed successfully!")

        # Download button
        with open(temp_out.name, "rb") as f:
            st.download_button(
                label="⬇ Download CSV File",
                data=f,
                file_name=uploaded_file.name.replace(".yxdb", ".csv"),
                mime="text/csv"
            )

        # Cleanup
        os.remove(temp_in.name)
        os.remove(temp_out.name)
