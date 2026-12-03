# This script streams dataset_sin_spam.csv in 64 MB chunks with PyArrow (;-delimited, skipping malformed rows,
# allowing newlines inside fields), selects date, username, and text as strings, filters rows from years 2021 to 2023,
# writes them incrementally to tweets_2021_2023.parquet, and prints the total saved tweet count.

from pathlib import Path
import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.compute as pcmp
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC = (
    PROJECT_ROOT
    / "data"
    / "datasets"
    / "andreapenasmartinez"
    / "bitcoin-twitter-sentiment-dataset-20132023"
    / "versions"
    / "1"
    / "dataset_sin_spam.csv"
)
OUT = PROJECT_ROOT / "data" / "tweets_2021_2023.parquet"

reader = pc.open_csv(
    str(SRC),
    read_options=pc.ReadOptions(block_size=64 << 20, use_threads=True),
    parse_options=pc.ParseOptions(
        delimiter=";",
        newlines_in_values=True,
        invalid_row_handler=lambda row: "skip",
    ),
    convert_options=pc.ConvertOptions(
        include_columns=["date", "username", "text"],
        column_types={"date": pa.string(), "username": pa.string(), "text": pa.string()},
    ),
)

OUT.parent.mkdir(parents=True, exist_ok=True)
writer, total = None, 0
for batch in reader:
    tbl = pa.Table.from_batches([batch])
    year = pcmp.utf8_slice_codeunits(tbl["date"], 0, 4)
    tbl = tbl.filter(
        pcmp.and_(
            pcmp.greater_equal(year, "2021"),
            pcmp.less_equal(year, "2023"),
        )
    )
    if tbl.num_rows == 0:
        continue
    if writer is None:
        writer = pq.ParquetWriter(str(OUT), tbl.schema)
    writer.write_table(tbl)
    total += tbl.num_rows

if writer:
    writer.close()
print("Saved tweets (2021-2023):", total)