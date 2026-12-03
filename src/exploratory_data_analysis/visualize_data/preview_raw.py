# Streams the first 100 rows of dataset_sin_spam.csv in 1 MB chunks via PyArrow (;-delimited, skipping malformed rows, allowing multiline fields),
# normalizes whitespace per non-null field, and prints each row's column values to the console.

from pathlib import Path
import pyarrow.csv as pc

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = (
    PROJECT_ROOT
    / "data"
    / "datasets"
    / "andreapenasmartinez"
    / "bitcoin-twitter-sentiment-dataset-20132023"
    / "versions"
    / "1"
    / "dataset_sin_spam.csv"
)


def preview_first_rows(csv_path: Path = CSV_PATH, n_rows: int = 100) -> None:
    reader = pc.open_csv(
        str(csv_path),
        read_options=pc.ReadOptions(block_size=1 << 20, use_threads=True),
        parse_options=pc.ParseOptions(
            delimiter=";",
            newlines_in_values=True,
            invalid_row_handler=lambda row: "skip",
        ),
    )

    rows_shown = 0
    for batch in reader:
        for row_idx in range(batch.num_rows):
            if rows_shown >= n_rows:
                return

            rows_shown += 1
            print(f"=== Row {rows_shown} ===")
            for col_name in batch.schema.names:
                val = batch[col_name][row_idx].as_py()
                if val is not None:
                    clean_val = " ".join(str(val).split())
                    print(f"  {col_name}: {clean_val}")
            print()


if __name__ == "__main__":
    preview_first_rows(n_rows=100)