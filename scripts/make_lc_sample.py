"""Write the first N *records* of the Lending Club CSV (not lines).

`head -n` can cut a quoted multi-line field in half; this reads with the csv module so every
record in the sample is complete.

    python scripts/make_lc_sample.py data/raw/accepted_2007_to_2018Q4.csv data/raw/loans_sample.csv 100000
"""

from __future__ import annotations

import csv
import sys


def main(src: str, dst: str, n: int) -> None:
    csv.field_size_limit(sys.maxsize)
    with open(src, newline="", encoding="utf-8") as fin, open(dst, "w", newline="", encoding="utf-8") as fout:
        reader, writer = csv.reader(fin), csv.writer(fout)
        writer.writerow(next(reader))
        written = 0
        for row in reader:
            writer.writerow(row)
            written += 1
            if written >= n:
                break
    print(f"wrote {written} records to {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
