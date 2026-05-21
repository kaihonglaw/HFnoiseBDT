#!/usr/bin/env python3

import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pyarrow as pa
import numpy as np
from pathlib import Path
from tqdm import tqdm

input_path = Path(
    "/vols/cms/khl216/hinvisible_HF_noise_jet_classifier/HFnoiseBDT/data_production_280426/Run3_2024/determination_region/HF_noise/JetMET.parquet"
)

output_path = input_path.parent / "JetMET_sliced.parquet"

def slice_parquet_fraction_streaming(input_path, output_path, fraction=0.2, seed=12345, batch_size=50000):
    rng = np.random.default_rng(seed)

    dataset = ds.dataset(input_path, format="parquet")
    total_rows = dataset.count_rows()

    print(f"Total rows: {total_rows}")
    print(f"Keeping ~{fraction*100:.1f}% of rows")

    writer = None
    rows_written = 0

    # Iterate over batches
    for batch in tqdm(dataset.to_batches(batch_size=batch_size), desc="Processing"):
        n = batch.num_rows

        # Random mask: keep each row with probability = fraction
        mask = rng.random(n) < fraction

        if mask.any():
            filtered = batch.filter(pa.array(mask))

            if writer is None:
                writer = pq.ParquetWriter(output_path, filtered.schema)

            writer.write_table(pa.Table.from_batches([filtered]))
            rows_written += filtered.num_rows

    if writer:
        writer.close()

    print(f"Done. Wrote {rows_written} rows to {output_path}")

if __name__ == "__main__":
    slice_parquet_fraction_streaming(input_path, output_path, fraction=0.2, seed=12345)
