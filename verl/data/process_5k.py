import pyarrow.parquet as pq
import pandas as pd
import numpy as np

# Path to your input and output files
input_file = '/map-vepfs/ziyu/reasoning_tr/verl/data/general/train.parquet'
output_file = '/map-vepfs/ziyu/reasoning_tr/verl/data/general/train_5k_random.parquet'

# Read the parquet file
table = pq.read_table(input_file)
df = table.to_pandas()

# Randomly sample 5000 rows
sampled_df = df.sample(n=5000, random_state=42)  # random_state for reproducibility

# Save the sampled dataframe to a new parquet file
sampled_df.to_parquet(output_file, index=False)

print(f"Successfully saved 5,000 randomly sampled rows to {output_file}")
print(f"Original file rows: {len(df)}")
print(f"New file rows: {len(sampled_df)}")