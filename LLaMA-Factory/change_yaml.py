#!/usr/bin/env python3
import os
import sys
import yaml
import re

# Specify the yaml file to modify
yaml_file = 'current_run.yaml'  # Use the copied yaml file

print(f"Modifying YAML file: {yaml_file}")

# Get parameters from environment variables
base_model = os.environ.get('BASE_MODEL')
dataset = os.environ.get('DATASET')
output_dir = os.environ.get('OUTPUT_MODEL_DIR')

print(f"Environment variables:")
print(f"  BASE_MODEL: {base_model}")
print(f"  DATASET: {dataset}")
print(f"  OUTPUT_MODEL_DIR: {output_dir}")

# Read YAML file as text first
try:
    with open(yaml_file, 'r') as f:
        yaml_content = f.read()
except Exception as e:
    print(f"Error reading YAML file {yaml_file}: {e}")
    sys.exit(1)

# Perform direct text substitutions for variables
if base_model:
    yaml_content = re.sub(r'\${model_name_or_path}', base_model, yaml_content)
    yaml_content = re.sub(r'model_name_or_path: .*', f'model_name_or_path: {base_model}', yaml_content)

if dataset:
    yaml_content = re.sub(r'\${dataset}', dataset, yaml_content)
    yaml_content = re.sub(r'dataset: .*', f'dataset: {dataset}', yaml_content)

if output_dir:
    yaml_content = re.sub(r'\${output_dir}', output_dir, yaml_content)
    yaml_content = re.sub(r'output_dir: .*', f'output_dir: {output_dir}', yaml_content)

# For combined datasets, we might want to adjust some parameters
# yaml_content = re.sub(r'num_train_epochs: .*', 'num_train_epochs: 3', yaml_content)
# yaml_content = re.sub(r'max_samples: .*', 'max_samples: 100', yaml_content)

# Parse the modified YAML content to check validity
try:
    config = yaml.safe_load(yaml_content)
except Exception as e:
    print(f"Error parsing modified YAML: {e}")
    sys.exit(1)

# Write back to YAML file
try:
    with open(yaml_file, 'w') as f:
        f.write(yaml_content)
    print(f"Successfully updated {yaml_file}")
except Exception as e:
    print(f"Error writing YAML file {yaml_file}: {e}")
    sys.exit(1)

# Print the first few lines of the modified file for verification
print("First 10 lines of modified YAML file:")
try:
    with open(yaml_file, 'r') as f:
        for i, line in enumerate(f):
            if i < 10:
                print(f"  {line.strip()}")
            else:
                break
except Exception as e:
    print(f"Error reading modified YAML file: {e}")