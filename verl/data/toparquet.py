import json
import os
import re
import pandas as pd
import datasets
from datasets import Dataset
import argparse

# You can keep your existing HDFS utility imports if needed
# from verl.utils.hdfs_io import copy, makedirs

def extract_box_content(answer_str):
    """Extract content from \box{} in the answer string."""
    box_match = re.search(r'\\box\{(.*?)\}', answer_str)
    if box_match:
        return box_match.group(1)
    return answer_str  # Return original if no box found

def make_map_fn():
    """Process function to transform the input format to the desired output format."""
    
    def process_fn(example):
        question = example.get('question', '')
        response = example.get('response', '')
        answer = example.get('answer', '')
        
        # Extract the answer from the box if present in the answer field
        #final_answer = extract_box_content(answer)
        prompt = "Put the answer in the box with the following format: ANSWER: \\box{yes}" 
        question = question + prompt
        
        data = {
            "data_source": "agent_planning",  # You can change this to your actual data source
            "prompt": [{
                "role": "user",
                "content": question
            }],
            "ability": "reasoning",  # Set this to whatever ability category fits your data
            "reward_model": {
                "style": "rule",
                "ground_truth": answer
            },
            "extra_info": {
                'split': 'train',  # You can determine split based on your input files
                'index': 0  # This would need to be updated with actual indices
            }
        }
        return data

    return process_fn

def jsonl_to_dataset(jsonl_file):
    """Convert a JSONL file to a Hugging Face dataset."""
    data = []
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            try:
                item = json.loads(line)
                item['index'] = i  # Add index to keep track of original position
                data.append(item)
            except json.JSONDecodeError:
                print(f"Error decoding JSON on line {i+1}. Skipping.")
    
    # Convert to Dataset
    dataset = Dataset.from_pandas(pd.DataFrame(data))
    return dataset

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_file', required=True, help='Path to input JSONL file')
    parser.add_argument('--output_dir', required=True, help='Directory to save output parquet files')
    parser.add_argument('--split', default='train', help='Dataset split (train/test/val)')
    parser.add_argument('--hdfs_dir', default=None, help='HDFS directory for copying (optional)')

    args = parser.parse_args()

    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load JSONL file into dataset
    dataset = jsonl_to_dataset(args.input_file)
    
    # Apply transformation
    transform_fn = make_map_fn()
    dataset = dataset.map(function=transform_fn)
    
    # Save to parquet
    output_file = os.path.join(args.output_dir, f"{args.split}.parquet")
    dataset.to_parquet(output_file)
    print(f"Saved dataset to {output_file}")
    
    # Copy to HDFS if specified
    if args.hdfs_dir:
        try:
            from verl.utils.hdfs_io import copy, makedirs
            makedirs(args.hdfs_dir)
            copy(src=args.output_dir, dst=args.hdfs_dir)
            print(f"Copied data to HDFS: {args.hdfs_dir}")
        except ImportError:
            print("HDFS utilities not available. Skipping HDFS copy.")
        except Exception as e:
            print(f"Error copying to HDFS: {e}")