import pandas as pd
import json
import os
from typing import Dict, List, Any

def extract_solution(solution_str: str) -> str:
    """Extract the final boxed solution from a solution string.
    
    This is a placeholder function. You may need to implement the actual
    functionality based on your solution format in the JSON.
    """
    # You would implement boxed solution extraction logic here if needed
    return solution_str

def make_map_fn(split: str):
    """Create a mapping function to process dataset examples.

    Args:
        split: Dataset split name ('train' or 'test')

    Returns:
        Function that processes individual dataset examples
    """
    def process_fn(example: Dict[str, Any], idx: int, instruction: str = None) -> Dict[str, Any]:
        question = example.get('problem', '')
        
        if instruction is None:
            instruction = "Let's think step by step and output the final answer within \\boxed{}."
        
        question = f"{question} {instruction}"
        answer = example.get('answer', '')

        data = {
            "data_source": "AIME",
            "prompt": [{
                "role": "user",
                "content": question
            }],
            "ability": "math",
            "reward_model": {
                "style": "rule",
                "ground_truth": answer
            },
            "extra_info": {
                'split': split,
                'index': idx
            }
        }
        return data
    return process_fn

def convert_json_to_parquet(json_file_path: str, output_dir: str, dataset_name: str = "aime", split: str = "test"):
    """Convert AIME JSON file to parquet format.
    
    Args:
        json_file_path: Path to the JSON file
        output_dir: Directory to save the output parquet file
        dataset_name: Name of the dataset (default: "aime")
        split: Dataset split (default: "test")
    """
    # Make output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Load JSON data
    try:
        with open(json_file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError:
        raise ValueError(f"Invalid JSON format in {json_file_path}")
    except Exception as e:
        raise ValueError(f"Error loading dataset: {str(e)}")
    
    # Process data
    processed_data = []
    process_fn = make_map_fn(split)
    
    for idx, example in enumerate(data):
        processed_example = process_fn(example, idx)
        if processed_example is not None:
            processed_data.append(processed_example)
    
    # Create DataFrame and save as parquet
    df = pd.DataFrame(processed_data)
    output_path = os.path.join(output_dir, f"{dataset_name}.parquet")
    df.to_parquet(output_path)
    
    print(f"Converted {len(processed_data)} records from JSON to Parquet")
    print(f"Saved to: {output_path}")
    
    return output_path

# Example usage
if __name__ == "__main__":
    # Update these paths to match your environment
    json_file_path = "/map-vepfs/ziyu/reasoning_tr/verl/data/aime/aime.json"
    output_dir = "/map-vepfs/ziyu/reasoning_tr/verl/data/aime"
    
    convert_json_to_parquet(
        json_file_path=json_file_path,
        output_dir=output_dir,
        dataset_name="aime",
        split="test"
    )