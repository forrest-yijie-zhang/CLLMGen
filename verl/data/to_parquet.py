import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
import os
from typing import Dict, Any, List
import logging
import json

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_math_rl_dataset(dataset_name: str = "ReasoningTransferability/math_rl_48k") -> Dict[str, Any]:
    """加载数据集"""
    logger.info(f"Loading dataset: {dataset_name}")
    try:
        dataset = load_dataset(dataset_name)
        logger.info(f"Successfully loaded dataset with {len(dataset['train'])} examples")
        return dataset
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        raise

def make_map_fn(split: str = "train", data_source: str = "math_rl_48k"):
    """创建映射函数"""
    instruction_following = "Let's think step by step and output the final answer in the \\boxed{}."
    
    def process_fn(example: Dict[str, Any], idx: int) -> Dict[str, Any]:
        question = example.get('question', '')
        answer = example.get('golden_answer', '')  # 直接使用原始答案
        original_data_source = example.get('data_source', 'unknown')
        
        enhanced_question = question + ' ' + instruction_following
        
        # 直接使用原始答案，不做任何处理
        verl_data = {
            "data_source": "AIME",
            "prompt": [{
                "role": "user",
                "content": enhanced_question
            }],
            "ability": "math",
            "reward_model": {
                "style": "rule",
                "ground_truth": answer  # 直接使用原始答案
            },
            "extra_info": {
                'split': split,
                'index': idx,
                'original_data_source': original_data_source,
            }
        }
        
        return verl_data
    
    return process_fn

def convert_to_verl_format(dataset, split: str = "train", data_source: str = "math_rl_48k") -> List[Dict[str, Any]]:
    """转换数据集为VERL格式"""
    logger.info(f"Converting dataset to VERL format...")
    
    data_split = dataset[split]
    map_fn = make_map_fn(split=split, data_source=data_source)
    
    verl_data = []
    failed_conversions = 0
    
    for idx, example in enumerate(data_split):
        try:
            verl_example = map_fn(example, idx)
            verl_data.append(verl_example)
            
            if (idx + 1) % 1000 == 0:
                logger.info(f"Processed {idx + 1}/{len(data_split)} examples")
                
        except Exception as e:
            logger.warning(f"Failed to convert example {idx}: {e}")
            failed_conversions += 1
            continue
    
    logger.info(f"Conversion completed. Successfully converted {len(verl_data)} examples")
    if failed_conversions > 0:
        logger.warning(f"Failed to convert {failed_conversions} examples")
    
    return verl_data

def validate_verl_format(verl_data: List[Dict[str, Any]]) -> bool:
    """验证VERL格式"""
    logger.info("Validating VERL format...")
    
    required_fields = ["data_source", "prompt", "ability", "reward_model", "extra_info"]
    
    for idx, example in enumerate(verl_data[:100]):
        for field in required_fields:
            if field not in example:
                logger.error(f"Missing field '{field}' in example {idx}")
                return False
        
        if not isinstance(example["prompt"], list) or len(example["prompt"]) != 1:
            logger.error(f"Invalid prompt format in example {idx}")
            return False
            
        if example["prompt"][0].get("role") != "user":
            logger.error(f"Invalid prompt role in example {idx}")
            return False
            
        reward_model = example["reward_model"]
        if not isinstance(reward_model, dict) or "ground_truth" not in reward_model:
            logger.error(f"Invalid reward_model format in example {idx}")
            return False
    
    logger.info("VERL format validation passed")
    return True

def save_verl_data(verl_data: List[Dict[str, Any]], output_path: str, format_type: str = "parquet") -> None:
    """保存VERL数据"""
    logger.info(f"Saving {len(verl_data)} examples to {output_path} in {format_type} format")
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    if format_type == "parquet":
        df = pd.DataFrame(verl_data)
        df.to_parquet(output_path, compression='snappy', index=False, engine='pyarrow')
        
    elif format_type == "json":
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(verl_data, f, indent=2, ensure_ascii=False)
            
    elif format_type == "jsonl":
        with open(output_path, 'w', encoding='utf-8') as f:
            for example in verl_data:
                f.write(json.dumps(example, ensure_ascii=False) + '\n')
    else:
        raise ValueError(f"Unsupported format: {format_type}")
    
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    logger.info(f"Successfully saved file ({file_size_mb:.2f} MB)")

def create_verl_metadata(verl_data: List[Dict[str, Any]], metadata_path: str) -> None:
    """创建VERL元数据文件"""
    logger.info(f"Creating VERL metadata file: {metadata_path}")
    
    original_sources = {}
    
    for example in verl_data:
        extra_info = example.get('extra_info', {})
        original_source = extra_info.get('original_data_source', 'unknown')
        original_sources[original_source] = original_sources.get(original_source, 0) + 1
    
    metadata = {
        'verl_format_info': {
            'format_version': '1.0',
            'description': 'Math RL dataset converted to VERL format (clean data, no preprocessing)',
            'total_examples': len(verl_data),
            'data_source': verl_data[0]['data_source'] if verl_data else 'unknown',
            'ability': 'math',
            'reward_model_style': 'rule'
        },
        'original_dataset_info': {
            'name': 'ReasoningTransferability/math_rl_48k',
            'original_sources': original_sources,
            'source_distribution': {k: f"{v} ({v/len(verl_data)*100:.1f}%)" 
                                   for k, v in original_sources.items()}
        },
        'verl_format_schema': {
            'data_source': 'string - Name of the dataset for reward function indexing',
            'prompt': 'list[dict] - HuggingFace chat template format with role and content',
            'ability': 'string - Task category (math)',
            'reward_model': 'dict - Contains style and ground_truth for evaluation',
            'extra_info': 'dict - Additional information about the prompt'
        }
    }
    
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    logger.info("VERL metadata file created successfully")

def main():
    dataset_name = "ReasoningTransferability/math_rl_48k"
    data_source = "math_rl_48k" 
    split = "train"
    output_dir = "./processed_data"
    
    try:
        # 加载数据集
        dataset = load_math_rl_dataset(dataset_name)
        
        # 转换为VERL格式（不做任何数据清洗）
        verl_data = convert_to_verl_format(dataset, split=split, data_source=data_source)
        
        # 验证格式
        if not validate_verl_format(verl_data):
            raise ValueError("VERL format validation failed")
        
        # 保存数据
        save_verl_data(verl_data, f"{output_dir}/math_rl_48k_verl.parquet", "parquet")
        save_verl_data(verl_data, f"{output_dir}/math_rl_48k_verl.jsonl", "jsonl")
        
        # 创建元数据
        create_verl_metadata(verl_data, f"{output_dir}/verl_metadata.json")
        
        # 保存样本数据
        sample_size = min(100, len(verl_data))
        sample_data = verl_data[:sample_size]
        save_verl_data(sample_data, f"{output_dir}/sample_{sample_size}_verl.json", "json")
        
        logger.info("VERL format conversion completed successfully!")
        logger.info(f"Files created:")
        logger.info(f"  - Main dataset (Parquet): {output_dir}/math_rl_48k_verl.parquet")
        logger.info(f"  - Main dataset (JSONL): {output_dir}/math_rl_48k_verl.jsonl")
        logger.info(f"  - Metadata: {output_dir}/verl_metadata.json")
        logger.info(f"  - Sample ({sample_size} examples): {output_dir}/sample_{sample_size}_verl.json")
        
    except Exception as e:
        logger.error(f"Error processing dataset: {e}")
        raise

if __name__ == "__main__":
    main()