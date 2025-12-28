import argparse
import json
from typing import List, Dict
from vllm import LLM, SamplingParams
import os

def load_prompts(prompt_file: str) -> List[str]:
    """Load prompts from a file."""
    with open(prompt_file, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def run_inference(
    model_path: str,
    prompts: List[str],
    output_file: str,
    max_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.95,
    batch_size: int = 32
) -> None:
    """Run inference using vLLM and save results to JSON."""
    # Initialize the model
    llm = LLM(model=model_path)
    
    # Set sampling parameters
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens
    )
    
    # Run inference
    outputs = llm.generate(prompts, sampling_params)
    
    # Prepare results
    results = []
    for prompt, output in zip(prompts, outputs):
        result = {
            "prompt": prompt,
            "response": output.outputs[0].text,
            "tokens": len(output.outputs[0].token_ids)
        }
        results.append(result)
    
    # Save results to JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"Results saved to {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Run batch inference using vLLM")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model")
    parser.add_argument("--prompt_file", type=str, required=True, help="Path to the prompt file")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save the output JSON")
    parser.add_argument("--max_tokens", type=int, default=512, help="Maximum number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.95, help="Top-p sampling parameter")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for inference")
    parser.add_argument("--num_queries", type=int, help="Number of queries to process (optional)")
    
    args = parser.parse_args()
    
    # Load prompts
    prompts = load_prompts(args.prompt_file)
    
    # Limit number of queries if specified
    if args.num_queries is not None:
        prompts = prompts[:args.num_queries]
    
    # Run inference
    run_inference(
        model_path=args.model_path,
        prompts=prompts,
        output_file=args.output_file,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_size=args.batch_size
    )

if __name__ == "__main__":
    main() 