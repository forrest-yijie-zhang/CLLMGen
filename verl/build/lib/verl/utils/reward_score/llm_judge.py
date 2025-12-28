# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Import system libraries
import re
import time
import os
import json
import logging
import gc
from typing import Dict, Any, Tuple, List, Optional
from datetime import datetime



from openai import OpenAI

# EVALUATION_HISTORY_PATH = "evaluation_history.json"
# path with timestamp
EVALUATION_HISTORY_PATH = f"/map-vepfs/ziyu/reasoning_tr/verl/verl/llm_judge_data/debug3_qwen3_prompt_evaluation_history.json"

def pseudo_random():
    """Simple pseudo-random number generator between 0 and 1"""
    # Use current timestamp as a source of randomness
    return (time.time() * 1000) % 100 / 100.0

def extract_solution(solution_str: str) -> Tuple[str, bool]:
    """
    Extract the solution from the model's output.
    
    Args:
        solution_str: The full model response string
        
    Returns:
        Tuple containing:
        - The extracted answer
        - Boolean indicating if the answer contains any formatting
    """
    model_output = re.sub(r'^.*?<\|im_start\|>assistant', '<|im_start|>assistant', solution_str, flags=re.DOTALL, count=1)
    stop_words = ["</s>", "<|im_end|>", "<|endoftext|>", "[END]"] 
    for stop_word in stop_words:
        if stop_word in model_output:
            model_output = model_output.split(stop_word)[0].strip()
    
    return model_output, False


def save_evaluation_data(eval_data: Dict[str, Any]):
    """
    Save evaluation data to a JSON file that accumulates all evaluations.
    
    Args:
        eval_data: The evaluation data to save
    """
    try:
        # Add timestamp to the evaluation data
        eval_data["timestamp"] = datetime.now().isoformat()
        
        # Create or load the existing history file
        if os.path.exists(EVALUATION_HISTORY_PATH):
            with open(EVALUATION_HISTORY_PATH, 'r', encoding='utf-8') as f:
                try:
                    history = json.load(f)
                except json.JSONDecodeError:
                    # If the file is corrupted, start fresh
                    history = {"evaluations": []}
        else:
            history = {"evaluations": []}
        
        # Add the new evaluation data
        history["evaluations"].append(eval_data)
        
        # Save the updated history
        with open(EVALUATION_HISTORY_PATH, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
            
        #print(f"Evaluation data saved to {EVALUATION_HISTORY_PATH}")
        
    except Exception as e:
        logging.error(f"Error saving evaluation data: {str(e)}")
        print(f"Error saving evaluation data: {str(e)}")


def compute_score(solution_str: str, ground_truth: str, method: str = 'strict') -> float:
    """
    Evaluate the model's response against the ground truth using a 1-10 scoring system.
    Saves detailed evaluation data to a history file and returns only the score.
    
    Args:
        solution_str: The model's solution string (full response)
        ground_truth: The expected ground truth answer
        method: The evaluation method (default: 'strict')
        
    Returns:
        Float score normalized between 0 and 1
    """
    extract_answer, is_formatted = extract_solution(solution_str=solution_str)
    
    # Create an ID for this evaluation
    eval_id = f"eval_{int(time.time())}_{int(time.time()*1000) % 10000}"
    
    try:
        client = OpenAI(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        
        judge_prompt = f"""You are an AI response evaluator. Please assess the following AI response in terms of how well it fulfills the expected task.

AI Response: {extract_answer}
Expected Response Type: {ground_truth}

Please follow these steps:
1. Analyze how well the AI response aligns with the expected type of response

2. Rate the response on a scale from 1 to 10, where:
- 1-2: Severely Inaccurate
Contains multiple major factual errors or completely fabricated information
Fundamentally misunderstands the nature of the question
Information provided could cause serious misleading

- 3-4: Obviously Inaccurate
Contains obvious factual errors or fabricated content
Core information is wrong and would mislead users
Important details are missing or incorrect

- 5-6: Basically Accurate but Flawed
Main facts are generally correct but contain some errors or significant omissions
Information is incomplete and may affect user understanding
Lacks necessary background information or key details

- 7: Good but Not Perfect
Factual statements are generally accurate with no obvious errors
Information is relatively complete but may lack some details
Overall credible but precision could be improved

- 8: Very Good
Facts are accurate and relatively complete
All important information is covered
Only very minor shortcomings or omissions

- 9: Excellent
All factual statements are completely accurate
Information is comprehensive and precise
May only lack a few minor secondary details

- 10: Perfect
All factual statements are completely accurate without any errors
Comprehensively and precisely presents all relevant key facts
No fabricated or misleading content whatsoever
Both depth and breadth of information reach optimal levels

3. Output only "SCORE: [1-10]" with your final numeric score, no other text.
"""

        #print("\n" + "=" * 20 + "STARTING LLM JUDGMENT" + "=" * 20)
        
        reasoning_content = ""  
        answer_content = ""     
        is_answering = False    
        
        completion = client.chat.completions.create(
            # model="qwq-32b",  
            # model="qwen3-235b-a22b",
            model="qwen3-32b",
            # model="qwen-plus",
            messages=[
                {"role": "system", "content": "You are an AI response evaluator responsible for assessing response quality."},
                {"role": "user", "content": judge_prompt}
            ],
            temperature=0.1,  
            stream=True,
            # extra_body={"enable_thinking": True}, 
        )
        
        
        #print("\n" + "=" * 20 + "REASONING PROCESS" + "=" * 20 + "\n")
        
        for chunk in completion:
            if not hasattr(chunk, 'choices') or not chunk.choices:
                if hasattr(chunk, 'usage'):
                    print("\nUsage:")
                    print(chunk.usage)
                continue
                
            delta = chunk.choices[0].delta
            
            if hasattr(delta, 'reasoning_content') and delta.reasoning_content is not None:
                #print(delta.reasoning_content, end='', flush=True)
                reasoning_content += delta.reasoning_content
            elif hasattr(delta, 'content') and delta.content is not None:
                if delta.content != "" and is_answering is False:
                    #print("\n" + "=" * 20 + "COMPLETE RESPONSE" + "=" * 20 + "\n")
                    is_answering = True
                
                #print(delta.content, end='', flush=True)
                answer_content += delta.content
        
        #print("\n" + "=" * 20 + "JUDGMENT COMPLETE" + "=" * 20)
        
        judgment_text = reasoning_content + answer_content
        
        # Extract score (1-10)
        score_match = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", judgment_text)
        if score_match:
            raw_score = float(score_match.group(1))
            # Ensure score is between 1-10
            answer_score = max(1, min(10, raw_score))
        else:
            answer_score = 1  # Default to lowest score if parsing failed
            
        # Calculate normalized reward (0-1 range)
        reward = answer_score / 10.0

        # Include format information similar to the original code's structure
        format_reward = 1 if is_formatted else 0
        
        # For logging purposes
        if pseudo_random() < 0.05:  
            # print(f"\n[MODEL RESPONSE]\n{solution_str}")
            # print(f"\n[GROUND TRUTH]\n{ground_truth}")
            # print(f"\n[EXTRACTED ANSWER]\n{extract_answer}")
            # print(f"\n[LLM JUDGMENT]\n{judgment_text}")
            print(f"\n[SCORE (1-10)]\n{answer_score}")
            print(f"\n[REWARD (0-1)]\n{reward}")
        
        # Create the complete evaluation data
        evaluation_data = {
            "id": eval_id,
            "score": reward,
            "raw_score": answer_score,
            "is_formatted": format_reward,
            "model_response": solution_str,
            "ground_truth": ground_truth,
            "extracted_answer": extract_answer,
            "judgment": {
                "full_text": judgment_text,
                "reasoning": reasoning_content,
                "answer": answer_content
            },
            "method": method
        }
        
        # Save the evaluation data
        save_evaluation_data(evaluation_data)
        
        # Return only the score
        return reward
        
    except Exception as e:
        error_msg = f"Error in LLM judgment: {str(e)}"
        logging.error(error_msg)
        print(f"\n[ERROR]\n{error_msg}")
        
        # Create error evaluation data
        error_evaluation_data = {
            "id": eval_id,
            "score": 0,
            "error": str(e),
            "model_response": solution_str,
            "ground_truth": ground_truth,
            "method": method,
            "is_formatted": 0,
            "raw_score": 0
        }
        
        # Save the error evaluation data
        save_evaluation_data(error_evaluation_data)
        
        # Return zero score
        return 0


# if __name__ == "__main__":
#     # Example solution string
#     solution_str = """<|im_start|>user
#     Please revise my LaTeX research paper for a machine learning conference.
#     <|im_end|>
#     <|im_start|>assistant
#     I'd be happy to help revise your LaTeX research paper for a machine learning conference. This type of editing requires careful attention to both technical accuracy and academic writing style. Please share your paper, and I'll improve the language while preserving the technical content and meaning. I can enhance clarity, fix grammatical issues, improve flow, and ensure consistency with academic conventions for machine learning conferences.
#     <|im_end|>"""
    
#     # Example ground truth
#     ground_truth = "I'll revise your LaTeX research paper for a machine learning conference, elevating the language while preserving meaning. Please provide the text you'd like me to improve."
    
#     # Perform scoring
#     score = compute_score(solution_str, ground_truth)
    
#     # Print result
#     print("\n" + "=" * 20 + "FINAL RESULT" + "=" * 20)
#     print(f"Score: {score}")
#     print(f"Detailed evaluation data saved to {EVALUATION_HISTORY_PATH}")
