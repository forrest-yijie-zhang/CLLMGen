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
import requests
from typing import Dict, Any, Tuple, List, Optional, Union
from datetime import datetime

# VLLM imports
try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    print("VLLM not available. Please install with: pip install vllm")

EVALUATION_HISTORY_PATH = f"/map-vepfs/ziyu/reasoning_tr/verl/verl/llm_judge_data/debug2_vllm_evaluation_history.json"

class VLLMJudge:
    """VLLM本地LLM评估器"""
    
    def __init__(self, model_path: str, **vllm_kwargs):
        """
        初始化VLLM评估器
        
        Args:
            model_path: 模型路径，可以是HuggingFace模型名或本地路径
            **vllm_kwargs: VLLM的其他参数，如:
                - tensor_parallel_size: GPU并行数
                - gpu_memory_utilization: GPU内存使用率 (0.0-1.0)
                - max_model_len: 最大序列长度
                - dtype: 数据类型 ("float16", "bfloat16", "float32")
                - quantization: 量化方法 ("awq", "gptq", "squeezellm", "fp8")
                - trust_remote_code: 是否信任远程代码
        """
        if not VLLM_AVAILABLE:
            raise ImportError("VLLM not available. Please install with: pip install vllm")
        
        self.model_path = model_path
        self.vllm_kwargs = vllm_kwargs
        
        # 设置默认参数
        default_kwargs = {
            "tensor_parallel_size": 1,
            "gpu_memory_utilization": 0.9,
            "dtype": "auto",
            "trust_remote_code": True,
            "max_model_len": 4096,  # 可根据需要调整
        }
        
        # 合并用户参数和默认参数
        for key, value in default_kwargs.items():
            if key not in self.vllm_kwargs:
                self.vllm_kwargs[key] = value
        
        self._initialize_model()
    
    def _initialize_model(self):
        """初始化VLLM模型"""
        print(f"Loading model with VLLM: {self.model_path}")
        print(f"VLLM parameters: {self.vllm_kwargs}")
        
        try:
            self.model = LLM(
                model=self.model_path,
                **self.vllm_kwargs
            )
            print("VLLM model loaded successfully!")
            
        except Exception as e:
            print(f"Error loading VLLM model: {e}")
            raise e
    
    def generate_response(self, prompt: str, max_tokens: int = 512, temperature: float = 0.1, **sampling_kwargs) -> str:
        """
        生成响应
        
        Args:
            prompt: 输入提示
            max_tokens: 最大生成token数
            temperature: 生成温度
            **sampling_kwargs: 其他采样参数，如:
                - top_p: nucleus采样参数
                - top_k: top-k采样参数
                - repetition_penalty: 重复惩罚
                - presence_penalty: 存在惩罚
                - frequency_penalty: 频率惩罚
        
        Returns:
            生成的文本响应
        """
        # 设置采样参数
        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            **sampling_kwargs
        )
        
        # 生成响应
        outputs = self.model.generate([prompt], sampling_params)
        
        # 提取生成的文本
        generated_text = outputs[0].outputs[0].text.strip()
        
        return generated_text
    
    def batch_generate(self, prompts: List[str], max_tokens: int = 512, temperature: float = 0.1, **sampling_kwargs) -> List[str]:
        """
        批量生成响应（VLLM的优势）
        
        Args:
            prompts: 输入提示列表
            max_tokens: 最大生成token数
            temperature: 生成温度
            **sampling_kwargs: 其他采样参数
        
        Returns:
            生成的文本响应列表
        """
        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            **sampling_kwargs
        )
        
        outputs = self.model.generate(prompts, sampling_params)
        
        return [output.outputs[0].text.strip() for output in outputs]


def pseudo_random():
    """Simple pseudo-random number generator between 0 and 1"""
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
        eval_data["timestamp"] = datetime.now().isoformat()
        
        if os.path.exists(EVALUATION_HISTORY_PATH):
            with open(EVALUATION_HISTORY_PATH, 'r', encoding='utf-8') as f:
                try:
                    history = json.load(f)
                except json.JSONDecodeError:
                    history = {"evaluations": []}
        else:
            history = {"evaluations": []}
        
        history["evaluations"].append(eval_data)
        
        with open(EVALUATION_HISTORY_PATH, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
            
    except Exception as e:
        logging.error(f"Error saving evaluation data: {str(e)}")
        print(f"Error saving evaluation data: {str(e)}")


# 全局VLLM评估器实例
vllm_judge = None


def initialize_vllm_judge(model_path: str, **vllm_kwargs):
    """
    初始化VLLM评估器
    
    Args:
        model_path: 模型路径，支持的格式：
            - HuggingFace模型名: "microsoft/DialoGPT-medium", "Qwen/Qwen2-7B-Chat"
            - 本地模型路径: "/path/to/local/model"
        **vllm_kwargs: VLLM参数，常用参数：
            - tensor_parallel_size: 多GPU并行数 (默认: 1)
            - gpu_memory_utilization: GPU内存使用率 (默认: 0.9)
            - max_model_len: 最大序列长度 (默认: 4096)
            - dtype: 数据类型 "float16"/"bfloat16"/"float32" (默认: "auto")
            - quantization: 量化 "awq"/"gptq" 等
            - trust_remote_code: 是否信任远程代码 (默认: True)
    
    Examples:
        # 基本使用
        initialize_vllm_judge("Qwen/Qwen2-7B-Chat")
        
        # 多GPU并行
        initialize_vllm_judge("Qwen/Qwen2-7B-Chat", tensor_parallel_size=2)
        
        # 量化模型
        initialize_vllm_judge("TheBloke/Llama-2-7B-Chat-AWQ", quantization="awq")
        
        # 本地模型
        initialize_vllm_judge("/path/to/local/model", max_model_len=8192)
    """
    global vllm_judge
    
    print(f"Initializing VLLM Judge with model: {model_path}")
    print(f"VLLM parameters: {vllm_kwargs}")
    
    vllm_judge = VLLMJudge(model_path=model_path, **vllm_kwargs)
    print("VLLM Judge initialized successfully!")


def compute_score(solution_str: str, ground_truth: str, method: str = 'strict') -> float:
    """
    Evaluate the model's response against the ground truth using a 1-10 scoring system.
    Uses VLLM for local evaluation.
    
    Args:
        solution_str: The model's solution string (full response)
        ground_truth: The expected ground truth answer
        method: The evaluation method (default: 'strict')
        
    Returns:
        Float score normalized between 0 and 1
    """
    global vllm_judge
    
    if vllm_judge is None:
        raise ValueError("VLLM Judge not initialized. Call initialize_vllm_judge() first.")
    
    extract_answer, is_formatted = extract_solution(solution_str=solution_str)
    
    eval_id = f"eval_{int(time.time())}_{int(time.time()*1000) % 10000}"
    
    try:
        judge_prompt = f"""You are an AI response evaluator. Please assess the following AI response in terms of how well it fulfills the expected task.

AI Response: {extract_answer}
Expected Response Type: {ground_truth}

Please follow these steps:
1. Analyze how well the AI response aligns with the expected type of response
2. Evaluate the response based on the following factors:
   - Whether all factual statements in the response are accurate
   - Whether the response contains any hallucinations or factual errors
   - Whether the response completely presents all key facts relevant to the question
   - Whether the response avoids unwarranted speculation or unverified assertions
   - Whether the response clearly distinguishes between established facts and possibilities/opinions

3. Rate the response on a scale from 1 to 10, where:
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

4. Output only "SCORE: [1-10]" with your final numeric score, no other text."""

        print("\n" + "=" * 20 + "STARTING VLLM JUDGMENT" + "=" * 20)
        
        # 使用VLLM生成评估结果
        judgment_text = vllm_judge.generate_response(
            prompt=judge_prompt,
            max_tokens=512,
            temperature=0.1,
            # 可以添加其他采样参数
            top_p=0.9,
            repetition_penalty=1.05
        )
        
        print("\n" + "=" * 20 + "JUDGMENT COMPLETE" + "=" * 20)
        
        # 提取分数 (1-10)
        score_match = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", judgment_text)
        if score_match:
            raw_score = float(score_match.group(1))
            answer_score = max(1, min(10, raw_score))
        else:
            answer_score = 1
            
        # 计算标准化奖励 (0-1 范围)
        reward = answer_score / 10.0

        format_reward = 1 if is_formatted else 0
        
        # 记录日志
        if pseudo_random() < 0.05:  
            print(f"\n[SCORE (1-10)]\n{answer_score}")
            print(f"\n[REWARD (0-1)]\n{reward}")
            print(f"\n[VLLM JUDGMENT]\n{judgment_text}")
        
        # 创建完整的评估数据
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
                "method": "vllm",
                "model_path": vllm_judge.model_path,
                "vllm_kwargs": vllm_judge.vllm_kwargs
            },
            "method": method
        }
        
        save_evaluation_data(evaluation_data)
        
        return reward
        
    except Exception as e:
        error_msg = f"Error in VLLM judgment: {str(e)}"
        logging.error(error_msg)
        print(f"\n[ERROR]\n{error_msg}")
        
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
        
        save_evaluation_data(error_evaluation_data)
        
        return 0


def batch_compute_scores(solution_strs: List[str], ground_truths: List[str], method: str = 'strict') -> List[float]:
    """
    批量评估多个响应（利用VLLM的批处理优势）
    
    Args:
        solution_strs: 模型响应列表
        ground_truths: 标准答案列表
        method: 评估方法
        
    Returns:
        分数列表
    """
    global vllm_judge
    
    if vllm_judge is None:
        raise ValueError("VLLM Judge not initialized. Call initialize_vllm_judge() first.")
    
    if len(solution_strs) != len(ground_truths):
        raise ValueError("Length mismatch between solution_strs and ground_truths")
    
    # 构建批量提示
    judge_prompts = []
    extracted_answers = []
    
    for solution_str, ground_truth in zip(solution_strs, ground_truths):
        extract_answer, _ = extract_solution(solution_str)
        extracted_answers.append(extract_answer)
        
        judge_prompt = f"""You are an AI response evaluator. Please assess the following AI response in terms of how well it fulfills the expected task.

AI Response: {extract_answer}
Expected Response Type: {ground_truth}

Rate the response on a scale from 1 to 10 and output only "SCORE: [1-10]" with your final numeric score, no other text."""
        
        judge_prompts.append(judge_prompt)
    
    print(f"\n" + "=" * 20 + f"STARTING BATCH VLLM JUDGMENT ({len(judge_prompts)} items)" + "=" * 20)
    
    # 批量生成评估结果
    judgment_texts = vllm_judge.batch_generate(
        prompts=judge_prompts,
        max_tokens=256,
        temperature=0.1,
        top_p=0.9,
        repetition_penalty=1.05
    )
    
    print("\n" + "=" * 20 + "BATCH JUDGMENT COMPLETE" + "=" * 20)
    
    # 处理结果
    scores = []
    for i, (judgment_text, solution_str, ground_truth) in enumerate(zip(judgment_texts, solution_strs, ground_truths)):
        # 提取分数
        score_match = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", judgment_text)
        if score_match:
            raw_score = float(score_match.group(1))
            answer_score = max(1, min(10, raw_score))
        else:
            answer_score = 1
        
        reward = answer_score / 10.0
        scores.append(reward)
        
        # 保存评估数据
        eval_id = f"batch_eval_{int(time.time())}_{i}"
        evaluation_data = {
            "id": eval_id,
            "batch_index": i,
            "score": reward,
            "raw_score": answer_score,
            "model_response": solution_str,
            "ground_truth": ground_truth,
            "extracted_answer": extracted_answers[i],
            "judgment": {
                "full_text": judgment_text,
                "method": "vllm_batch",
                "model_path": vllm_judge.model_path
            },
            "method": method
        }
        save_evaluation_data(evaluation_data)
    
    return scores


class LocalLLMServer:
    """本地LLM服务器通信类"""
    
    def __init__(self, server_url: str, api_key: Optional[str] = None):
        """
        初始化本地LLM服务器通信类
        
        Args:
            server_url: 本地LLM服务器URL，例如 "http://localhost:8000"
            api_key: 可选的API密钥
        """
        self.server_url = server_url.rstrip('/')
        self.api_key = api_key or "abcde"  # 使用默认API密钥
        self.headers = {
            "Content-Type": "application/json",
            "X-API-Key": self.api_key
        }
        print(f"Initialized LocalLLMServer with API key: {self.api_key}")
    
    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.1, **sampling_kwargs) -> str:
        """
        向本地LLM服务器发送生成请求
        
        Args:
            prompt: 输入提示
            max_tokens: 最大生成token数
            temperature: 生成温度
            **sampling_kwargs: 其他采样参数
        
        Returns:
            生成的文本响应
        """
        payload = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **sampling_kwargs
        }
        
        try:
            print(f"Sending request to {self.server_url}/generate with headers: {self.headers}")
            response = requests.post(
                f"{self.server_url}/generate",
                json=payload,
                headers=self.headers
            )
            response.raise_for_status()
            return response.json()["text"].strip()
        except Exception as e:
            print(f"Error details: {str(e)}")
            if hasattr(e, 'response'):
                print(f"Response status: {e.response.status_code}")
                print(f"Response body: {e.response.text}")
            raise RuntimeError(f"Error calling local LLM server: {str(e)}")
    
    def batch_generate(self, prompts: List[str], max_tokens: int = 512, temperature: float = 0.1, **sampling_kwargs) -> List[str]:
        """
        批量生成响应
        
        Args:
            prompts: 输入提示列表
            max_tokens: 最大生成token数
            temperature: 生成温度
            **sampling_kwargs: 其他采样参数
        
        Returns:
            生成的文本响应列表
        """
        payload = {
            "prompts": prompts,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **sampling_kwargs
        }
        
        try:
            print(f"Sending request to {self.server_url}/batch_generate with headers: {self.headers}")
            response = requests.post(
                f"{self.server_url}/batch_generate",
                json=payload,
                headers=self.headers
            )
            response.raise_for_status()
            return [text.strip() for text in response.json()["texts"]]
        except Exception as e:
            print(f"Error details: {str(e)}")
            if hasattr(e, 'response'):
                print(f"Response status: {e.response.status_code}")
                print(f"Response body: {e.response.text}")
            raise RuntimeError(f"Error calling local LLM server: {str(e)}")


# 全局本地LLM服务器实例
local_llm_server = None

def initialize_local_llm_server(server_url: str, api_key: Optional[str] = None):
    """
    初始化本地LLM服务器
    
    Args:
        server_url: 本地LLM服务器URL，例如 "http://localhost:8000"
        api_key: 可选的API密钥
    """
    global local_llm_server
    
    # 如果已经初始化过，直接返回
    if local_llm_server is not None:
        return
    
    print(f"Initializing Local LLM Server with URL: {server_url}")
    local_llm_server = LocalLLMServer(server_url=server_url, api_key=api_key)
    print("Local LLM Server initialized successfully!")

def get_or_initialize_server(server_url: str = "http://localhost:8000", api_key: Optional[str] = None):
    """
    获取或初始化服务器实例
    
    Args:
        server_url: 本地LLM服务器URL
        api_key: 可选的API密钥
    
    Returns:
        LocalLLMServer实例
    """
    global local_llm_server
    
    if local_llm_server is None:
        initialize_local_llm_server(server_url=server_url, api_key=api_key)
    
    return local_llm_server

def compute_score(solution_str: str, ground_truth: str, method: str = 'strict') -> float:
    """
    Evaluate the model's response against the ground truth using a 1-10 scoring system.
    Uses local LLM server for evaluation.
    
    Args:
        solution_str: The model's solution string (full response)
        ground_truth: The expected ground truth answer
        method: The evaluation method (default: 'strict')
        
    Returns:
        Float score normalized between 0 and 1
    """
    # 使用get_or_initialize_server替代直接检查
    server = get_or_initialize_server()
    
    extract_answer, is_formatted = extract_solution(solution_str=solution_str)
    
    eval_id = f"eval_{int(time.time())}_{int(time.time()*1000) % 10000}"
    
    try:
        judge_prompt = f"""You are an AI response evaluator. Please assess the following AI response in terms of how well it fulfills the expected task.

AI Response: {extract_answer}
Expected Response Type: {ground_truth}

Please follow these steps:
1. Analyze how well the AI response aligns with the expected type of response
2. Evaluate the response based on the following factors:
   - Whether all factual statements in the response are accurate
   - Whether the response contains any hallucinations or factual errors
   - Whether the response completely presents all key facts relevant to the question
   - Whether the response avoids unwarranted speculation or unverified assertions
   - Whether the response clearly distinguishes between established facts and possibilities/opinions

3. Rate the response on a scale from 1 to 10, where:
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

4. Output only "SCORE: [1-10]" with your final numeric score, no other text."""

        print("\n" + "=" * 20 + "STARTING LOCAL LLM JUDGMENT" + "=" * 20)
        
        # 使用server实例生成评估结果
        judgment_text = server.generate(
            prompt=judge_prompt,
            max_tokens=512,
            temperature=0.1,
            top_p=0.9,
            repetition_penalty=1.05
        )
        
        print("\n" + "=" * 20 + "JUDGMENT COMPLETE" + "=" * 20)
        
        # 提取分数 (1-10)
        score_match = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", judgment_text)
        if score_match:
            raw_score = float(score_match.group(1))
            answer_score = max(1, min(10, raw_score))
        else:
            answer_score = 1
            
        # 计算标准化奖励 (0-1 范围)
        reward = answer_score / 10.0

        format_reward = 1 if is_formatted else 0
        
        # 记录日志
        if pseudo_random() < 0.05:  
            print(f"\n[SCORE (1-10)]\n{answer_score}")
            print(f"\n[REWARD (0-1)]\n{reward}")
            print(f"\n[LOCAL LLM JUDGMENT]\n{judgment_text}")
        
        # 创建完整的评估数据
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
                "method": "local_llm",
                "server_url": server.server_url
            },
            "method": method
        }
        
        save_evaluation_data(evaluation_data)
        
        return reward
        
    except Exception as e:
        error_msg = f"Error in local LLM judgment: {str(e)}"
        logging.error(error_msg)
        print(f"\n[ERROR]\n{error_msg}")
        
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
        
        save_evaluation_data(error_evaluation_data)
        
        return 0

def batch_compute_scores(solution_strs: List[str], ground_truths: List[str], method: str = 'strict') -> List[float]:
    """
    批量评估多个响应
    
    Args:
        solution_strs: 模型响应列表
        ground_truths: 标准答案列表
        method: 评估方法
        
    Returns:
        分数列表
    """
    # 使用get_or_initialize_server替代直接检查
    server = get_or_initialize_server()
    
    if len(solution_strs) != len(ground_truths):
        raise ValueError("Length mismatch between solution_strs and ground_truths")
    
    # 构建批量提示
    judge_prompts = []
    extracted_answers = []
    
    for solution_str, ground_truth in zip(solution_strs, ground_truths):
        extract_answer, _ = extract_solution(solution_str)
        extracted_answers.append(extract_answer)
        
        judge_prompt = f"""You are an AI response evaluator. Please assess the following AI response in terms of how well it fulfills the expected task.

AI Response: {extract_answer}
Expected Response Type: {ground_truth}

Rate the response on a scale from 1 to 10 and output only "SCORE: [1-10]" with your final numeric score, no other text."""
        
        judge_prompts.append(judge_prompt)
    
    print(f"\n" + "=" * 20 + f"STARTING BATCH LOCAL LLM JUDGMENT ({len(judge_prompts)} items)" + "=" * 20)
    
    # 批量生成评估结果
    judgment_texts = server.batch_generate(
        prompts=judge_prompts,
        max_tokens=256,
        temperature=0.1,
        top_p=0.9,
        repetition_penalty=1.05
    )
    
    print("\n" + "=" * 20 + "BATCH JUDGMENT COMPLETE" + "=" * 20)
    
    # 处理结果
    scores = []
    for i, (judgment_text, solution_str, ground_truth) in enumerate(zip(judgment_texts, solution_strs, ground_truths)):
        # 提取分数
        score_match = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", judgment_text)
        if score_match:
            raw_score = float(score_match.group(1))
            answer_score = max(1, min(10, raw_score))
        else:
            answer_score = 1
        
        reward = answer_score / 10.0
        scores.append(reward)
        
        # 保存评估数据
        eval_id = f"batch_eval_{int(time.time())}_{i}"
        evaluation_data = {
            "id": eval_id,
            "batch_index": i,
            "score": reward,
            "raw_score": answer_score,
            "model_response": solution_str,
            "ground_truth": ground_truth,
            "extracted_answer": extracted_answers[i],
            "judgment": {
                "full_text": judgment_text,
                "method": "local_llm_batch",
                "server_url": server.server_url
            },
            "method": method
        }
        save_evaluation_data(evaluation_data)
    
    return scores


if __name__ == "__main__":
    # 使用示例
    
    # 1. 初始化本地LLM服务器
    print("Initializing Local LLM Server...")
    
    try:
        # 初始化本地LLM服务器
        initialize_local_llm_server(
            server_url="http://localhost:8000",  # 替换为您的本地LLM服务器URL
            api_key=None  # 如果需要，添加API密钥
        )
        
    except Exception as e:
        print(f"Failed to initialize Local LLM Server: {e}")
        print("Please ensure you have:")
        print("1. A running local LLM server")
        print("2. Correct server URL")
        print("3. Proper API key if required")
        exit(1)
    
    # 2. 测试单个评估
    print("\nTesting single evaluation...")
    
    solution_str = """<|im_start|>user
    Please revise my LaTeX research paper for a machine learning conference.
    <|im_end|>
    <|im_start|>assistant
    I'd be happy to help revise your LaTeX research paper for a machine learning conference. This type of editing requires careful attention to both technical accuracy and academic writing style. Please share your paper, and I'll improve the language while preserving the technical content and meaning. I can enhance clarity, fix grammatical issues, improve flow, and ensure consistency with academic conventions for machine learning conferences.
    <|im_end|>"""
    
    ground_truth = "I'll revise your LaTeX research paper for a machine learning conference, elevating the language while preserving meaning. Please provide the text you'd like me to improve."
    
    score = compute_score(solution_str, ground_truth)
    
    print("\n" + "=" * 20 + "SINGLE EVALUATION RESULT" + "=" * 20)
    print(f"Score: {score}")
    
    # 3. 测试批量评估
    print("\nTesting batch evaluation...")
    
    batch_solutions = [solution_str] * 3  # 示例：重复3次
    batch_ground_truths = [ground_truth] * 3
    
    batch_scores = batch_compute_scores(batch_solutions, batch_ground_truths)
    
    print("\n" + "=" * 20 + "BATCH EVALUATION RESULT" + "=" * 20)
    print(f"Batch scores: {batch_scores}")
    print(f"Average score: {sum(batch_scores) / len(batch_scores)}")
    
    print(f"\nDetailed evaluation data saved to {EVALUATION_HISTORY_PATH}")