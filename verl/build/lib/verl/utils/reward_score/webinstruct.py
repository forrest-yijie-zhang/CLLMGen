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

import re
import math
from typing import Union, Dict, Any, List, Tuple


def compute_score(
    solution_str: str, 
    ground_truth: str, 
    extra_info: Dict[str, Any] = None
) -> Union[float, Dict[str, float]]:
    """
    计算 filtered_webinstruct_verified.jsonl 数据源的评分

    该函数检查模型回答是否符合预期答案。它支持多种类型的问题和答案格式：
    1. 选择题 (a, b, c, d)
    2. 布尔题 (True/False)
    3. 数值答案
    4. 文本答案
    5. 数学表达式

    参数:
        solution_str: 模型的回答
        ground_truth: 预期答案
        extra_info: 额外信息，包含答案类型、学科、难度级别等

    返回:
        float: 评分结果 (0.0 到 1.0)
    """
    # 如果回答或答案为空，返回 0 分
    if not solution_str or not ground_truth:
        return 0.0

    # 转换为小写以进行不区分大小写的比较
    solution_lower = solution_str.lower()
    ground_truth_lower = ground_truth.lower().strip()

    # 获取额外信息
    answer_type = None
    ability = None
    if extra_info:
        if "answer_type" in extra_info:
            answer_type = extra_info["answer_type"]
        if "ability" in extra_info:
            ability = extra_info.get("ability")
    
    # 检查是否是数学/物理等需要特殊处理的学科
    is_numeric_subject = ability in ["math", "physics", "chemistry", "geometry"]
    is_multiple_choice = len(ground_truth_lower) == 1 and ground_truth_lower in "abcd"
    is_boolean = answer_type == "Boolean" or (is_multiple_choice and len(ground_truth_lower) == 1 and ground_truth_lower in "ab")
    
    # ---------- 1. 首先检查 \boxed{} 内的答案 ----------
    boxed_pattern = r'\\boxed\{(.*?)\}'
    boxed_matches = re.findall(boxed_pattern, solution_str)
    
    if boxed_matches:
        last_boxed = boxed_matches[-1].strip()  # 使用最后一个 boxed 内容
        
        # 1.1 对于选择题选项 (a, b, c, d)
        if is_multiple_choice:
            if last_boxed.lower().strip() == ground_truth_lower:
                return 1.0
            # 检查 boxed 内是否包含 "answer is [选项]" 格式
            option_pattern = rf"(?:answer|option)[^\w]*({ground_truth_lower})\b"
            if re.search(option_pattern, last_boxed.lower()):
                return 1.0
        
        # 1.2 对于布尔题 (True/False)
        if is_boolean:
            # 如果答案是 a(True) 或 b(False)
            if (ground_truth_lower == "a" and "true" in last_boxed.lower()) or \
               (ground_truth_lower == "b" and "false" in last_boxed.lower()):
                return 1.0
        
        # 1.3 对于数值和数学表达式
        if is_numeric_subject and not is_multiple_choice:
            # 将答案规范化处理
            boxed_normalized = normalize_math_expression(last_boxed)
            gt_normalized = normalize_math_expression(ground_truth)
            
            # 对于数值答案进行比较
            try:
                # 尝试解析为数值进行比较
                if is_numeric_equal(boxed_normalized, gt_normalized):
                    return 1.0
            except:
                # 如果不是数值，那么做字符串比较
                if boxed_normalized == gt_normalized:
                    return 1.0
        
        # 1.4 对于其他类型答案，直接比较
        else:
            if last_boxed.lower().strip() == ground_truth_lower:
                return 1.0
    
    # ---------- 2. 检查文本中的明确答案标记 ----------
    
    # 2.1 对于选择题
    if is_multiple_choice:
        answer_patterns = [
            rf"(?:answer|option)[^\w]*\b{re.escape(ground_truth_lower)}\b",  # "answer is a", "answer: a" 
            rf"final answer[^\w]*\b{re.escape(ground_truth_lower)}\b",  # "final answer is a"
            rf"the answer is[^\w]*\b{re.escape(ground_truth_lower)}\b",  # "the answer is a"
        ]
        
        for pattern in answer_patterns:
            if re.search(pattern, solution_lower):
                return 1.0
    
    # 2.2 对于布尔题
    if is_boolean:
        boolean_value = "true" if ground_truth_lower == "a" else "false"
        boolean_patterns = [
            rf"(?:answer|option)[^\w]*\b{boolean_value}\b",  # "answer is true"
            rf"final answer[^\w]*\b{boolean_value}\b",  # "final answer is true"
            rf"the answer is[^\w]*\b{boolean_value}\b",  # "the answer is true"
        ]
        
        for pattern in boolean_patterns:
            if re.search(pattern, solution_lower):
                return 1.0
    
    # 2.3 对于数值和数学表达式
    if is_numeric_subject and not is_multiple_choice:
        # 尝试从回答中提取数值或表达式
        numeric_answer = extract_numeric_answer(solution_str)
        if numeric_answer:
            gt_normalized = normalize_math_expression(ground_truth)
            try:
                if is_numeric_equal(numeric_answer, gt_normalized):
                    return 1.0
            except:
                if numeric_answer == gt_normalized:
                    return 1.0
    
    # 3. 作为最后的尝试，对于物理/数学/化学题，查找包含单位的答案
    if is_numeric_subject and not is_multiple_choice and not is_boolean:
        # 提取可能包含单位的数值答案
        unit_patterns = [
            r"final answer[^\w]*([\d\.\-\+eE]+\s*[a-zA-Z°/%\^]+)",  # 带单位的数值
            r"the answer is[^\w]*([\d\.\-\+eE]+\s*[a-zA-Z°/%\^]+)",
            r"answer[^\w]*([\d\.\-\+eE]+\s*[a-zA-Z°/%\^]+)",
        ]
        
        for pattern in unit_patterns:
            matches = re.findall(pattern, solution_lower)
            if matches:
                for match in matches:
                    # 归一化处理并比较
                    match_normalized = normalize_math_expression(match)
                    gt_normalized = normalize_math_expression(ground_truth)
                    if match_normalized == gt_normalized:
                        return 1.0
    
    # 如果所有检查都失败，返回 0 分
    return 0.0


def normalize_math_expression(expr: str) -> str:
    """
    归一化数学表达式，去除空格，统一单位等
    """
    if not expr:
        return ""
    
    # 转为小写
    result = expr.lower().strip()
    
    # 移除所有空格
    result = re.sub(r'\s+', '', result)
    
    # 统一常见单位的表示
    unit_replacements = {
        'kilogram': 'kg', 'kg/s': 'kg/s', 'kgs': 'kg/s',
        'meter': 'm', 'metres': 'm', 'meters': 'm',
        'second': 's', 'seconds': 's',
        'minute': 'min', 'minutes': 'min',
        'hour': 'h', 'hours': 'h',
        'newton': 'n', 'newtons': 'n',
        'joule': 'j', 'joules': 'j',
        'watt': 'w', 'watts': 'w',
        'ampere': 'a', 'amperes': 'a', 'amp': 'a', 'amps': 'a',
        'volt': 'v', 'volts': 'v',
        'ohm': 'Ω', 'ohms': 'Ω',
        'celsius': '°c', '°celsius': '°c', 'degreec': '°c', 'degreescelsius': '°c',
        'fahrenheit': '°f', '°fahrenheit': '°f', 'degreef': '°f', 'degreesfahrenheit': '°f',
        'kelvin': 'k', 'kelvins': 'k',
        'mole': 'mol', 'moles': 'mol',
        'gram': 'g', 'grams': 'g',
        'liter': 'l', 'liters': 'l', 'litre': 'l', 'litres': 'l',
    }
    
    for unit, replacement in unit_replacements.items():
        # 替换完整单词
        result = re.sub(rf'\b{unit}\b', replacement, result)
    
    # 处理一些常见的数学符号
    result = result.replace('sqrt', '√')
    result = result.replace('pi', 'π')
    
    # 规范化分数形式 (如 1/2)
    result = re.sub(r'(\d+)/(\d+)', lambda m: str(int(m.group(1))/int(m.group(2))), result)
    
    return result


def extract_numeric_answer(solution_str: str) -> str:
    """
    从回答中提取数值答案
    """
    if not solution_str:
        return ""
    
    # 尝试从 "answer is X" 格式提取
    answer_patterns = [
        r"(?:answer|result)[^\w]*([\d\.\-\+eE]+\s*[a-zA-Z°/%\^]*)",  # 带可选单位的数值
        r"(?:final answer|the answer is)[^\w]*([\d\.\-\+eE]+\s*[a-zA-Z°/%\^]*)",
    ]
    
    for pattern in answer_patterns:
        matches = re.findall(pattern, solution_str.lower())
        if matches:
            return matches[-1].strip()  # 返回最后一个匹配
    
    # 尝试从最后一句话中提取数值
    last_sentence_pattern = r'([^.!?]*[.!?])(?:\s|$)'
    last_sentences = re.findall(last_sentence_pattern, solution_str.lower())
    if last_sentences:
        last_sentence = last_sentences[-1]
        # 查找带单位的数值
        num_with_unit = re.search(r'([\d\.\-\+eE]+\s*[a-zA-Z°/%\^]+)', last_sentence)
        if num_with_unit:
            return num_with_unit.group(1).strip()
        # 查找纯数值
        num_only = re.search(r'([\d\.\-\+eE]+)', last_sentence)
        if num_only:
            return num_only.group(1).strip()
    
    return ""


def is_numeric_equal(value1: str, value2: str, tolerance: float = 1e-6) -> bool:
    """
    检查两个数值是否近似相等
    """
    try:
        # 提取数值部分
        num1 = float(re.search(r'[\d\.\-\+eE]+', value1).group(0))
        num2 = float(re.search(r'[\d\.\-\+eE]+', value2).group(0))
        
        # 检查相对误差
        if abs(num1) < 1e-10 and abs(num2) < 1e-10:  # 处理接近零的情况
            return abs(num1 - num2) < tolerance
        else:
            return abs(num1 - num2) / max(abs(num1), abs(num2)) < tolerance
    except:
        # 如果转换失败，返回False
        return False


def extract_answer_from_solution(solution_str: str) -> str:
    """
    尝试从模型回答中提取答案
    
    参数:
        solution_str: 模型的回答
        
    返回:
        str: 提取出的答案，如果无法提取则返回空字符串
    """
    if not solution_str:
        return ""
        
    solution_lower = solution_str.lower()
    
    # 1. 从 \boxed{} 中提取
    boxed_pattern = r'\\boxed\{(.*?)\}'
    boxed_matches = re.findall(boxed_pattern, solution_str)
    if boxed_matches:
        return boxed_matches[-1].strip()  # 返回最后一个 boxed 内容
    
    # 2. 从明确的答案标记中提取
    answer_patterns = [
        r"answer[^\w]*([\w]+)",  # "answer is a", "answer: a"
        r"answer[^\w]*option[^\w]*([\w]+)",  # "answer is option a"
        r"final answer[^\w]*([\w]+)",  # "final answer is a"
        r"the answer is[^\w]*([\w]+)",  # "the answer is a"
    ]
    
    for pattern in answer_patterns:
        match = re.search(pattern, solution_lower)
        if match:
            return match.group(1).strip()
    
    # 3. 寻找最后一个句子中的 a/b/c/d
    last_sentence_pattern = r'([^.!?]*[.!?])(?:\s|$)'
    last_sentences = re.findall(last_sentence_pattern, solution_lower)
    if last_sentences:
        last_sentence = last_sentences[-1]
        option_match = re.search(r'\b([a-d])\b', last_sentence)
        if option_match:
            return option_match.group(1)
    
    return ""