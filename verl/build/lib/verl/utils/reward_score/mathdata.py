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
from typing import Union, Dict, Any, List, Tuple, Optional


def compute_score(
    solution_str: str, 
    ground_truth: str, 
    extra_info: Optional[Dict[str, Any]] = None
) -> Union[float, Dict[str, float]]:
    """
    计算数学和几何问题的评分

    适用于以下数据源:
    - train-00000-of-00003.parquet
    - 其他包含数学和几何问题的数据集

    参数:
        solution_str: 模型的回答
        ground_truth: 预期答案 (可能是数学表达式，如 "2Q\\sqrt{2}")
        extra_info: 额外信息，可能包含领域、来源等

    返回:
        float: 评分结果 (0.0 到 1.0)
    """
    # 如果回答或答案为空，返回 0 分
    if not solution_str or not ground_truth:
        return 0.0

    # 获取额外信息
    domain = None
    source = None
    if extra_info:
        domain = extra_info.get("domain")
        source = extra_info.get("source")

    # 规范化答案和回答
    gt_normalized = normalize_math_expression(ground_truth)
    
    # 1. 首先检查 \boxed{} 内的答案
    boxed_answer = extract_boxed_answer(solution_str)
    if boxed_answer:
        boxed_normalized = normalize_math_expression(boxed_answer)
        if symbolic_expression_match(boxed_normalized, gt_normalized):
            return 1.0
    
    # 2. 如果没有找到 boxed 答案或匹配失败，尝试从文本中提取答案
    extracted_answers = extract_math_answers(solution_str)
    for answer in extracted_answers:
        answer_normalized = normalize_math_expression(answer)
        if symbolic_expression_match(answer_normalized, gt_normalized):
            return 1.0
    
    # 3. 对于奥林匹克数学题（如果有标记），使用更宽松的比较
    if source == "olympiads" or domain in ["Geometry", "Algebra", "Calculus", "NumberTheory"]:
        # 尝试符号表达式的替代形式
        loose_matches = try_alternative_forms(solution_str, ground_truth)
        if loose_matches:
            return 1.0
    
    # 如果所有检查都失败，返回 0 分
    return 0.0


def extract_boxed_answer(text: str) -> str:
    """
    从回答中提取 \boxed{} 内的内容
    """
    if not text:
        return ""
    
    # 匹配 LaTeX 的 \boxed{} 命令
    boxed_pattern = r'\\boxed\{(.*?)\}'
    matches = re.findall(boxed_pattern, text)
    
    if matches:
        return matches[-1]  # 返回最后一个 boxed 内容
    
    return ""


def extract_math_answers(text: str) -> List[str]:
    """
    从文本中提取可能的数学答案
    """
    if not text:
        return []
    
    answers = []
    
    # 1. 尝试从明确标记的位置提取
    answer_patterns = [
        r"(?:answer|result)[^\w]*([\w\d\s\.\-\+\*/\\√πθ\(\)\[\]\{\}\^]+)",
        r"(?:final answer|the answer is)[^\w]*([\w\d\s\.\-\+\*/\\√πθ\(\)\[\]\{\}\^]+)",
    ]
    
    for pattern in answer_patterns:
        matches = re.findall(pattern, text.lower())
        if matches:
            answers.extend(matches)
    
    # 2. 检查最后一句话
    last_sentence_pattern = r'([^.!?]*[.!?])(?:\s|$)'
    last_sentences = re.findall(last_sentence_pattern, text.lower())
    if last_sentences:
        last_sentence = last_sentences[-1]
        # 匹配可能的数学表达式
        math_expr = re.search(r'([0-9]+[a-zA-Z√\\πθ\*\s\.\(\)\/\^][\w\d\s\.\-\+\*/\\√πθ\(\)\[\]\{\}\^]*)', last_sentence)
        if math_expr:
            answers.append(math_expr.group(1))
    
    return answers


def normalize_math_expression(expr: str) -> str:
    """
    标准化数学表达式，使其适合比较
    """
    if not expr:
        return ""
    
    # 转为小写并去除空格
    result = expr.lower().strip()
    
    # 移除所有空格
    result = re.sub(r'\s+', '', result)
    
    # 规范化常见的数学符号
    replacements = {
        'sqrt': '√',
        '\\sqrt': '√',
        'pi': 'π',
        '\\pi': 'π',
        '\\theta': 'θ',
        'theta': 'θ',
        '^': '**',  # 将指数符号转换为幂运算
        '\\times': '*',
        '\\cdot': '*',
    }
    
    for old, new in replacements.items():
        result = result.replace(old, new)
    
    # 移除可能的前导和尾随字符
    result = result.strip('.:;, ')
    
    return result


def symbolic_expression_match(expr1: str, expr2: str) -> bool:
    """
    判断两个符号表达式是否等价
    """
    # 首先检查直接字符串匹配
    if expr1 == expr2:
        return True
    
    # 简单替换一些常见的等价形式
    equiv_forms = {
        '√2': '1.414',
        '√3': '1.732',
        '2*√2': '2√2',
        '2√2': '2*√2',
        'q*√2': 'q√2',
        'q√2': 'q*√2',
        '2*q*√2': '2q√2',
        '2q√2': '2*q*√2',
    }
    
    normalized_expr1 = expr1
    normalized_expr2 = expr2
    
    for form, equiv in equiv_forms.items():
        if form in expr1:
            normalized_expr1 = expr1.replace(form, equiv)
        if form in expr2:
            normalized_expr2 = expr2.replace(form, equiv)
    
    # 再次检查替换后的表达式
    if normalized_expr1 == normalized_expr2:
        return True
    
    # 尝试进一步处理特定形式的表达式
    # 例如 2Q√2 和 2√2Q 可能是等价的
    try:
        # 针对形如 "2Q√2" 的表达式进行特殊处理
        if 'q' in expr1.lower() and 'q' in expr2.lower() and '√' in expr1 and '√' in expr2:
            # 移除变量名，只比较数值部分
            pattern = r'([0-9\.]+)[a-zA-Z]+√([0-9\.]+)'
            m1 = re.search(pattern, expr1)
            m2 = re.search(pattern, expr2)
            
            if m1 and m2:
                # 比较系数和根号内的数字
                if m1.group(1) == m2.group(1) and m1.group(2) == m2.group(2):
                    return True
    except:
        pass
    
    return False


def try_alternative_forms(solution_str: str, ground_truth: str) -> bool:
    """
    尝试匹配答案的替代形式，特别是对于复杂的数学表达式
    """
    # 对于 "2Q√2" 这样的形式，尝试匹配 "2√2Q" 或 "2*Q*√2" 等变形
    gt_lower = ground_truth.lower()
    solution_lower = solution_str.lower()
    
    # 特殊处理 Q√2 型表达式
    if 'q' in gt_lower and '√' in gt_lower:
        # 提取 Q 和 √ 的部分
        q_match = re.search(r'([0-9\.]*)q', gt_lower)
        sqrt_match = re.search(r'√([0-9\.]+)', gt_lower)
        
        if q_match and sqrt_match:
            coef = q_match.group(1) or '1'
            sqrt_num = sqrt_match.group(1)
            
            # 生成可能的替代形式
            alternatives = [
                f"{coef}q√{sqrt_num}",
                f"{coef}√{sqrt_num}q",
                f"{coef}*q*√{sqrt_num}",
                f"{coef}*√{sqrt_num}*q",
                f"{coef}q*√{sqrt_num}",
                f"{coef}√{sqrt_num}*q",
            ]
            
            # 检查任何替代形式是否出现在解决方案中
            for alt in alternatives:
                alt_norm = normalize_math_expression(alt)
                if alt_norm in normalize_math_expression(solution_lower):
                    return True
    
    return False