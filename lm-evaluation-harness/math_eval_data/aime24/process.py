import json

def load_jsonl(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            if line.strip():  # 跳过空行
                data.append(json.loads(line.strip()))  # 解析 JSON 行
    return data

def extract_id_answer(file_path):
    data = load_jsonl(file_path)
    extracted_data = [(item["doc"]["id"], item["doc"]["answer"]) for item in data]
    return extracted_data

def compare_answers(file1, file2):
    data1 = load_jsonl(file1)
    data2 = load_jsonl(file2)
    
    # Convert data1 to dictionary for quick lookup
    answers_dict = {item["doc"]["id"]: item["doc"]["answer"] for item in data1}
    
    total_count = 0
    match_count = 0
    
    for item in data2:
        doc_id = item["id"]
        answer = item["answer"]
        
        if doc_id in answers_dict:
            total_count += 1
            is_match = answers_dict[doc_id] == answer
            if is_match:
                match_count += 1
            print(f"ID: {doc_id}, Expected: {answers_dict[doc_id]}, Found: {answer}, Match: {is_match}")
    
    print(f"Matched: {match_count} / {total_count}")
    return match_count, total_count

def main():
    file1 = "//lm-evaluation-math/scripts/hendrycks_math_nvidia_model_test/__map-vepfs__huggingface__models__Qwen__Qwen2.5-7B-Instruct/samples_AIME_2025-03-11T18-55-13.113887.jsonl"  # Replace with actual file path
    file2 = "//lm-evaluation-math/math_eval_data/aime24/test.jsonl"  # Replace with actual file path

    # Print all ID and answers from file1
    extracted_data = extract_id_answer(file1)
    print("Extracted IDs and Answers from file1:")
    for doc_id, answer in extracted_data:
        print(f"ID: {doc_id}, Answer: {answer}")
    
    print("\nComparing answers...")
    compare_answers(file1, file2)

# Example usage
if __name__ == "__main__":
    main()



# import json

# def load_jsonl(file_path):
#     data = []
#     with open(file_path, 'r', encoding='utf-8') as file:
#         for line in file:
#             if line.strip():  # 跳过空行
#                 data.append(json.loads(line.strip()))  # 解析 JSON 行
#     return data

# def extract_id_answer(file_path):
#     data = load_jsonl(file_path)
#     extracted_data = [(item["id"], item["answer"]) for item in data]
#     return extracted_data

# # 示例使用
# file_path = "//lm-evaluation-math/math_eval_data/aime24/test.jsonl"
# extracted_data = extract_id_answer(file_path)

# for doc_id, answer in extracted_data:
#     print(f"ID: {doc_id}, Answer: {answer}")
# import json

# def load_jsonl(file_path):
#     data = []
#     with open(file_path, 'r', encoding='utf-8') as file:
#         for line in file:
#             if line.strip():  # 跳过空行
#                 data.append(json.loads(line.strip()))  # 解析 JSON 行
#     return data

# def compare_answers(file1, file2):
#     data1 = load_jsonl(file1)
#     data2 = load_jsonl(file2)
    
#     # Convert data1 to dictionary for quick lookup
#     answers_dict = {item["doc"]["id"]: item["doc"]["answer"] for item in data1}
    
#     total_count = 0
#     match_count = 0
    
#     for item in data2:
#         doc_id = item["id"]
#         answer = item["answer"]
        
#         if doc_id in answers_dict:
#             total_count += 1
#             if answers_dict[doc_id] == answer:
#                 match_count += 1
    
#     print(f"Matched: {match_count} / {total_count}")
#     return match_count, total_count

file1 = "//lm-evaluation-math/scripts/hendrycks_math_nvidia_model_test/__map-vepfs__huggingface__models__Qwen__Qwen2.5-Math-1.5B/samples_AIME_2025-03-11T20-28-30.010427.jsonl"  # Replace with actual file path
file2 = "//lm-evaluation-math/math_eval_data/aime24/test.jsonl"  # Replace with actual file path
compare_answers(file1, file2)
