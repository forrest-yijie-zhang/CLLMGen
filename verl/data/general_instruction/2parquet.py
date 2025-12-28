import os
import pandas as pd
import json
import numpy as np
from sklearn.model_selection import train_test_split

def json_to_train_test_parquet(json_file, output_dir, test_size=290, random_state=42):
    """
    将JSON文件读取，分割为训练集和测试集，并保存为Parquet格式
    
    参数:
    json_file (str): JSON文件的路径
    output_dir (str): 输出目录
    test_size (int): 测试集大小，默认290
    random_state (int): 随机种子，保证结果可重现
    """
    # 创建输出目录(如果不存在)
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取JSON文件
    print(f"正在读取 {json_file}...")
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 转换为DataFrame
    df = pd.DataFrame(data)
    total_samples = len(df)
    print(f"共读取 {total_samples} 个样本")
    
    # 分割数据集
    if test_size < 1:  # 如果test_size是小数，表示比例
        test_count = int(test_size * total_samples)
    else:  # 否则表示具体样本数
        test_count = test_size
    
    # 确保测试集不超过总样本数
    test_count = min(test_count, total_samples - 1)
    
    # 分割数据集
    train_df, test_df = train_test_split(df, test_size=test_count, random_state=random_state)
    
    print(f"训练集: {len(train_df)} 样本")
    print(f"测试集: {len(test_df)} 样本")
    
    # 保存为Parquet格式
    train_parquet = os.path.join(output_dir, "train.parquet")
    test_parquet = os.path.join(output_dir, "test.parquet")
    
    train_df.to_parquet(train_parquet)
    test_df.to_parquet(test_parquet)
    
    print(f"已保存训练集到: {train_parquet}")
    print(f"已保存测试集到: {test_parquet}")
    
    return train_parquet, test_parquet

# 主程序
if __name__ == "__main__":
    # 设置路径
    json_file = "align_no_instr_sync_parquet_train.json"  # 输入的JSON文件
    output_dir = "./"    # 输出目录
    
    # 分割并转换数据
    train_parquet, test_parquet = json_to_train_test_parquet(
        json_file=json_file, 
        output_dir=output_dir, 
        test_size=290,  # 测试集包含290个样本
        random_state=42  # 随机种子，确保结果可重现
    )
    
    print("数据处理完成！")