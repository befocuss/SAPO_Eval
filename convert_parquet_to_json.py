#!/usr/bin/env python3
"""
将 parquet 格式的数据集转换为 JSON 格式
"""

import json
import pandas as pd
import argparse
from pathlib import Path
import zipfile
import os
import shutil

def convert_parquet_to_json(parquet_path, output_dir, dataset_name):
    """将 parquet 文件转换为 JSON 格式"""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 读取 parquet 文件
    print(f"读取 parquet 文件: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    
    # 转换为 JSON 格式（列表格式）
    data_list = []
    for idx, row in df.iterrows():
        item = {}
        for col in df.columns:
            value = row[col]
            # 处理 numpy 数组和 pandas Series
            if hasattr(value, 'tolist'):
                item[col] = value.tolist()
            elif hasattr(value, 'item'):
                try:
                    item[col] = value.item()
                except (ValueError, AttributeError):
                    item[col] = value
            else:
                item[col] = value
        
        # 确保 id 字段存在
        if 'id' not in item or item['id'] is None:
            item['id'] = f"test_{idx}"
        data_list.append(item)
    
    # 保存为 JSON
    json_filename = f"{dataset_name}.json"
    json_path = output_dir / json_filename
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data_list, f, ensure_ascii=False, indent=2, default=str)
    
    print(f"✅ 转换完成: {len(data_list)} 条记录保存到 {json_path}")
    return json_path

def extract_images(zip_path, output_dir):
    """解压图像 ZIP 文件"""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"解压图像文件: {zip_path}")
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(output_dir)
        print(f"✅ 解压完成: {output_dir}")
        return output_dir
    except Exception as e:
        print(f"❌ 解压失败: {e}")
        return None

def process_dataset(source_dir, dataset_name, output_dir, extract_images_flag=True):
    """处理单个数据集：转换格式并解压图像"""
    
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    
    # 查找 parquet 文件
    parquet_pattern = f"{dataset_name}-*.parquet"
    parquet_files = list(source_dir.glob(parquet_pattern))
    
    if not parquet_files:
        print(f"❌ 未找到数据集文件: {source_dir}/{parquet_pattern}")
        return False
    
    parquet_file = parquet_files[0]  # 取第一个匹配的文件
    
    # 转换为 JSON
    json_output_dir = output_dir / "papo"
    json_path = convert_parquet_to_json(parquet_file, json_output_dir, dataset_name)
    
    # 解压图像（如果存在 ZIP 文件）
    if extract_images_flag:
        zip_pattern = f"{dataset_name}*images.zip"
        zip_files = list(source_dir.parent.glob(zip_pattern))
        
        if zip_files:
            zip_file = zip_files[0]
            images_output_dir = output_dir / "images"
            extract_images(zip_file, images_output_dir)
            # 删除 ZIP 文件（可选）
            # os.remove(zip_file)
        else:
            print(f"⚠️  未找到图像 ZIP 文件: {zip_pattern}")
    
    return True

def main():
    parser = argparse.ArgumentParser(description='将 parquet 数据集转换为 JSON 格式')
    parser.add_argument('--source_dir', type=str, default='/root/PAPO_eval/data',
                       help='源数据目录（包含 parquet 文件）')
    parser.add_argument('--dataset_name', type=str, required=True,
                       help='数据集名称（例如: hiyouga_geometry3k）')
    parser.add_argument('--output_dir', type=str, default='/opt/mizar/data',
                       help='输出目录')
    parser.add_argument('--no-extract-images', action='store_true',
                       help='不解压图像文件')
    
    args = parser.parse_args()
    
    print(f"处理数据集: {args.dataset_name}")
    print(f"源目录: {args.source_dir}")
    print(f"输出目录: {args.output_dir}")
    
    success = process_dataset(
        args.source_dir,
        args.dataset_name,
        args.output_dir,
        extract_images_flag=not args.no_extract_images
    )
    
    if success:
        print(f"\n✅ 数据集 {args.dataset_name} 处理完成！")
        print(f"JSON 文件: {args.output_dir}/papo/{args.dataset_name}.json")
        if not args.no_extract_images:
            print(f"图像目录: {args.output_dir}/images/")
    else:
        print(f"\n❌ 处理失败")
        return 1
    
    return 0

if __name__ == '__main__':
    exit(main())

