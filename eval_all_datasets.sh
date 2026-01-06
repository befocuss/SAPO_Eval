#!/bin/bash

# =============================================================================
# 完整评估脚本 - 评估所有数据集
# 所有输出保存到 /opt/mizar 目录下
# =============================================================================

set -euo pipefail

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# 打印函数
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_section() {
    echo ""
    echo "=========================================="
    echo "$1"
    echo "=========================================="
}

# =============================================================================
# 配置参数
# =============================================================================

# 源数据目录（parquet文件）
SOURCE_DATA_DIR="/root/PAPO_eval/data"
SOURCE_ZIP_DIR="/root/PAPO_eval"

# 输出根目录（所有输出保存到这里）
OUTPUT_ROOT="/opt/mizar"

# 数据目录（转换后的JSON和图像）
DATA_DIR="${OUTPUT_ROOT}/data"

# 推理输出目录
INFER_OUTPUT_DIR="${OUTPUT_ROOT}/infer_outputs"

# 评估结果目录
EVAL_OUTPUT_DIR="${OUTPUT_ROOT}/eval_results"

# 模型配置
MODEL_PATH="/root/model/step202_a03"
MODEL_NAME="step202_a03"
TEMPLATE="qwen2_vl"

# 推理配置（使用4卡GPU）
CUDA_VISIBLE_DEVICES=0,1,2,3
ROLLOUT_N=8
# 批次大小：根据GPU显存调整，如果GPU利用率低可以尝试减小（如256或128）
# 较小的批次大小可能提高GPU利用率，但会增加推理时间
BATCH_SIZE=256
MAX_NEW_TOKENS=2048

# 评估配置
ACC_FUNCTION_TYPE="boxed_math"

# 脚本目录（PAPO-Eval目录）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# =============================================================================
# 所有数据集列表
# =============================================================================
DATASETS=(
    "hiyouga_geometry3k"
    "AI4Math_MathVerse"
    "AI4Math_MathVerse_vision_dependent"
    "AI4Math_MathVista"
    "BUAADreamer_clevr_count_70k"
    "MMMU_MMMU_Pro"
    "PAPO_MMK12"
    "We_Math"
    "lscpku_LogicVista"
)
# DATASETS=(
#     "hiyouga_geometry3k"
#     "AI4Math_MathVista"
#     "lscpku_LogicVista"
#     "BUAADreamer_clevr_count_70k"
#     "MMMU_MMMU_Pro"
# )

# =============================================================================
# 步骤1: 转换所有数据集（parquet -> JSON）
# =============================================================================
convert_all_datasets() {
    print_section "步骤 1: 转换所有数据集"
    
    # 创建输出目录
    mkdir -p "${DATA_DIR}/papo"
    mkdir -p "${DATA_DIR}/images"
    
    local converted_count=0
    local failed_count=0
    
    for dataset in "${DATASETS[@]}"; do
        print_info "处理数据集: $dataset"
        
        # 检查JSON文件是否已存在
        if [ -f "${DATA_DIR}/papo/${dataset}.json" ]; then
            print_warning "  JSON文件已存在，跳过转换: ${DATA_DIR}/papo/${dataset}.json"
            converted_count=$((converted_count + 1))
            continue
        fi
        
        # 转换数据集
        if python3 "${SCRIPT_DIR}/convert_parquet_to_json.py" \
            --source_dir "${SOURCE_DATA_DIR}" \
            --dataset_name "${dataset}" \
            --output_dir "${DATA_DIR}" 2>&1 | tee /tmp/convert_${dataset}.log; then
            print_success "  $dataset 转换成功"
            converted_count=$((converted_count + 1))
        else
            print_error "  $dataset 转换失败"
            failed_count=$((failed_count + 1))
        fi
        echo ""
    done
    
    print_info "转换完成: 成功 $converted_count 个, 失败 $failed_count 个"
    
    # 检查是否有失败的转换
    if [ $failed_count -gt 0 ]; then
        print_warning "有 $failed_count 个数据集转换失败，将继续处理已转换的数据集"
    fi
}

# =============================================================================
# 步骤2: 运行推理（对每个数据集）
# =============================================================================
run_inference_for_dataset() {
    local dataset=$1
    local jsonl_output="${INFER_OUTPUT_DIR}/${MODEL_NAME}/${dataset}.jsonl"
    
    print_info "开始推理: $dataset"
    print_info "输出路径: $jsonl_output"
    
    # 检查数据集文件是否存在
    local dataset_file="${DATA_DIR}/papo/${dataset}.json"
    if [ ! -f "$dataset_file" ]; then
        print_error "数据集文件不存在: $dataset_file"
        return 1
    fi
    
    # 创建输出目录
    mkdir -p "$(dirname "$jsonl_output")"
    
    # 运行推理（使用4卡GPU进行tensor并行）
    export CUDA_VISIBLE_DEVICES
    
    # 计算数据集大小和预计推理次数
    local dataset_size=$(python3 -c "import json; f=open('$dataset_file'); data=json.load(f); print(len(data))" 2>/dev/null || echo "未知")
    local total_inferences=$((dataset_size * ROLLOUT_N))
    
    print_info "使用GPU: $CUDA_VISIBLE_DEVICES (4卡)"
    print_info "模型路径: $MODEL_PATH"
    print_info "数据集大小: $dataset_size 样本"
    print_info "批次大小: $BATCH_SIZE, 轮次数: $ROLLOUT_N"
    print_info "预计总推理次数: $total_inferences"
    print_info "预计时间: 根据当前速度估算，可能需要数小时..."
    
    if python3 "${SCRIPT_DIR}/papo_eval/run_infer.py" \
        --model_name_or_path "$MODEL_PATH" \
        --template "$TEMPLATE" \
        --cutoff_len 9216 \
        --max_new_tokens "$MAX_NEW_TOKENS" \
        --temperature 1.0 \
        --top_p 1.0 \
        --batch_size "$BATCH_SIZE" \
        --save_every 10 \
        --save_name "$jsonl_output" \
        --dataset "$dataset" \
        --dataset_dir "$DATA_DIR" \
        --loop_n "$ROLLOUT_N" 2>&1 | tee "/tmp/infer_${dataset}.log"; then
        print_success "推理完成: $dataset"
        return 0
    else
        print_error "推理失败: $dataset"
        return 1
    fi
}

# =============================================================================
# 步骤2&3: 推理和评估（对每个数据集依次进行：推理 → 评估 → 下一个）
# =============================================================================
run_evaluation_for_dataset() {
    local dataset=$1
    local jsonl_input="${INFER_OUTPUT_DIR}/${MODEL_NAME}/${dataset}.jsonl"
    local eval_output="${EVAL_OUTPUT_DIR}/${MODEL_NAME}_${dataset}_eval_$(date +%Y%m%d_%H%M%S).json"
    
    print_info "开始评估: $dataset"
    print_info "输入文件: $jsonl_input"
    print_info "输出文件: $eval_output"
    
    # 检查推理结果文件是否存在（如果不存在，说明推理还没有完成）
    if [ ! -f "$jsonl_input" ]; then
        print_error "推理结果文件不存在: $jsonl_input"
        print_error "请先完成推理步骤"
        return 1
    fi
    
    # 创建输出目录
    mkdir -p "$(dirname "$eval_output")"
    
    # 运行评估
    if python3 "${SCRIPT_DIR}/papo_eval/run_eval.py" \
        --jsonl_path "$jsonl_input" \
        --acc_function_type "$ACC_FUNCTION_TYPE" \
        --n_rollout "$ROLLOUT_N" \
        --output_path "$eval_output" 2>&1 | tee "/tmp/eval_${dataset}.log"; then
        print_success "评估完成: $dataset"
        
        # 显示评估结果摘要
        if [ -f "$eval_output" ]; then
            print_info "评估结果摘要:"
            python3 -c "
import json
try:
    with open('$eval_output', 'r') as f:
        data = json.load(f)
    print(f\"  测试样本数: {int(data['total_examples'] / data['n_rollout'])}\")
    print(f\"  总示例数: {data.get('total_examples', 'N/A')}\")
    print(f\"  轮次数: {data.get('n_rollout', 'N/A')}\")
    print(f\"  平均准确率 @ {data.get('n_rollout', 'N/A')}: {data.get('avg_mean_accuracy', 0) * 100:.4f}%\")
except Exception as e:
    print(f\"  无法解析结果: {e}\")
" 2>/dev/null || true
        fi
        return 0
    else
        print_error "评估失败: $dataset"
        return 1
    fi
}

run_inference_and_evaluation() {
    print_section "步骤 2&3: 推理和评估（依次处理每个数据集）"
    
    local infer_count=0
    local infer_failed_count=0
    local eval_count=0
    local eval_failed_count=0
    
    for dataset in "${DATASETS[@]}"; do
        echo ""
        print_info "=========================================="
        print_info "处理数据集: $dataset"
        print_info "=========================================="
        
        # 检查数据集文件是否存在
        if [ ! -f "${DATA_DIR}/papo/${dataset}.json" ]; then
            print_warning "跳过 $dataset: JSON文件不存在"
            continue
        fi
        
        local jsonl_output="${INFER_OUTPUT_DIR}/${MODEL_NAME}/${dataset}.jsonl"
        
        # ========== 推理阶段 ==========
        if [ -f "$jsonl_output" ]; then
            print_warning "跳过推理 $dataset: 推理结果已存在，将直接使用该结果进行评估"
            print_info "  推理结果文件: $jsonl_output"
            print_info "  如需重新推理，请先删除该文件"
        else
            print_info "开始推理: $dataset"
            if run_inference_for_dataset "$dataset"; then
                infer_count=$((infer_count + 1))
                print_success "推理完成: $dataset"
            else
                infer_failed_count=$((infer_failed_count + 1))
                print_error "推理失败: $dataset，跳过评估"
                continue
            fi
        fi
        
        # ========== 评估阶段 ==========
        # 检查推理结果是否存在（如果存在，直接使用该结果进行评估）
        if [ ! -f "$jsonl_output" ]; then
            print_warning "跳过评估 $dataset: 推理结果不存在: $jsonl_output"
            print_info "  请先完成推理步骤"
            continue
        fi
        
        print_info "开始评估: $dataset"
        if run_evaluation_for_dataset "$dataset"; then
            eval_count=$((eval_count + 1))
            print_success "评估完成: $dataset"
        else
            eval_failed_count=$((eval_failed_count + 1))
            print_error "评估失败: $dataset"
        fi
        
        echo ""
    done
    
    print_info "=========================================="
    print_info "处理完成统计"
    print_info "=========================================="
    print_info "推理: 成功 $infer_count 个, 失败 $infer_failed_count 个"
    print_info "评估: 成功 $eval_count 个, 失败 $eval_failed_count 个"
}

# =============================================================================
# 生成总结报告
# =============================================================================
generate_summary() {
    print_section "评估总结报告"
    
    local summary_file="${EVAL_OUTPUT_DIR}/${MODEL_NAME}_summary_$(date +%Y%m%d_%H%M%S).txt"
    
    {
        echo "PAPO 模型评估总结报告"
        echo "生成时间: $(date)"
        echo "模型路径: $MODEL_PATH"
        echo "模型名称: $MODEL_NAME"
        echo ""
        echo "=========================================="
        echo "数据集评估结果"
        echo "=========================================="
        echo ""
        
        for dataset in "${DATASETS[@]}"; do
            local eval_files=$(find "${EVAL_OUTPUT_DIR}" -name "${MODEL_NAME}_${dataset}_eval_*.json" -type f | sort | tail -1)
            
            if [ -n "$eval_files" ] && [ -f "$eval_files" ]; then
                echo "数据集: $dataset"
                python3 -c "
import json
try:
    with open('$eval_files', 'r') as f:
        data = json.load(f)
    print(f\"  测试样本数: {int(data['total_examples'] / data['n_rollout'])}\")
    print(f\"  平均准确率: {data.get('avg_mean_accuracy', 0) * 100:.4f}%\")
    print(f\"  结果文件: $eval_files\")
except Exception as e:
    print(f\"  解析失败: {e}\")
" 2>/dev/null || echo "  无法解析结果文件"
                echo ""
            else
                echo "数据集: $dataset - 未评估或结果不存在"
                echo ""
            fi
        done
        
        echo "=========================================="
        echo "输出目录"
        echo "=========================================="
        echo "数据目录: $DATA_DIR"
        echo "推理输出: $INFER_OUTPUT_DIR/${MODEL_NAME}/"
        echo "评估结果: $EVAL_OUTPUT_DIR/"
        echo ""
    } | tee "$summary_file"
    
    print_success "总结报告已保存到: $summary_file"
}

# =============================================================================
# 主函数
# =============================================================================
main() {
    print_section "PAPO 完整评估流程"
    echo "模型: $MODEL_NAME"
    echo "模型路径: $MODEL_PATH"
    echo "数据集数量: ${#DATASETS[@]}"
    echo "输出根目录: $OUTPUT_ROOT"
    echo "使用GPU: $CUDA_VISIBLE_DEVICES (4卡)"
    echo ""
    echo "⚠️  性能提示:"
    echo "  - ROLLOUT_N=$ROLLOUT_N (每个样本推理${ROLLOUT_N}次，会显著增加推理时间)"
    echo "  - BATCH_SIZE=$BATCH_SIZE (如果GPU利用率低，可以尝试减小批次大小)"
    echo "  - 总共有9个数据集需要处理，预计需要很长时间"
    echo "  - 建议：如果只是快速测试，可以注释掉部分数据集或减小ROLLOUT_N"
    echo ""
    
    # 检查模型路径
    if [ ! -d "$MODEL_PATH" ]; then
        print_error "模型路径不存在: $MODEL_PATH"
        exit 1
    fi
    
    # 检查源数据目录
    if [ ! -d "$SOURCE_DATA_DIR" ]; then
        print_error "源数据目录不存在: $SOURCE_DATA_DIR"
        exit 1
    fi
    
    # 创建所有输出目录
    mkdir -p "$DATA_DIR/papo"
    mkdir -p "$DATA_DIR/images"
    mkdir -p "$INFER_OUTPUT_DIR/${MODEL_NAME}"
    mkdir -p "$EVAL_OUTPUT_DIR"
    
    # 切换到脚本目录
    cd "$SCRIPT_DIR"
    
    # 步骤1: 转换数据集
    convert_all_datasets
    
    # 步骤2&3: 推理和评估（依次处理每个数据集：推理 → 评估 → 下一个）
    run_inference_and_evaluation
    
    # 生成总结报告
    generate_summary
    
    print_section "所有评估完成！"
    print_success "输出目录:"
    print_info "  数据: $DATA_DIR"
    print_info "  推理结果: $INFER_OUTPUT_DIR/${MODEL_NAME}/"
    print_info "  评估结果: $EVAL_OUTPUT_DIR/"
}

# 运行主函数
main "$@"

