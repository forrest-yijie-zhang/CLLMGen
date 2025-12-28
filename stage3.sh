#!/bin/bash

export HF_HOME="/huggingface"
export https_proxy="http://100.64.117.161:3128"
export http_proxy="http://100.64.117.161:3128"
export BIGCODEBENCH_EVAL_PROXY_URL="https://bigcodebench-evaluator.hf.space"
export HF_ALLOW_CODE_EVAL="1"
export PYTHONPATH="/LLaMA-Factory:$PYTHONPATH"
export WANDB_DISABLED=true

mkdir -p "$COMPASS_DATA_CACHE"
chmod -R 777 "$COMPASS_DATA_CACHE"


BASE_MODELS=(
  "/huggingface/models/Qwen2.5-1.5B"
  "/huggingface/models/Qwen2.5-Math-1.5B"
  "/huggingface/models/DeepSeek-R1-Distill-Qwen-1.5B"
  "/huggingface/models/Qwen2.5-7B-Instruct"
  "/huggingface/models/OpenThinker2-7B"
  "/huggingface/models/OpenThinker-7B"
  "/huggingface/models/Qwen2.5-7B"
  "/huggingface/models/OpenR1-Qwen-7B"
  "/huggingface/models/s1.1-7B"
"/huggingface/models/Qwen3-1.7B-Base"
"/huggingface/models/Llama-3.1-8B"
)

DATASETS=(
  "stage3_combined_50k"

)

run_vllm_eval() {
    local MODEL_NAME="$1"
    local SHORT_DS="$2"
    local OUTPUT_MODEL_DIR="$3"
    local LOG_FILE="$4"
    
    echo "--- vLLM evaluation on [$SHORT_DS] ---" | tee -a "$LOG_FILE"
    cd /lm-evaluation-harness

    conda activate reasoning_transfer

    tasks=(
        "acp_mcq_cot_2shot"
        "halueval"
        "truthfulqa"
        "ifeval"
    )

    gpu_num=4
    max_model_tokens=8192
    max_gen_tokens=8192
    batch_size=8
    eval_output_dir="/lm-evaluation-harness/output/stage3_7b/"
    mkdir -p "$eval_output_dir"
    export HF_ALLOW_CODE_EVAL="1"

    for task in "${tasks[@]}"; do
        echo ">> lm_eval (vllm): model=$MODEL_NAME dataset=$SHORT_DS task=$task" \
            | tee -a "$LOG_FILE"

        CUDA_VISIBLE_DEVICES=0,1,2,3 lm_eval --model vllm \
            --model_args "pretrained=${OUTPUT_MODEL_DIR},tensor_parallel_size=${gpu_num},data_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=${max_model_tokens},dtype=bfloat16" \
            --gen_kwargs "do_sample=True,temperature=0.6,top_p=0.95,max_gen_toks=${max_gen_tokens}" \
            --tasks "$task" \
            --batch_size "$batch_size" \
            --trust_remote_code \
            --apply_chat_template \
            --log_samples \
            --confirm_run_unsafe_code \
            --output_path "${eval_output_dir}/${MODEL_NAME}_${SHORT_DS}_${task}.json" \
            2>&1 | tee -a "$LOG_FILE"
    done
    
    echo "vLLM evaluation completed for $MODEL_NAME on $SHORT_DS" | tee -a "$LOG_FILE"
}

#
for BASE_MODEL in "${BASE_MODELS[@]}"; do
    MODEL_NAME=$(basename "$BASE_MODEL" | tr '/' '_')

    for DATASET in "${DATASETS[@]}"; do
        conda activate llamaf 
        echo "========================================" | tee -a "$LOG_FILE"
        echo ">>> Base model: $BASE_MODEL"            | tee -a "$LOG_FILE"
        echo ">>> Dataset:    $DATASET"               | tee -a "$LOG_FILE"

        if [[ "$DATASET" == *,* ]]; then
            SHORT_DS="combined_dataset"
        else
            SHORT_DS="$DATASET"
        fi

        OUTPUT_MODEL_DIR="/saves/8b_llama/${MODEL_NAME}/${SHORT_DS}/"
        mkdir -p "$OUTPUT_MODEL_DIR"
        export BASE_MODEL="$BASE_MODEL"
        export DATASET="$DATASET"
        export OUTPUT_MODEL_DIR="$OUTPUT_MODEL_DIR"

        # —— Step 1: SFT Training —— #
        echo "--- SFT training on [$SHORT_DS] ---"     | tee -a "$LOG_FILE"
        cd /LLaMA-Factory

        cp sft_1_5b_base.yaml ./base_run.yaml
        python change_seperate_test.py \
            --base_model "$BASE_MODEL" \
            --dataset "$DATASET" \
            --output_dir "$OUTPUT_MODEL_DIR" \
            2>&1 | tee -a "$LOG_FILE"

        FORCE_TORCHRUN=1 llamafactory-cli train base_run.yaml \
            2>&1 | tee -a "$LOG_FILE"


    done
done

echo "All done. Logs at $LOG_FILE" | tee -a "$LOG_FILE"

