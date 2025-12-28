source /models/miniconda3/bin/activate
conda activate reasoning_transfer
export https_proxy="http://100.64.117.161:3128"
export http_proxy="http://100.64.117.161:3128"
export HF_HOME="/models/huggingface"
export HF_ALLOW_CODE_EVAL="1"

cd //lm-evaluation-harness/

#######################################################################
#                                 MODELS                              #
#######################################################################
models=(
    "/models/huggingface/models/Qwen3-14B"
    "/models/qwen3_14b_distill_32b_5e5_450step"
    "/models/qwen3_14b_distill_32b_5e5_700step"
    "/models/qwen3_14b_distill_32b_5e5"
    "/models/distill-qwen3-235b-step500/converted"
    "/models/distill-qwen3-8b-step500/checkpoint-500"
    "/models/distill-qwen3-235b-step500/checkpoint-500"
    "/models/huggingface/models/Qwen3-8B-Base"
    "/models/huggingface/models/Qwen3-8B"
    "/models/huggingface/models/s1.1-32B"
    "/models/huggingface/models/LIMO"
    "/models/huggingface/models/OpenThinker2-32B"

    "/models/huggingface/models/Qwen2.5-32B"
    "/models/huggingface/models/Llama-3.1-8B"
    "/models/huggingface/models/llama-3.1-8b-math-qwq-n64-rft"
    "/models/huggingface/models/llama-3.1-8b-math-qwq-n64-rft-ppo"

    "/models/huggingface/models/DAPO-Qwen-32B"
    "/models/huggingface/models/OpenThinker-32B"
    "/models/huggingface/models/Qwen2.5-Math-7B"

    "//saves/stage3_7b_baseline/OpenR1-Qwen-7B/stage3_combined_50k"
    "//saves/stage3_7b_baseline/Qwen-2.5-Math-7B-SimpleRL-Zoo_2epoch/stage3_combined_50k"
    "//saves/stage3_7b_baseline/OpenThinker-7B/stage3_combined_50k"
    "//saves/stage3_7b_baseline/OpenThinker2-7B/stage3_combined_50k"
    "/models/huggingface/models/OpenThinker2-7B"
    "/models/huggingface/models/OpenThinker-7B"

    "/models/huggingface/models/Qwen2.5-7B-Instruct"
    "/models/huggingface/models/Qwen2.5-Math-7B-Instruct"
    "/models/huggingface/models/Qwen-2.5-Math-7B-SimpleRL-Zoo"
    "/models/huggingface/models/OpenR1-Qwen-7B"
    "/models/huggingface/models/Bespoke-Stratos-7B"
    "/models/huggingface/models/s1.1-7B"
    "/models/huggingface/models/DeepSeek-R1-Distill-Qwen-7B"

)


tasks=(
    "olympiad"
    "halueval"
    "truthfulqa"
    "ifeval"
    "openbookqa"
    "logiqa"
    "piqa"
    "squadv2"
    "coqa"
    "commonsense_qa"
    "social_iqa"
    "headqa_en"
    "mc_taco"
    "race"
    "sciq"
    "chartqa"
    # "siqa"
)

gpu_num="8"

default_max_model_tokens=32768
default_max_gen_tokens=32768


base_model_args="tensor_parallel_size=$gpu_num,data_parallel_size=1,gpu_memory_utilization=0.85,dtype=bfloat16,enable_thinking=False"
output_path="//lm-evaluation-harness/output/new_distill"
batch_size="auto"

for task in "${tasks[@]}"; do
    for model in "${models[@]}"; do
        echo "Running lm_eval with model: $model, task: $task, run: $run"
        
        if [[ "$model" == *"Qwen2.5-7B-Instruct"* ]] || [[ "$model" == *"Qwen2.5-Math-7B-Instruct"* ]] || [[ "$model" == *"Qwen-2.5-Math-7B-SimpleRL-Zoo"* ]]; then
            max_model_tokens=4096
            max_gen_tokens=4096
        else
            max_model_tokens=$default_max_model_tokens
            max_gen_tokens=$default_max_gen_tokens
        fi
        
        model_args="$base_model_args,max_model_len=$max_model_tokens"
        
        run_output_path="${output_path}_run${run}"
        
        CUDA_VISIBLE_DEVICES=0,1,2,3 lm_eval --model vllm \
            --model_args pretrained=${model},$model_args \
            --gen_kwargs do_sample=True,temperature=0.6,top_p=0.95,max_gen_toks=$max_gen_tokens \
            --tasks "$task" \
            --batch_size "$batch_size" \
            --log_samples \
            --trust_remote_code \
            --apply_chat_template \
            --output_path "$run_output_path"

    done
done
