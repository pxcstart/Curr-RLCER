export DEBUG_MODE="true"
export CUDA_VISIBLE_DEVICES=0,1,2,3

RUN_NAME="Qwen_Open_sports"  
export LOG_PATH="./model/Stage3/debug_log_$RUN_NAME.txt"
export WANDB_PROJECT=RUN_NAME

export WANDB_MODE=online  
export WANDB_DIR=./model/Stage3/sports

torchrun --nproc_per_node="4" \
    --nnodes="1" \
    --node_rank="0" \
    --master_addr="127.0.0.1" \
    --master_port="12348" \
    ./Stage3_open_rec.py \
    --deepspeed ./config/zero3.json \
    --output_dir ./model/Stage3/sports \
    --model_name_or_path ./model/DPO/sports \
    --dataset_name ./config/Stage3/sports.yaml \
    --max_prompt_length 512 \
    --num_generations 4 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --logging_steps 1 \
    --bf16 \
    --torch_dtype bfloat16 \
    --data_seed 42 \
    --report_to wandb \
    --gradient_checkpointing false \
    --attn_implementation flash_attention_2 \
    --num_train_epochs 1 \
    --run_name $RUN_NAME \
    --save_steps 500 \
    --save_only_model true