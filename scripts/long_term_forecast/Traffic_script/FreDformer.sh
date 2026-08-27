#!/bin/bash
set -ex
#CUDA_VISIBLE_DEVICES=1 python main.py
model=Fre_DiffTransformerv3
gpu=1
# 0.001 512 512 8 4

lrs=(0.001)
d_models=(512)
d_ffs=(512)
n_heads=(8)
e_layers=(4)
pred_lens=(96 192 336 720)

mkdir -p logs

for pred_len in "${pred_lens[@]}"
do
  for d_model in "${d_models[@]}"
  do
    for d_ff in "${d_ffs[@]}"
    do
      for n_head in "${n_heads[@]}"
      do
        for e_layer in "${e_layers[@]}"
        do
          for lr in "${lrs[@]}"
          do
            timestamp=$(date +%m%d_%H%M%S)
            exp_id="traffic_${timestamp}_lr${lr}"

            echo "================================="
            echo "Running $exp_id"
            echo "lr=$lr d_ff=$d_ff n_head=$n_head e_layer=$e_layer pred_len=$pred_len"
            echo "================================="

            CUDA_VISIBLE_DEVICES=$gpu python -u run.py \
            --task_name long_term_forecast \
            --is_training 1 \
            --root_path ./dataset/traffic/ \
            --data_path traffic.csv \
            --model_id $exp_id \
            --model $model \
            --data custom \
            --features M \
            --seq_len 96 \
            --label_len 48 \
            --pred_len $pred_len \
            --e_layers $e_layer \
            --d_layers 1 \
            --factor 3 \
            --enc_in 862 \
            --dec_in 862 \
            --c_out 862 \
            --des Exp \
            --itr 1 \
            --train_epochs 10 \
            --patience 3 \
            --d_model $d_models \
            --learning_rate $lr \
            --d_ff $d_ff \
            --batch_size 16 \
            --individual 0 \
            --n_head $n_head \
            | tee logs/${exp_id}.log
            done
          done
        done
    done
  done
done