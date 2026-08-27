# add --individual for DLinear-I
if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi
seq_len=96

python -u run.py \
  --is_training 1 \
  --task_name long_term_forecast \
  --root_path ./dataset/weather \
  --data_path weather.csv \
  --model_id weather_$seq_len'_'96 \
  --model DLinear \
  --data custom \
  --features M \
  --seq_len $seq_len \
  --pred_len 96 \
  --enc_in 21 \
  --des 'Exp' \
  --itr 1 \
  --train_epochs 1 \
  --batch_size 48

#python -u run.py \
#  --is_training 1 \
#  --task_name long_term_forecast \
#  --root_path ./dataset/weather \
#  --data_path weather.csv \
#  --model_id weather_$seq_len'_'192 \
#  --model DLinear \
#  --data custom \
#  --features M \
#  --seq_len $seq_len \
#  --pred_len 192 \
#  --enc_in 21 \
#  --des 'Exp' \
#  --itr 1 \
#  --batch_size 16
#
#python -u run.py \
#  --is_training 1 \
#  --task_name long_term_forecast \
#  --root_path ./dataset/weather \
#  --data_path weather.csv \
#  --model_id weather_$seq_len'_'336 \
#  --model DLinear \
#  --data custom \
#  --features M \
#  --seq_len $seq_len \
#  --pred_len 336 \
#  --enc_in 21 \
#  --des 'Exp' \
#  --itr 1 \
#  --batch_size 16
#
#python -u run.py \
#  --is_training 1 \
#  --task_name long_term_forecast \
#  --root_path ./dataset/weather \
#  --data_path weather.csv \
#  --model_id weather_$seq_len'_'720 \
#  --model DLinear \
#  --data custom \
#  --features M \
#  --seq_len $seq_len \
#  --pred_len 720 \
#  --enc_in 21 \
#  --des 'Exp' \
#  --itr 1 \
#  --batch_size 16
