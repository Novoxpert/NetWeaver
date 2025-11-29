
train:
python -m NetWeaver.src.services.netweaver_train_service --latest_month 1 --no_analysis 
finetune:
python -m NetWeaver.src.services.netweaver_finetune_service --latest_hours 5 --no_analysis
predict:
python -m NetWeaver.src.services.netweaver_prediction_service --latest_hours 12 --future_steps 10  --no_timestamp

python -m NetWeaver.src.services.netweaver_prediction_service --start_time "2025-11-20 10:00:00" --end_time "2025-11-21 10:00:00" --future_steps 5   --no_timestamp

