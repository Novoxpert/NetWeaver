
train:
python -m NetWeaver.src.services.netweaver_train_service --latest_month 1 --no_analysis 
finetune:
python -m NetWeaver.src.services.netweaver_finetune_service --latest_hours 5 --no_analysis
predict:
python -m NetWeaver.src.netweaver_prediction_service --latest_hours 12 --future_steps 10  --no_timestamp

