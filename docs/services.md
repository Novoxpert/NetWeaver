
train:
 python src/services/netweaver_train_service.py --latest_month 1 --no_analysis
finetune:
python src/services/netweaver_finetune_service.py --latest_hours 20   --no_analysis
predict
python src/services/netweaver_prediction_service.py --latest_hours 12 --future_steps 10  --no_timestamp