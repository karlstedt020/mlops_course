# 1. Установить зависимости
pip install -r requirements.txt

# 2. Запустить ML-сервис
python model_service/app.py

# 3. Запустить отправку данных
python data_sender/sender.py --batch-size 500 --train-batches 1