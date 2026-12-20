FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY StudentsPerformance.csv train.py predict.py ./

RUN python train.py --data StudentsPerformance.csv --output model.bin

EXPOSE 9696

CMD ["gunicorn", "--bind", "0.0.0.0:9696", "--workers", "2", "predict:app"]
