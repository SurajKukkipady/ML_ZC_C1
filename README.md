# Student Performance Risk Prediction

## Problem description

Schools need to identify students who may require extra academic support before final outcomes are known. This project uses student demographic and learning-context information to predict whether a student's average exam score will be below 60, which is treated as "at risk."

The result can help educators and support staff prioritize tutoring and check-ins. It is a decision-support tool, not a replacement for teacher judgement.

## Data

The project uses `StudentsPerformance.csv` (1,000 rows), committed in this repository. It contains gender, race/ethnicity, parental education, lunch type, test-preparation status, and three exam scores.

Source: the Kaggle ["Students Performance in Exams" dataset](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams). The target is calculated from the three exam scores:

```text
at_risk = 1 if (math + reading + writing) / 3 < 60
at_risk = 0 otherwise
```

The three exam scores are used only to create the target and are not model features. The API therefore asks for non-outcome characteristics that can be known before an exam.

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Train the model

```bash
python train.py
```

This writes `model.bin` and prints cross-validated validation metrics for several tuned models.

## Explore in a notebook

```bash
jupyter notebook notebook.ipynb
# or
jupyter lab notebook.ipynb
```

The notebook covers cleaning, EDA, target analysis, model comparison, tuning, and permutation feature importance.

## Run the prediction service

```bash
python predict.py
```

The service runs on `http://localhost:9696`.

Example request:

```bash
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "female",
    "race/ethnicity": "group C",
    "parental level of education": "some college",
    "lunch": "standard",
    "test preparation course": "none"
  }'
```

Example response:

```json
{
  "at_risk": true,
  "risk_probability": 0.67
}
```

## Docker

Build and run the container:

```bash
docker build -t student-risk-service .
docker run --rm -p 9696:9696 student-risk-service
```

Health check:

```bash
curl http://localhost:9696/health
```

## Cloud deployment

The Docker image can be deployed to a cloud container platform such as Render, Railway, Google Cloud Run, or Azure Container Apps.

For a generic container platform:

1. Push this repository to GitHub.
2. Create a container-based web service.
3. Build with the repository's `Dockerfile`.
4. Set the listen port to `9696`.
5. Deploy and use `/health` as the health-check path.

For Google Cloud Run from a machine with Google Cloud CLI configured:

```bash
gcloud run deploy student-risk-service \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --port 9696
```

If a public URL is available, test it with:

```bash
curl -X POST https://YOUR-CLOUD-RUN-URL/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"female","race/ethnicity":"group C","parental level of education":"some college","lunch":"standard","test preparation course":"none"}'
```
