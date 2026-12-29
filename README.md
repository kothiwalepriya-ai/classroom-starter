# Telco churn classroom starter

This kit supports the daily Devloom Learn build-along. The independent workshop remains a separate exercise.

1. [Download from Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), extract the ZIP, and rename `WA_Fn-UseC_-Telco-Customer-Churn.csv` to `Telco-Customer-Churn.csv`. Place it in this folder alongside `train.py` and run Python from here. See [dataset attribution and licensing](DATASET.md).
2. Use Python 3.12. Create and activate a virtual environment, then run:
   ```bash
   python -m pip install -r requirements-dev.txt
   python train.py
   python -m pytest -q
   uvicorn main:app --reload
   ```
3. Open http://127.0.0.1:8000/docs or send the saved example:
   ```bash
   curl http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @frontend/example.json
   ```
4. For Day 4, install `streamlit==1.46.1 gradio==5.35.0 requests`, then run `streamlit run ui.py` or `python demo.py` in a second terminal. Both default to the local API. Set `API_URL` in the process environment to use a different API.
5. For the browser exercise run `python -m http.server 8080 --directory frontend` and open http://localhost:8080. The API allows this origin by default. Set `FRONTEND_ORIGIN` before starting Uvicorn for a different browser origin.

## Day 5: pretrained sentiment analysis (optional)

The churn model remains unchanged. Add a separate English customer feedback classifier using the pretrained [DistilBERT SST-2 model](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) (Apache-2.0). It runs locally on CPU and does not require an API key. Allow several GB of free storage for PyTorch and its cache; the FP32 model weights alone are approximately 268 MB. We recommend 8 GB RAM or more; on 4 GB machines use Colab for the standalone sentiment demo if local inference is too slow. Install only on Day 5.

Stop Uvicorn, keep the virtual environment active, then install PyTorch:

Windows or Linux (CPU wheels):

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```

Apple Silicon Mac:

```bash
python -m pip install torch==2.7.1
```

Then run these commands on either platform:

```bash
python -m pip install -r requirements-sentiment.txt
python sentiment.py
python -m uvicorn main:app --reload
```

The first run of sentiment.py downloads and caches the model, then prints two example results. Allow extra time and internet access on the first run; subsequent inference uses cached weights. If needed, set HF_HUB_OFFLINE=1 in the environment after caching.

Open http://127.0.0.1:8000/docs and test POST /sentiment with:

```json
{"text": "The service is excellent and support is helpful."}
```

The response contains sentiment (POSITIVE or NEGATIVE) and score (0–1). Try a negative or mixed message as well. The score is not a calibrated probability, and the English binary classifier may mislabel mixed feedback. Input is limited to 1,000 characters; longer token sequences are truncated to 512 tokens. Feedback is evaluated separately from the churn probability and never added to the trained churn pipeline.

Open Streamlit with `streamlit run ui.py` in another activated terminal. The new feedback form calls /sentiment. If optional dependencies or model weights are unavailable, the endpoint returns 503 while /predict continues working. The default Day 6 Docker image remains the lightweight churn-only setup; it does not install PyTorch or download model weights.

Run `python -m unittest test_sentiment.py` to check the new endpoint contract with a mocked classifier; run sentiment.py to verify actual model inference.

## API contract

`GET /health` returns `{"status":"ok"}`. `POST /predict` accepts four required keys: `tenure` (non-negative integer months), `MonthlyCharges` (non-negative number), `TotalCharges` (non-negative number or JSON null), and `Contract` (Month-to-month, One year, or Two year). Its response contains `prediction` (Yes or No) and `churn_probability` (0–1 for Yes). A score above 0.5 yields Yes. `POST /batch_predict` takes `{"items":[...]}` with 1–100 customers and returns `{"predictions":[...]}` in request order. Invalid input returns 422.

## Model card

This Logistic Regression pipeline teaches binary classification using four fields available at prediction time. `Churn` is encoded as No = 0, Yes = 1. The split is stratified 80/20 with seed 42. Numeric median imputation and scaling, and categorical one-hot encoding, learn only from the training split. `train.py` prints holdout scores and verifies labels and probabilities after reloading `telco-churn.joblib`.

The verified run used 5,634 training rows and 1,409 held-out rows. Accuracy was 77.86%, precision 60.13%, recall 49.20% and F1 54.12%. The always-No baseline reached 73.46% accuracy and caught zero churners. The confusion matrix was `[[913, 122], [190, 184]]` with actual classes in rows and predicted classes in columns (No, Yes).

The dataset is an IBM classroom sample and the holdout is a random split. Deployment to a real retention workflow would require time-based validation, calibration and review of subgroup performance and intervention costs. Use the artifact you trained locally and match the model dependency versions when serving it.

For the Day 6 Docker lab, train locally first, then run `docker build -t telco-churn-api .` and `docker run --rm -p 8000:8000 telco-churn-api`. Keep credentials outside the build context.
