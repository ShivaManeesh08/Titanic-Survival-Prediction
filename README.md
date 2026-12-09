# Titanic Survival Predictor
Educational binary classification project using the historical Titanic passenger training dataset (bundled copy from Gradio's example assets; original dataset: https://www.kaggle.com/competitions/titanic/data).

Predict survival from age, fare, family counts, passenger class, sex and embarkation port. The pipeline imputes missing values, scales numerical features, one-hot encodes categorical features and trains logistic regression. Passenger class is treated as categorical rather than imposing a linear effect. Names, ticket identifiers and cabin are excluded. See metrics.txt for held-out results.

## Run locally (Python 3.11 or 3.12 recommended)
```
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```
Only load pickle files from trusted sources. This historical model reflects historical patterns and is not suitable for real-world safety decisions.

## Deploy
Create a GitHub repository, upload these files, then visit https://share.streamlit.io/ and create an app using app.py as the entry point. Choose Python 3.12 if available. Check deployment logs and test a prediction.
