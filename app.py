from pathlib import Path
import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Titanic Survival Predictor', page_icon='🚢')
st.title('Titanic Survival Predictor')
st.write('Explore a historical machine learning classification model. This is an educational demonstration, not a real-world safety prediction.')

@st.cache_resource
def load_model():
    with open(Path(__file__).resolve().parent / 'model.pkl', 'rb') as f:
        return pickle.load(f)

model = load_model()
with st.form('passenger'):
    age = st.number_input('Age', 0.0, 100.0, 30.0)
    fare = st.number_input('Fare (historical pounds)', min_value=0.0, value=32.0)
    pclass = st.selectbox('Passenger class', [1, 2, 3])
    sex = st.selectbox('Sex recorded in dataset', ['female', 'male'])
    sibsp = st.number_input('Siblings / spouses aboard', 0, 10, 0)
    parch = st.number_input('Parents / children aboard', 0, 10, 0)
    embarked = st.selectbox('Embarkation port', ['S', 'C', 'Q'], format_func=lambda x: {'S':'Southampton','C':'Cherbourg','Q':'Queenstown'}[x])
    submitted = st.form_submit_button('Predict survival')
if submitted:
    row = pd.DataFrame([dict(Age=age, Fare=fare, SibSp=sibsp, Parch=parch, Pclass=pclass, Sex=sex, Embarked=embarked)])
    prediction = model.predict(row)[0]
    probability = model.predict_proba(row)[0, 1]
    st.subheader('Predicted class: ' + ('Survived' if prediction else 'Did not survive'))
    st.metric('Estimated survival probability', f'{probability:.1%}')
