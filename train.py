from pathlib import Path
import pickle
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
NUM = ['Age', 'Fare', 'SibSp', 'Parch']
CAT = ['Pclass', 'Sex', 'Embarked']

def main():
    df = pd.read_csv(ROOT / 'titanic.csv')
    X, y = df[NUM + CAT], df['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    preprocessor = ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), NUM),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('encode', OneHotEncoder(handle_unknown='ignore'))]), CAT)
    ])
    model = Pipeline([('preprocess', preprocessor), ('classifier', LogisticRegression(max_iter=1000))])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    report = f'Rows: {len(df)}\nTrain: {len(X_train)}\nTest: {len(X_test)}\nAccuracy: {accuracy_score(y_test,pred):.4f}\n{classification_report(y_test,pred)}\nConfusion matrix:\n{confusion_matrix(y_test,pred)}\n'
    print(report)
    (ROOT / 'metrics.txt').write_text(report)
    with open(ROOT / 'model.pkl', 'wb') as f:
        pickle.dump(model, f)

if __name__ == '__main__':
    main()
