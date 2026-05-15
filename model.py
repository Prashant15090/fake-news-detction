# model.py
import pandas as pd
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

def wordopt(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text

data_fake = pd.read_csv('/Users/prashantkumawat/internship/Fake.csv')
data_true = pd.read_csv('/Users/prashantkumawat/internship/True.csv')

data_fake["class"] = 0
data_true["class"] = 1

data = pd.concat([data_fake, data_true], axis=0).sample(frac=1).reset_index(drop=True)
data['text'] = data['text'].apply(wordopt)

x = data['text']
y = data['class']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, stratify=y, random_state=0)

vectorization = TfidfVectorizer()
xv_train = vectorization.fit_transform(x_train)
xv_test = vectorization.transform(x_test)

LR = LogisticRegression().fit(xv_train, y_train)
DT = DecisionTreeClassifier(random_state=0).fit(xv_train, y_train)
RF = RandomForestClassifier(random_state=0).fit(xv_train, y_train)
GB = GradientBoostingClassifier(random_state=0).fit(xv_train, y_train)

def output_label(n):
    return "Not A Fake News" if n == 1 else "Fake News"

def predict_news(news):
    text = wordopt(news)
    vec_text = vectorization.transform([text])
    predictions = {
        "Logistic Regression": {
            "label": output_label(LR.predict(vec_text)[0]),
            "proba": LR.predict_proba(vec_text)[0]
        },
        "Decision Tree": {
            "label": output_label(DT.predict(vec_text)[0]),
            "proba": DT.predict_proba(vec_text)[0]
        },
        "Random Forest": {
            "label": output_label(RF.predict(vec_text)[0]),
            "proba": RF.predict_proba(vec_text)[0]
        },
        "Gradient Boosting": {
            "label": output_label(GB.predict(vec_text)[0]),
            "proba": GB.predict_proba(vec_text)[0]
        }
    }
    return predictions
