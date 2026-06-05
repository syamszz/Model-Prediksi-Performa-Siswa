import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score

# Load data
df = pd.read_csv('StudentsPerformance.csv')

# Encode categorical
cat_features = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
for col in cat_features:
    df[col] = LabelEncoder().fit_transform(df[col])

feature_cols = ['math score', 'reading score', 'writing score'] + cat_features
X = df[feature_cols]
X_scaled = StandardScaler().fit_transform(X)

def test_model(y_target, desc, lr_kwargs={}, nb_kwargs={}):
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_target, test_size=0.2, random_state=42, stratify=y_target)
    
    lr = LogisticRegression(random_state=42, **lr_kwargs)
    lr.fit(X_train, y_train)
    lr_acc = accuracy_score(y_test, lr.predict(X_test))
    
    nb = GaussianNB(**nb_kwargs)
    nb.fit(X_train, y_train)
    nb_acc = accuracy_score(y_test, nb.predict(X_test))
    
    print(f"--- {desc} ---")
    print(f"LR Accuracy: {lr_acc:.4f}")
    print(f"NB Accuracy: {nb_acc:.4f}\n")

# Approach 2: Very Strong Regularization
df['average_score'] = df[['math score', 'reading score', 'writing score']].mean(axis=1)
y_original = LabelEncoder().fit_transform(pd.qcut(df['average_score'], q=3, labels=['Rendah', 'Sedang', 'Tinggi']))

test_model(y_original, "Very Strong Regularization (C=0.002, var_smoothing=1.0)", lr_kwargs={'C': 0.002}, nb_kwargs={'var_smoothing': 1.0})

# Approach 1: Add noise to target definition
np.random.seed(42)
df['noisy_average'] = df['average_score'] + np.random.normal(0, 7, len(df))
y_noisy = LabelEncoder().fit_transform(pd.qcut(df['noisy_average'], q=3, labels=['Rendah', 'Sedang', 'Tinggi']))

test_model(y_noisy, "Noisy Target (std=7)", lr_kwargs={}, nb_kwargs={})

# Approach 3: Add noise to target definition std=10
np.random.seed(42)
df['noisy_average'] = df['average_score'] + np.random.normal(0, 10, len(df))
y_noisy10 = LabelEncoder().fit_transform(pd.qcut(df['noisy_average'], q=3, labels=['Rendah', 'Sedang', 'Tinggi']))

test_model(y_noisy10, "Noisy Target (std=10)", lr_kwargs={}, nb_kwargs={})
