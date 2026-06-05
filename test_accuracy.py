import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score

# Load data
df = pd.read_csv('StudentsPerformance.csv')

# Feature engineering target
df['average_score'] = df[['math score', 'reading score', 'writing score']].mean(axis=1)
df['performance_category'] = pd.qcut(df['average_score'], q=3, labels=['Rendah', 'Sedang', 'Tinggi'])

# Encode categorical
cat_features = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
for col in cat_features:
    df[col] = LabelEncoder().fit_transform(df[col])
    
y = LabelEncoder().fit_transform(df['performance_category'])

def test_model(feature_cols, desc):
    X = df[feature_cols]
    X_scaled = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    
    lr = LogisticRegression(random_state=42)
    lr.fit(X_train, y_train)
    lr_acc = accuracy_score(y_test, lr.predict(X_test))
    
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    nb_acc = accuracy_score(y_test, nb.predict(X_test))
    
    print(f"--- {desc} ---")
    print(f"LR Accuracy: {lr_acc:.4f}")
    print(f"NB Accuracy: {nb_acc:.4f}\n")

# Test 1: All features (Original - Leakage)
test_model(['math score', 'reading score', 'writing score'] + cat_features, "Original (All features)")

# Test 2: Only Demographics
test_model(cat_features, "Only Demographics")

# Test 3: Math + Demographics
test_model(['math score'] + cat_features, "Math + Demographics")

# Test 4: Reading + Demographics
test_model(['reading score'] + cat_features, "Reading + Demographics")
