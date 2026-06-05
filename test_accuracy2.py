import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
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

# Target 1: Original pd.qcut
df['average_score'] = df[['math score', 'reading score', 'writing score']].mean(axis=1)
y_qcut = LabelEncoder().fit_transform(pd.qcut(df['average_score'], q=3, labels=['Rendah', 'Sedang', 'Tinggi']))

# Target 2: K-Means cluster
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
y_cluster = kmeans.fit_predict(X_scaled)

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

# Test 1: Original
test_model(y_qcut, "Original (All features)")

# Test 2: Target = KMeans cluster
test_model(y_cluster, "Target = KMeans Cluster")

# Test 3: Original target, but with Strong Regularization (C=0.01)
test_model(y_qcut, "Strong Regularization (C=0.01)", lr_kwargs={'C': 0.01}, nb_kwargs={'var_smoothing': 1e-1})

# Test 4: Original target, but with Super Strong Regularization (C=0.005)
test_model(y_qcut, "Strong Regularization (C=0.005)", lr_kwargs={'C': 0.005}, nb_kwargs={'var_smoothing': 0.5})

