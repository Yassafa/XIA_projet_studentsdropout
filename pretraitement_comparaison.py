import pandas as pd

#Models
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
import xgboost as xgb

from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, recall_score
from sklearn.preprocessing import StandardScaler

import time

import seaborn as sns
import matplotlib.pyplot as plt

ds = pd.read_csv('data.csv', sep=';')

X = ds.drop(columns=['Target'])
y = ds['Target']

target_mapping = {'Dropout': 0, 'Enrolled': 1, 'Graduate': 2}
y_encoded = y.map(target_mapping)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.30, random_state=42,stratify=y_encoded)

# Save train and test sets to CSV files
train_data = pd.DataFrame(X_train, columns=X.columns)
train_data['Target'] = y_train.values
train_data.to_csv('train_data.csv', index=False)

test_data = pd.DataFrame(X_test, columns=X.columns)
test_data['Target'] = y_test.values
test_data.to_csv('test_data.csv', index=False)

models_and_grids = {
    'Logistic Regression': {
        'model': LogisticRegression(max_iter=1000, random_state=42),
        'grid': {
            'C': [0.1, 1.0, 10.0]
        }
    },
    'Decision Tree': {
        'model': DecisionTreeClassifier(random_state=42),
        'grid': {
            'max_depth': [5, 10, None],
            'min_samples_split': [2, 10]
        }
    },
    'Random Forest': {
        'model': RandomForestClassifier(random_state=42),
        'grid': {
            'n_estimators': [50, 100],
            'max_depth': [10, None]
        }
    },
    'K-Nearest Neighbors': {
        'model': KNeighborsClassifier(),
        'grid': {
            'n_neighbors': [3, 5, 7],
            'weights': ['uniform', 'distance']
        }
    },
    'Support Vector Classifier': {
        'model': SVC(random_state=42),
        'grid': {
            'C': [0.1, 1.0, 10.0],
            'kernel': ['rbf', 'linear']
        }
    },
    'MLP Classifier': {
        'model': MLPClassifier(max_iter=500, random_state=42),
        'grid': {
            'hidden_layer_sizes': [(50,), (100,)],
            'alpha': [0.0001, 0.001]
        }
    },
    'XGBoost': {
        'model': xgb.XGBClassifier(random_state=42, eval_metric='mlogloss'),
        'grid': {
            'n_estimators': [50, 100],
            'learning_rate': [0.05, 0.1, 0.2]
        }
    }
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, config in models_and_grids.items():
    grid_search = GridSearchCV(
        estimator=config['model'],
        param_grid=config['grid'],
        cv=cv,
        scoring='f1_macro',
        n_jobs=-1

    )


    start_train = time.time()
    grid_search.fit(X_train, y_train)
    end_train = time.time()

    training_time = end_train - start_train
    best_model = grid_search.best_estimator_

    start_infer = time.time()
    y_pred = best_model.predict(X_test)
    end_infer = time.time()
    inference_time = end_infer - start_infer
    f1_macro = f1_score(y_test, y_pred, average='macro')
    recall_macro = recall_score(y_test, y_pred, average='macro')
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    results[name] = {
        'Params': grid_search.best_params_,
        'F1 Macro': f1_macro,
        'Rappel': recall_macro,
        'Accuracy': accuracy,
        'Temps d éxecution': training_time,
        'Temps d inference': inference_time,
        'Matrice de confusion': cm
    }

resultats = []
for name, stats in results.items():
    resultats.append({
        'Model': name,
        'Params': str(stats['Params']),
        'F1 Macro': stats['F1 Macro'],
        'Reappel': stats['Rappel'],
        'Accuracy': stats['Accuracy'],
        'Temps d éxecution': stats['Temps d éxecution'],
        'Temps d inference': stats['Temps d inference']
    })

df_results = pd.DataFrame(resultats)
print(df_results)

fig, axes = plt.subplots(4, 2, figsize=(16, 20))
axes = axes.ravel()

for i, (name, stats) in enumerate(results.items()):
    sns.heatmap(stats['Matrice de confusion'], annot=True, fmt='d', cmap='Blues', ax=axes[i],
                xticklabels=list(target_mapping), yticklabels=list(target_mapping))
    axes[i].set_title(f"{name} - 'Matrice de confusion'")
    axes[i].set_ylabel('Classe réelle')
    axes[i].set_xlabel('Classe prédite')

# Remove unused subplot
if len(models_and_grids) < len(axes):
    fig.delaxes(axes[-1])

plt.tight_layout()
plt.show()
