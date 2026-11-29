from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from iqr_transformer import IQRClipper

ROOT = Path(__file__).resolve().parent
(ROOT / 'results').mkdir(exist_ok=True)
(ROOT / 'model').mkdir(exist_ok=True)

# 1. Doc lai du lieu GOC cua giai doan 1 (khong doc file da scale).
df = pd.read_csv(ROOT / 'data' / 'iris_raw.csv')
X = df.drop(columns=['target'])
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Pipeline gom: dien gia tri thieu -> xu ly outlier -> chuan hoa -> mo hinh.
def make_pipeline(model):
    return Pipeline([
        ('fill', SimpleImputer(strategy='median')),
        ('outlier', IQRClipper()),
        ('scale', StandardScaler()),
        ('model', model)
    ])

# 3. Mo hinh co so cua giai doan 1.
baseline = make_pipeline(LogisticRegression(max_iter=1000, random_state=42))
baseline.fit(X_train, y_train)
baseline_accuracy = accuracy_score(y_test, baseline.predict(X_test))

# 4. Thu 2 mo hinh moi, GridSearchCV tu tim tham so tot nhat.
models = {
    'KNN': (
        KNeighborsClassifier(),
        {'model__n_neighbors': [3, 5, 7, 9], 'model__weights': ['uniform', 'distance']}
    ),
    'Decision Tree': (
        DecisionTreeClassifier(random_state=42),
        {'model__max_depth': [2, 3, 4, 5], 'model__min_samples_split': [2, 4]}
    )
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = [{'model': 'Logistic Regression', 'cv_accuracy': None,
            'test_accuracy': float(baseline_accuracy), 'best_params': {}}]

best_search = None
for name, (model, params) in models.items():
    search = GridSearchCV(make_pipeline(model), params, cv=cv, scoring='accuracy', n_jobs=1)
    search.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, search.predict(X_test))
    results.append({'model': name, 'cv_accuracy': float(search.best_score_),
                    'test_accuracy': float(accuracy), 'best_params': search.best_params_})
    if best_search is None or search.best_score_ > best_search.best_score_:
        best_search = search

# 5. Chon theo diem CV tren train, KHONG chon theo ket qua test.
# Baseline la moc so sanh; mo hinh nang cao tot nhat CV duoc dong goi.
best_model = best_search.best_estimator_
best_name = next(name for name, (_, _) in models.items()
                 if type(best_model.named_steps['model']) is type(models[name][0]))
predictions = best_model.predict(X_test)
best_accuracy = accuracy_score(y_test, predictions)

# 6. Luu model va ket qua.
joblib.dump(best_model, ROOT / 'model' / 'iris_best_model.pkl')
with open(ROOT / 'results' / 'metrics.json', 'w', encoding='utf-8') as f:
    json.dump({'train_rows': len(X_train), 'test_rows': len(X_test),
               'baseline_test_accuracy': float(baseline_accuracy),
               'chosen_model': best_name, 'chosen_cv_accuracy': float(best_search.best_score_),
               'chosen_test_accuracy': float(best_accuracy), 'comparison': results},
              f, ensure_ascii=False, indent=2)

comparison = pd.DataFrame(results)
comparison.to_csv(ROOT / 'results' / 'model_comparison.csv', index=False)

fig, ax = plt.subplots(figsize=(6, 4.5))
ConfusionMatrixDisplay.from_predictions(y_test, predictions, ax=ax, cmap='Blues', colorbar=False)
ax.set_title('Iris - ' + best_name + ' (Test set)')
fig.tight_layout()
fig.savefig(ROOT / 'results' / 'confusion_matrix.png', dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(comparison['model'], comparison['test_accuracy'])
ax.set_ylim(0, 1.05)
ax.set_ylabel('Accuracy on test set')
ax.set_title('Baseline vs advanced models')
for i, value in enumerate(comparison['test_accuracy']):
    ax.text(i, value + 0.015, f'{value:.1%}', ha='center')
fig.tight_layout()
fig.savefig(ROOT / 'results' / 'model_comparison.png', dpi=160)
plt.close(fig)

print('=== ITA202 - ASM GIAI DOAN 2 ===')
print('Du lieu:', len(df), 'mau | Train:', len(X_train), '| Test:', len(X_test))
print('\nSO SANH CAC MO HINH:')
print(comparison[['model', 'cv_accuracy', 'test_accuracy']].to_string(index=False))
print('\nMo hinh duoc chon theo CV:', best_name)
print('Tham so:', best_search.best_params_)
print('Accuracy tren test:', round(best_accuracy, 4))
print('\nBAO CAO PHAN LOAI:')
print(classification_report(y_test, predictions, zero_division=0))
print('Da luu: model/iris_best_model.pkl va results/')

# 7. Thu tai lai mo hinh vua luu (khong can train lai).
loaded = joblib.load(ROOT / 'model' / 'iris_best_model.pkl')
print('Du doan 3 mau dau:', loaded.predict(X_test.iloc[:3]).tolist())
