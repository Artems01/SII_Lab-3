import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import timeit

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, GridSearchCV, cross_val_score, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.inspection import permutation_importance

# загрузка данных
df = pd.read_csv('tests/data100.csv', sep=';', encoding='utf-8')

# признаки и классы
X = df[['сладость', 'хруст', 'белки', 'жиры', 'углеводы']]
y = df['класс']

# создание модели
model = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier())
])

# подбор параметров
params = {
    'knn__n_neighbors': list(range(1, 11)),
    'knn__metric': ['euclidean', 'manhattan']
}

grid = GridSearchCV(model, params, cv=10, scoring='accuracy', n_jobs=-1)
grid.fit(X, y)

best_params = {
    'kneighborsclassifier__metric': grid.best_params_['knn__metric'],
    'kneighborsclassifier__n_neighbors': grid.best_params_['knn__n_neighbors']
}

print(f"Лучшие параметры: {best_params}")
print(f"Лучшая точность (GridSearch): {grid.best_score_:.4f}")

# кросс-валидация
best_model = grid.best_estimator_

kf = KFold(n_splits=10, shuffle=True, random_state=42)

scores = cross_val_score(best_model, X, y, cv=kf)
print(f"Средняя точность: {scores.mean():.4f}")

# предсказания
t0 = timeit.default_timer()
y_pred = cross_val_predict(best_model, X, y, cv=kf)
print(f"Время предсказания: {(timeit.default_timer() - t0) * 1000:.3f} ms")

# отчёт
print("\nОтчёт классификации:\n", classification_report(y, y_pred))

# матрица ошибок
labels = sorted(np.unique(y))
cm = confusion_matrix(y, y_pred, labels=labels)

print("Матрица ошибок:\n", cm)

# визуализация матрицы ошибок
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=labels,
            yticklabels=labels)

plt.xlabel("Предсказанный класс")
plt.ylabel("Истинный класс")
plt.title("Матрица ошибок - кросс-валидация")
plt.tight_layout()
plt.show()

# важность признаков
importance = permutation_importance(
    best_model, X, y,
    n_repeats=10,
    random_state=42
).importances_mean

# график
plt.figure(figsize=(7, 4))
plt.bar(X.columns, importance, color='steelblue')

plt.xlabel('Признак')
plt.ylabel('Важность')
plt.title('Важность признаков (Permutation Importance)')

plt.tight_layout()
plt.show()