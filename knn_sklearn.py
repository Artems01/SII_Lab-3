import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import timeit

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# загрузка данных
df = pd.read_csv('tests/data100.csv', sep=';', encoding='utf-8')

# признаки и классы
X = df[['сладость', 'хруст', 'белки', 'жиры', 'углеводы']]
y = df['класс']

# разделение данных
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=11
)

# нормализация
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# модель k-NN
knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
knn.fit(X_train, y_train)

# предсказание
t0 = timeit.default_timer()
y_pred = knn.predict(X_test)
print(f"Время предсказания: {(timeit.default_timer() - t0) * 1000:.3f} ms")

# точность
print("Точность:", round(knn.score(X_test, y_test), 4))

# отчёт
print("\nОтчёт классификации:\n", classification_report(y_test, y_pred))

# матрица ошибок
labels = sorted(np.unique(y))
cm = confusion_matrix(y_test, y_pred, labels=labels)

print("Матрица ошибок:\n", cm)

# визуализация
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=labels,
            yticklabels=labels)

plt.xlabel("Предсказанный класс")
plt.ylabel("Истинный класс")
plt.title("k-NN sklearn")
plt.tight_layout()
plt.show()