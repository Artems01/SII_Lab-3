import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import timeit

from collections import Counter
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

# класс k-NN
class SimpleKNN:

    def __init__(self, k=4):
        self.k = k

    # обучение
    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)

    # евклидово расстояние
    def distance(self, a, b):
        return np.sqrt(np.sum((a - b) ** 2))

    # предсказание одного объекта
    def predict_one(self, x):
        distances = []

        for x_train in self.X_train:
            d = self.distance(x, x_train)
            distances.append(d)

        # индексы ближайших соседей
        k_idx = np.argsort(distances)[:self.k]
        k_labels = self.y_train[k_idx]

        # голосование
        return Counter(k_labels).most_common(1)[0][0]

    # предсказание всех объектов
    def predict(self, X):
        result = []
        for x in np.array(X):
            result.append(self.predict_one(x))
        return result

# обучение модели
model = SimpleKNN(k=5)
model.fit(X_train, y_train)

# предсказание
t0 = timeit.default_timer()
y_pred = model.predict(X_test)
print(f"Время предсказания: {(timeit.default_timer() - t0) * 1000:.3f} ms")

# точность
accuracy = np.mean(np.array(y_pred) == np.array(y_test))
print("Точность:", round(accuracy, 4))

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
plt.title("Ручной k-NN")
plt.tight_layout()
plt.show()