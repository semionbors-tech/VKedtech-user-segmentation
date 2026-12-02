import pandas as pd

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

# 1. Загрузка данных
df = pd.read_csv('teacher_activity_logs.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['date'] = df['timestamp'].dt.date

print(f"Исходный размер датасета: {df.shape}")

# 2. Очистка (Убираем ботов)
# В датасете есть user_id начинающиеся на 'BOT'. Отфильтруем их.
df_clean = df[~df['user_id'].str.startswith('BOT')].copy()
print(f"Размер после очистки от ботов: {df_clean.shape}")

# Заполняем пропуски в модулях, если есть
df_clean['module'] = df_clean['module'].fillna('Unknown')

# 3. Генерация признаков (Feature Engineering)
# Считаем общую активность
user_stats = df_clean.groupby('user_id').agg(
    total_events=('event_type', 'count'),
    active_days=('date', 'nunique'),
    sessions=('session_id', 'nunique')
).reset_index()

# Считаем активность по модулям (сколько раз юзал каждый модуль)
module_usage = pd.crosstab(df_clean['user_id'], df_clean['module'])

# Объединяем
user_features = pd.merge(user_stats, module_usage, on='user_id', how='left').fillna(0)

# 4. Масштабирование данных
# Берем для кластеризации: общее количество действий, активные дни, и модули
features_to_cluster = ['total_events', 'active_days', 'Домашние задания', 'Библиотека материалов', 'Вебинары', 'Расписание']
X = user_features[features_to_cluster]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Кластеризация K-Means
# Разделим учителей на 3 сегмента (можно 4, но 3 обычно понятнее бизнесу)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
user_features['cluster'] = kmeans.fit_predict(X_scaled)

# 6. Профилирование (Смотрим, кто попал в какой кластер)
cluster_summary = user_features.groupby('cluster')[features_to_cluster].mean().round(1)
cluster_sizes = user_features['cluster'].value_counts().sort_index()

print("\n--- Размеры кластеров (кол-во учителей) ---")
print(cluster_sizes)
print("\n--- Средние показатели по кластерам ---")
print(cluster_summary)


import matplotlib
matplotlib.use('Agg') # Отключает всплывающие окна, чтобы не было глюков

# Визуализация профилей кластеров
plt.figure(figsize=(12, 6))
cluster_summary.T.plot(kind='bar', figsize=(12, 6), colormap='viridis')
plt.title('Профиль сегментов учителей: среднее количество действий по модулям')
plt.ylabel('Среднее количество событий на 1 учителя')
plt.xlabel('Модуль платформы')
plt.xticks(rotation=45)
plt.legend(title='Кластер', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('segment_profile.png', dpi=300) # Сохраняем
plt.close() # Закрываем, чтобы не висело в памяти

# Визуализация размера кластеров
plt.figure(figsize=(6, 6))
cluster_sizes.plot(kind='pie', autopct='%1.1f%%', colors=['#ff9999','#66b3ff','#99ff99'], startangle=90)
plt.title('Доля учителей в каждом сегменте')
plt.ylabel('')
plt.savefig('cluster_sizes.png', dpi=300) # Сохраняем
plt.close()

print("Графики успешно сохранены в папку!")