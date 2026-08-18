import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


#1 НАЧАЛО
houses = fetch_california_housing()
x = pd.DataFrame(houses.data, columns=houses.feature_names)
y = houses.target

#2 ОЗНАКОМЛЕНИЕ
print('Форма:', x.shape)
print('Первые 5 строк:', x.head(5))
print('Описание:',x.describe())


print('-------------------------')
print('-------------------------')
print('-------------------------')


#3 ИНИЦИАЛИЗИРУЕМ ДАННЫЕ
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)
print(f"Train: {x_train.shape}, Test: {x_test.shape}")


#4 ВСЕ КОЛОНКИ
numeric_features = ['AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude','MedInc']


#5 СОБИРАЕМ  ColumnTransforme
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
])


#6 СОБИРАЕМ  PIPELINES
pipeline1 = Pipeline([
    ('preprocessor', preprocessor),
    ('model1', LinearRegression()),
])

pipeline2 = Pipeline([
    ('preprocessor', preprocessor),
    ('model2', RandomForestRegressor()),
])

#7 ОБУЧАЕМ НАШИ МОДЕЛИ

pipeline1.fit(x_train, y_train)
y_pred1 = pipeline1.predict(x_test)

pipeline2.fit(x_train, y_train)
y_pred2 = pipeline2.predict(x_test)


#8 РЕЗУЛЬТАТЫ ЛИНЕЙНОЙ РЕГРЕССИИ

r2_lineal = r2_score(y_test, y_pred1)
mean_error_lineal = mean_squared_error(y_test, y_pred1)

print(f'МОДЕЛЬ: *|*|*LinearRegression*|*|*\n'
      f'Коэффициент детерминации: {round(r2_lineal, 2)}\n'
      f'Средняя ошибка: {round(mean_error_lineal,2)}',
)

#9 ПРЕДОХРОНЯЕМСЯ КРОСС-ВАЛИДАЦИЕЙ ДЛЯ ЛИНЕЙНОЙ РЕГРЕССИИ
val_scores = cross_val_score(pipeline1, x_train, y_train, cv=5, scoring='r2')
print(f'Результат коэффициента детерминации с учетом кросс-валидации: {round(val_scores.mean(), 2)}')

print('-------------------------')
print('-------------------------')
print('-------------------------')

#10 РЕЗУЛЬТАТЫ RandomForestRegressor


r2_forest = r2_score(y_test, y_pred2)
mean_absolute_er = mean_absolute_error(y_test, y_pred2)

print(f'МОДЕЛЬ: *|*|*RandomForestRegressor*|*|*\n'
      f'Коэффициент детерминации: {round(r2_forest, 2)}\n'
      f'Средняя абсолютная ошибка: {round(mean_absolute_er, 2)}',
)

print('-------------------------')
print('-------------------------')

#10 СОЗДАЕМ GridSearchCV для ВЫБОРА НАИЛУЧШИХ ПАРАМЕТРОВ

print(f'МОДЕЛЬ: *|*|*RandomForestRegressor*|*|*\n'
      f'Коэффициент детерминации: {round(r2_forest, 2)}\n'
      f'Средняя абсолютная ошибка: {round(mean_absolute_er, 2)}',
)

param_grid = {
    'model2__n_estimators': [50, 75],
    'model2__max_depth': [5, 13],
    'model2__min_samples_split': [4, 10]
}


grid = GridSearchCV(pipeline2, param_grid, cv=3, scoring='neg_mean_absolute_error', n_jobs=-1)
grid.fit(x_train, y_train)

print("Лучшие параметры для RandomForestRegressor:", grid.best_params_)
print("Лучшая точность (CV):", round(grid.best_score_, 2))

print('-------------------------')
print('-------------------------')
print('-------------------------')

#11 ИТОГ

print("ИТОГОВЫЙ ВЫВОД ПО ПРОЕКТУ")

print(f"""
  RandomForestRegressor показал РЕЗУЛЬТАТ ЛУЧШЕ, чем LinearRegression:

- R² улучшился на {round((r2_forest - r2_lineal) * 100, 0)}% 
  ({round(r2_lineal, 2)} → {round(r2_forest, 2)})

- Средняя ошибка снизилась на ${round((mean_error_lineal - mean_absolute_er) * 100000, 0):,}
  (с ${round(mean_error_lineal * 100000, 0):,} до ${round(mean_absolute_er * 100000, 0):,})

- Это означает, что RandomForestRegressor предсказывает цену дома 
   на {round((mean_error_lineal - mean_absolute_er) * 100000, 0):,} долларов ТОЧНЕЕ,
   чем линейная регрессия.

- RandomForestRegressor — лучшая модель для этого датасета.
""")


#12 ВИЗУАЛИЗАЦИЯ СРАВНЕНИЯ

fig, ax = plt.subplots(figsize=(10, 6))

models = ['LinearRegression', 'RandomForest']
r2_values = [r2_lineal, r2_forest]
mae_values = [mean_error_lineal,mean_absolute_er]

y = np.arange(len(models))
height = 0.35

bars1 = ax.barh(y - height/2, r2_values, height, label='Коэффициент детерминации', color='#3498db', edgecolor='black')
bars2 = ax.barh(y + height/2, mae_values, height, label='Средняя абсолютная ошибка', color='#e67e22', edgecolor='black')

ax.legend(loc='upper right', fontsize=10)
ax.set_title('Сравнение моделей', fontsize=14)

ax.set_yticks(y)
ax.set_yticklabels(models)

plt.show()