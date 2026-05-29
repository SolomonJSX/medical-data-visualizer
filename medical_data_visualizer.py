import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. Импорт данных из medical_examination.csv
df = pd.read_csv('medical_examination.csv')

# 2. Добавление столбца 'overweight' (избыточный вес)
# BMI = вес (кг) / рост (м)^2. Рост в датасете в см, переводим в метры (/100)
bmi = df['weight'] / ((df['height'] / 100) ** 2)
df['overweight'] = (bmi > 25).astype(int)

# 3. Нормализация данных (0 - хорошо, 1 - плохо)
# Если холестерин или глюкоза равны 1 -> 0. Если больше 1 -> 1.
df['cholesterol'] = (df['cholesterol'] > 1).astype(int)
df['gluc'] = (df['gluc'] > 1).astype(int)

# 4. Функция для построения Categorical Plot
def draw_cat_plot():
    # 5. Создаем DataFrame для catplot с помощью pd.melt
    df_cat = pd.melt(
        df, 
        id_vars=['cardio'], 
        value_vars=['cholesterol', 'gluc', 'smoke', 'alco', 'active', 'overweight']
    )

    # 6. Группируем и переформатируем данные, чтобы посчитать количество (counts) каждого признака
    # Метод groupby автоматически переименует или подготовит структуру для корректной работы catplot
    df_cat = df_cat.groupby(['cardio', 'variable', 'value']).size().reset_index(name='total')
    
    # 7. Строим график с помощью sns.catplot()
    # Разделяем на панели (columns) по признаку 'cardio'
    g = sns.catplot(
        x='variable', 
        y='total', 
        hue='value', 
        col='cardio', 
        data=df_cat, 
        kind='bar'
    )

    # 8. Извлекаем фигуру (figure) для сохранения
    fig = g.fig

    # 9. Не менять следующие две строки
    fig.savefig('catplot.png')
    return fig


# 10. Функция для построения Heat Map (Тепловой карты)
def draw_heat_map():
    # 11. Очистка данных в df_heat по перцентилям и давлению
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # 12. Расчет матрицы корреляции
    corr = df_heat.corr()

    # 13. Генерируем маску для верхнего треугольника матрицы (так как она симметрична)
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 14. Настраиваем фигуру matplotlib
    fig, ax = plt.subplots(figsize=(12, 12))

    # 15. Строим тепловую карту с помощью sns.heatmap()
    sns.heatmap(
        corr, 
        mask=mask, 
        annot=True, 
        fmt='.1f', 
        center=0, 
        vmin=-0.1, 
        vmax=0.3, 
        square=True, 
        linewidths=.5, 
        cbar_kws={'shrink': .5},
        ax=ax
    )

    # 16. Не менять следующие две строки
    fig.savefig('heatmap.png')
    return fig