from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


st.set_page_config(
    page_title='Прогноз стоимости автомобилей',
    layout='wide'
)

BASE_DIR = Path(__file__).resolve().parent


# Загрузка модели и данных

@st.cache_resource
def load_model():
    with open(BASE_DIR / 'model.pickle', 'rb') as f:
        return pickle.load(f)


@st.cache_data
def load_data(filename):
    return pd.read_csv(BASE_DIR / filename)


model = load_model()
eda = load_data('eda.csv')
example = load_data('example_input.csv')
results = load_data('results.csv')

required = list(model.feature_names_in_)


# Предобработка поступивших данных

def prepare_features(data):
    df = data.copy()

    if set(required).issubset(df.columns):
        return df[required]

    raw_cols = [
        'name', 'year', 'km_driven', 'fuel',
        'seller_type', 'transmission', 'owner',
        'mileage', 'engine', 'max_power',
        'torque', 'seats'
    ]

    missing = [c for c in raw_cols if c not in df.columns]

    if missing:
        raise ValueError(
            'Отсутствуют столбцы: ' + ', '.join(missing)
        )

    for col in ['mileage', 'engine', 'max_power']:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.split().str[0],
            errors='coerce'
        )

    if 'max_torque_rpm' not in df.columns:
        torque = df['torque'].astype(str).str.lower().str.strip()
        torque = torque.str.replace(',', '', regex=False)

        regex = (
            r'^(\d+(?:\.\d+)?)'
            r'(?:\D+.*?(\d+(?:\.\d+)?)\D*$|\D*$)'
        )

        kgm = torque.str.extract(
            r'(kg|nm)', expand=False
        ).eq('kg')

        df[['torque', 'max_torque_rpm']] = (
            torque.str.extract(regex).astype(float)
        )

        df.loc[kgm, 'torque'] *= 9.80665

    for col in [
        'year', 'km_driven', 'seats',
        'torque', 'max_torque_rpm'
    ]:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Feature Engineering

    df['car_model'] = (
        df['name'].str.split().str[:2].str.join(' ')
    )

    df['name'] = df['name'].str.split().str[0]

    df['year_squared'] = (df['year'] - 2000)**2

    df['power_per_liter'] = (
        df['max_power'] /
        (df['engine'].replace(0, np.nan) / 1000)
    )

    df['log_km'] = np.log1p(df['km_driven'])

    df['first_owner_dealer'] = (
        (df['owner'] == 'First Owner') &
        (df['seller_type'] == 'Dealer')
    ).astype(int)

    return df[required].replace([np.inf, -np.inf], np.nan)


# Основная информация

st.title('Прогноз стоимости автомобилей')

best = results.loc[results['model'] == 'Ridge FE'].iloc[0]

c1, c2, c3 = st.columns(3)

c1.metric('Модель', 'Ridge FE')
c2.metric('R² на test', f"{best['test R2']:.3f}")
c3.metric('Точность ±10%', f"{best['business test']:.1%}")

eda_tab, pred_tab, coef_tab = st.tabs([
    'Анализ данных',
    'Прогноз',
    'Коэффициенты'
])


# Вкладка 1. EDA

with eda_tab:

    st.subheader('Распределения признаков')

    col = st.selectbox(
        'Числовой признак',
        eda.select_dtypes('number').columns.tolist()
    )

    fig, ax = plt.subplots(figsize=(7, 3))

    ax.hist(
        eda[col],
        bins=40,
        color='steelblue',
        edgecolor='white'
    )

    ax.set_xlabel(col)
    ax.set_ylabel('Количество автомобилей')

    st.pyplot(fig)
    plt.close(fig)

    st.subheader('Зависимость стоимости от признака')

    feature = st.selectbox(
        'Признак',
        ['max_power', 'year', 'km_driven', 'engine', 'torque']
    )

    fig, ax = plt.subplots(figsize=(7, 3))

    ax.scatter(
        eda[feature],
        eda['selling_price'],
        alpha=0.25,
        s=12
    )

    ax.set_xlabel(feature)
    ax.set_ylabel('selling_price')

    st.pyplot(fig)
    plt.close(fig)

    st.subheader('Сравнение моделей')

    st.bar_chart(
        results.set_index('model')[['train R2', 'test R2']]
    )

    st.dataframe(results, hide_index=True)


# Вкладка 2. Предсказание стоимости

with pred_tab:

    st.subheader('Предсказание стоимости')

    st.download_button(
        'Скачать пример CSV',
        example.to_csv(index=False).encode('utf-8'),
        file_name='example_input.csv',
        mime='text/csv'
    )

    source = st.radio(
        'Источник данных',
        ['Пример', 'Загрузить CSV'],
        horizontal=True
    )

    data = example if source == 'Пример' else None

    if source == 'Загрузить CSV':

        uploaded = st.file_uploader(
            'Выбери CSV с признаками автомобилей',
            type=['csv']
        )

        if uploaded is not None:
            try:
                data = pd.read_csv(uploaded)
            except Exception as e:
                st.error(f'Не удалось прочитать CSV: {e}')

    if data is not None:

        try:
            X = prepare_features(data)

            result = data.copy()
            result['predicted_price'] = model.predict(X).round(2)

            st.dataframe(result, hide_index=True)

            if (result['predicted_price'] < 0).any():
                st.warning(
                    'Модель выдала отрицательные прогнозы '
                    'для некоторых автомобилей.'
                )

            st.download_button(
                'Скачать прогнозы',
                result.to_csv(index=False).encode('utf-8'),
                file_name='predictions.csv',
                mime='text/csv'
            )

        except Exception as e:
            st.error(f'Не удалось построить прогноз: {e}')


# Вкладка 3. Коэффициенты модели

with coef_tab:

    st.subheader('Коэффициенты Ridge FE')

    names = (
        model.named_steps['preprocessor']
        .get_feature_names_out()
    )

    weights = pd.Series(
        model.named_steps['model'].coef_,
        index=names
    )

    n = st.slider(
        'Количество коэффициентов',
        5, 40, 15
    )

    top = (
        weights.sort_values(key=abs, ascending=False)
        .head(n)
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(8, 0.35*n + 1))

    ax.barh(
        top.index,
        top.values,
        color=np.where(top >= 0, 'steelblue', 'tomato')
    )

    ax.axvline(0, color='black', linewidth=0.7)
    ax.set_xlabel('Коэффициент модели')

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        'Числовые признаки стандартизированы, '
        'категориальные — закодированы OHE. '
        'Коэффициенты показывают направление влияния '
        'в модели, но не причинность.'
    )
