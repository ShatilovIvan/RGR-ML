import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import pickle, os

st.set_page_config(page_title="Анализ опасности астероидов", layout="wide")

st.sidebar.title("Навигация")
page = st.sidebar.radio("Перейти:", ["Разработчик", "Описание данных", "Визуализация (EDA)", "Инференс"])

def load_xgb():
    xgb = __import__('xgboost').XGBClassifier()
    xgb.load_model('models/model_ml2_xgboost.json')
    from sklearn.preprocessing import LabelEncoder
    xgb._le = LabelEncoder().fit([0, 1])
    return xgb

def load_catboost():
    cb = __import__('catboost').CatBoostClassifier()
    cb.load_model('models/model_ml3_catboost.json', format="json")
    return cb

@st.cache_resource
def load_res():
    scaler = pickle.load(open('models/scaler.pkl', 'rb')) if os.path.exists('models/scaler.pkl') else None
    loaders = {
        "ML1: Logistic Regression": lambda: pickle.load(open('models/model_ml1_logistic.pkl', 'rb')),
        "ML2: XGBoost": load_xgb,
        "ML3: CatBoost": load_catboost,
        "ML4: Random Forest": lambda: pickle.load(open('models/model_ml4_random_forest.pkl', 'rb')),
        "ML5: Stacking": lambda: pickle.load(open('models/model_ml5_stacking.pkl', 'rb')),
        "ML6: Neural Network": lambda: __import__('tensorflow').keras.models.load_model('models/model_ml6_nn.keras')
    }
    return loaders, scaler

@st.cache_data
def load_dataset():
    if os.path.exists('classification.csv'):
        df = pd.read_csv('classification.csv')
        return df, df.drop(['id', 'name', 'est_diameter_min', 'est_diameter_max', 'size_category', 'Unnamed: 0'], axis=1, errors='ignore')
    return None, None

loaders, scaler = load_res()
df_raw, df_clean = load_dataset()
req_cols = ['relative_velocity', 'miss_distance', 'absolute_magnitude', 'est_diameter_avg']

if page == "Разработчик":
    st.title("Разработчик")
    st.markdown("""
    **ФИО:** Шатилов Иван Романович
    
    **Группа:** ФИТ-242
    
    ### Тема РГР
    > **Разработка Web-приложения для инференса моделей машинного обучения**
    """)
        
elif page == "Описание данных":
    st.title("Предметная область и датасет")
    if df_clean is not None:
        st.subheader("Первые 5 строк предобработанного набора данных")
        st.dataframe(df_clean.head())
        
        st.markdown("""
        ### Исходный датасет содержит следующие поля:
        * **id** — идентификатор объекта
        * **name** — название/обозначение объекта
        * **est_diameter_min** — минимальный предполагаемый диаметр (км)
        * **est_diameter_max** — максимальный предполагаемый диаметр (км)
        * **relative_velocity** — относительная скорость (км/ч)
        * **miss_distance** — дистанция до Земли
        * **absolute_magnitude** — абсолютная звёздная величина (H)
        * **hazardous** — потенциальная опасность (целевая переменная)
        
        ---

        ### Физический смысл ключевых признаков
        Для того чтобы модели машинного обучения могли корректно классифицировать угрозу, используются важнейшие астрофизические параметры:
        * **Абсолютная звездная величина (`absolute_magnitude`)**: Измеряется по шкале $H$. Физика такова: чем *меньше* значение звездной величины, тем *ярче* и, соответственно, *крупнее* астероид. Объекты с малым $H$ представляют наибольшую угрозу.
        * **Относительная скорость (`relative_velocity`)**: Скорость сближения объекта с Землей. Высокая скорость сильно увеличивает кинетическую энергию возможного удара.
        * **Дистанция пролёта (`miss_distance`)**: Расстояние, на котором астероид разминется с планетой. На космических масштабах даже миллионы километров считаются опасной близостью из-за возможных гравитационных возмущений.
        """)
    else: 
        st.error("Файл 'classification.csv' не найден.")

elif page == "Визуализация (EDA)":
    st.title("Визуальный анализ")
    if df_clean is not None:
        fig, axs = plt.subplots(2, 2, figsize=(12, 8))
        sns.countplot(x='hazardous', data=df_clean, palette='Set2', ax=axs[0,0]).set_title("Баланс классов")
        
        corr_df = df_clean.copy()
        corr_df['hazardous'] = corr_df['hazardous'].astype(int)
        sns.heatmap(corr_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=axs[0,1]).set_title("Корреляция")
        
        sns.boxplot(x='hazardous', y='absolute_magnitude', data=df_clean, ax=axs[1,0]).set_title("Absolute Magnitude")
        sns.kdeplot(data=df_clean, x='relative_velocity', hue='hazardous', fill=True, ax=axs[1,1]).set_title("Relative Velocity")
        plt.tight_layout()
        st.pyplot(fig)
    else: st.error("Данные не найдены.")

elif page == "Инференс":
    st.title("Прогнозирование")
    model_name = st.selectbox("Модель:", list(loaders.keys()))
    
    try: model = loaders[model_name]()
    except Exception as e: model = None; st.error(f"Ошибка загрузки: {e}")

    def make_pred(X_df):
        if model_name in ["ML1: Logistic Regression", "ML5: Stacking", "ML6: Neural Network"]:
            if scaler is None: return None, None, "Скалер не найден!"
            X_proc = scaler.transform(X_df)
        else: X_proc = X_df.values
        
        if model_name == "ML6: Neural Network":
            prob = model.predict(X_proc).flatten()
            return (prob >= 0.5).astype(int), prob, None
        return model.predict(X_proc), model.predict_proba(X_proc)[:, 1], None

    tab1, tab2 = st.tabs(["Ручной ввод", "Пакетная из CSV"])
    
    with tab1:
        v1 = st.number_input("Скорость (км/ч):", 0.0, 200000.0, 50000.0)
        v2 = st.number_input("Дистанция (км):", 0.0, 90000000.0, 30000000.0)
        v3 = st.number_input("Звездная величина:", 5.0, 35.0, 22.0)
        v4 = st.number_input("Диаметр (км):", 0.0001, 50.0, 0.15)
        
        if st.button("Классифицировать", key="single") and model is not None:
            preds, probs, err = make_pred(pd.DataFrame([[v1, v2, v3, v4]], columns=req_cols))
            if err: 
                st.error(err)
            else:
                p = preds[0]
                pr = probs[0]
                
                if p == 1:
                    st.error(f"**Опасен!**")
                else:
                    st.success(f"**Безопасен**")

    with tab2:
        file = st.file_uploader("Выбрать CSV", type=["csv"])
        if file and model is not None:
            up_df = pd.read_csv(file)
            st.dataframe(up_df.head(2))
            missing = [c for c in req_cols if c not in up_df.columns]
            
            if not missing and st.button("Обработать", key="batch"):
                preds, probs, err = make_pred(up_df[req_cols])
                if err: st.error(err)
                else:
                    up_df['Verdict'] = ['Опасен' if p == 1 else 'Безопасен' for p in preds]
                    up_df['Probability'] = probs
                    st.dataframe(up_df)
                    st.download_button("Скачать CSV", up_df.to_csv(index=False).encode('utf-8'), "res.csv", "text/csv")
            elif missing: st.error(f"Нет столбцов: {missing}")