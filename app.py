import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

st.title("Análisis de precios de viviendas en California")

# Cargar datos
df = pd.read_csv("housing.csv")
st.write("Vista previa del dataset:")
st.dataframe(df.head())

# Estadísticas descriptivas
st.subheader("Estadísticas descriptivas")
st.write(df.describe())

# Visualización de correlación
st.subheader("Mapa de calor de correlación")
# Excluir columnas no numéricas para la correlación
df_corr = df.select_dtypes(include=["number"])
fig, ax = plt.subplots()
sns.heatmap(df_corr.corr(), annot=True, cmap="coolwarm", ax=ax)
st.pyplot(fig)

# Visualización interactiva con Plotly
st.subheader("Gráfica interactiva de precios")
fig_plotly = px.scatter(df, x="total_rooms", y="median_house_value", color="ocean_proximity",
						title="Relación entre habitaciones totales y valor de la vivienda")
st.plotly_chart(fig_plotly)

# Modelo de regresión lineal
st.subheader("Regresión lineal")
# Usamos median_income para predecir median_house_value
X = df[["median_income"]]
y = df["median_house_value"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
st.write(f"Error cuadrático medio: {mse:.2f}")

# Predicción interactiva
st.subheader("Predicción de precio según ingreso medio")
income = st.slider("Ingreso medio", float(df["median_income"].min()), float(df["median_income"].max()), float(df["median_income"].mean()))
predicted_price = model.predict([[income]])[0]
st.write(f"Precio estimado de la vivienda: ${predicted_price:.2f}")

st.write("Desarrollado con Streamlit, pandas, scikit-learn, matplotlib, plotly y seaborn.")
