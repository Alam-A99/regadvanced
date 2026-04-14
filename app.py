import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
import plotly.express as px

st.set_page_config(page_title="Dashboard Regresi", layout="wide")

st.title("📊 Dashboard Regresi Lengkap + Model Selection")

# ======================
# DATA DUMMY
# ======================
def generate_dummy_data():
    np.random.seed(42)
    n = 80
    data = {}
    for i in range(1,8):
        data[f'X{i}'] = np.random.rand(n)*100
    noise = np.random.randn(n)*10
    Y = 5 + 2*data['X1'] + 3*data['X2'] + noise
    data['Y'] = Y
    return pd.DataFrame(data)

# ======================
# SIDEBAR
# ======================
st.sidebar.header("⚙️ Input Data")
mode = st.sidebar.radio("Sumber Data:", ["Dummy", "Upload File"])

if mode == "Dummy":
    df = generate_dummy_data()
else:
    file = st.sidebar.file_uploader("Upload CSV/Excel", type=["csv","xlsx"])
    if file:
        df = pd.read_csv(file) if file.name.endswith('.csv') else pd.read_excel(file)
    else:
        st.stop()

st.subheader("📄 Dataset")
st.dataframe(df)

# ======================
# PILIH VARIABEL
# ======================
st.sidebar.header("🎯 Model Setting")
all_vars = [c for c in df.columns if c != 'Y']
selected_X = st.sidebar.multiselect("Variabel X", all_vars, default=all_vars[:2])

if not selected_X:
    st.stop()

# Train-test split
use_split = st.sidebar.checkbox("Gunakan Train-Test Split")
test_size = st.sidebar.slider("Test Size", 0.1, 0.5, 0.2)

X = df[selected_X]
y = df['Y']

if use_split:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
else:
    X_train, X_test, y_train, y_test = X, X, y, y

# ======================
# MODEL
# ======================
model = LinearRegression()
model.fit(X_train, y_train)

pred_train = model.predict(X_train)
pred_test = model.predict(X_test)

# ======================
# PERSAMAAN
# ======================
intercept = model.intercept_
coefs = model.coef_

persamaan = f"Y = {intercept:.2f}"
for i, var in enumerate(selected_X):
    persamaan += f" + {coefs[i]:.2f}{var}"

st.subheader("📈 Persamaan")
st.latex(persamaan)

# ======================
# METRIK
# ======================
st.subheader("📊 Evaluasi Model")

r2 = r2_score(y_test, pred_test)
mse = mean_squared_error(y_test, pred_test)

st.write("R²:", r2)
st.write("MSE:", mse)

# Adjusted R2
n = len(y_test)
k = len(selected_X)
adj_r2 = 1 - (1-r2)*(n-1)/(n-k-1)
st.write("Adjusted R²:", adj_r2)

# ======================
# STATSMODELS (UJI t, F, AIC, BIC)
# ======================
X_sm = sm.add_constant(X)
model_sm = sm.OLS(y, X_sm).fit()

st.subheader("📉 Uji Statistik")
st.write("p-value (Uji t):")
st.dataframe(model_sm.pvalues)

st.write("F-statistic:", model_sm.fvalue)
st.write("Prob(F-stat):", model_sm.f_pvalue)

st.write("AIC:", model_sm.aic)
st.write("BIC:", model_sm.bic)

# ======================
# UJI ASUMSI
# ======================
st.subheader("🧠 Uji Asumsi")
residual = y - model.predict(X)

# Normalitas
_, p = stats.shapiro(residual)
st.write("Normalitas p:", p)

# VIF
X_const = sm.add_constant(X)
vif = pd.DataFrame()
vif['Var'] = X_const.columns
vif['VIF'] = [variance_inflation_factor(X_const.values, i) for i in range(X_const.shape[1])]
st.dataframe(vif)

# Hetero
bp = het_breuschpagan(residual, X_const)
st.write("BP p:", bp[1])

# DW
dw = sm.stats.stattools.durbin_watson(residual)
st.write("DW:", dw)

# ======================
# VISUAL 3D
# ======================
st.subheader("🌐 Visualisasi 3D")
if len(selected_X) >= 2:
    x_axis = st.sidebar.selectbox("X Axis", selected_X)
    y_axis = st.sidebar.selectbox("Y Axis", selected_X, index=1)
    z_axis = st.sidebar.selectbox("Z Axis", ['Y'])

    size = st.sidebar.slider("Size", 5, 20, 10)

    fig = px.scatter_3d(df, x=x_axis, y=y_axis, z=z_axis)
    fig.update_traces(marker=dict(size=size))
    st.plotly_chart(fig)

st.success("Dashboard advanced siap 🚀")
