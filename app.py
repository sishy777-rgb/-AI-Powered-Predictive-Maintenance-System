import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import random

# Page config
st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide"
)

# Load model and scaler
@st.cache_resource
def load_model():
    model = joblib.load('xgb_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

@st.cache_data
def load_data():
    columns = ['engine_id', 'cycle', 'op_setting1', 'op_setting2', 'op_setting3'] + \
              [f'sensor_{i}' for i in range(1, 22)]
    df = pd.read_csv('train_FD001.txt', sep=r'\s+', header=None, engine='python')
    df = df.dropna(axis=1, how='all')
    df.columns = columns
    df['engine_id'] = df['engine_id'].astype(int)
    df['cycle'] = df['cycle'].astype(int)
    max_cycles = df.groupby('engine_id')['cycle'].max().reset_index()
    max_cycles.columns = ['engine_id', 'max_cycle']
    df = df.merge(max_cycles, on='engine_id')
    df['RUL'] = df['max_cycle'] - df['cycle']
    df = df.drop(columns=['max_cycle'])
    return df

def get_alert(rul):
    if rul <= 30:
        return "🔴 CRITICAL", "red"
    elif rul <= 60:
        return "🟡 WARNING", "orange"
    else:
        return "🟢 NORMAL", "green"

model, scaler = load_model()
df = load_data()

drop_sensors = ['sensor_1', 'sensor_5', 'sensor_6', 'sensor_8', 'sensor_10',
                'sensor_13', 'sensor_15', 'sensor_16', 'sensor_18', 'sensor_19']
feature_cols = [col for col in df.columns
                if col not in ['engine_id', 'cycle', 'RUL'] + drop_sensors]

# ---- HEADER ----
st.title("⚙️ Predictive Maintenance System")
st.markdown("**NASA CMAPSS Turbofan Engine Dataset** — Real-time RUL Prediction & Alert System")
st.markdown("---")

# ---- FLEET OVERVIEW ----
st.header("🛩️ Fleet Health Overview")

num_engines = st.slider("Select number of engines to monitor", 5, 20, 10)
random.seed(42)
selected_engines = random.sample(list(df['engine_id'].unique()), num_engines)

results = []
for engine_id in selected_engines:
    engine_data = df[df['engine_id'] == engine_id]
    max_cycle = engine_data['cycle'].max()
    random_cycle = random.randint(1, max_cycle)
    row = engine_data[engine_data['cycle'] == random_cycle][feature_cols]
    row_scaled = scaler.transform(row)
    pred_rul = float(model.predict(row_scaled)[0])
    pred_rul = max(0, min(125, pred_rul))
    alert, color = get_alert(pred_rul)
    results.append({
        'Engine ID': engine_id,
        'Current Cycle': random_cycle,
        'Max Cycle': max_cycle,
        'Predicted RUL': round(pred_rul, 1),
        'Status': alert
    })

results_df = pd.DataFrame(results)

# Summary metrics
col1, col2, col3 = st.columns(3)
critical = len(results_df[results_df['Status'].str.contains('CRITICAL')])
warning = len(results_df[results_df['Status'].str.contains('WARNING')])
normal = len(results_df[results_df['Status'].str.contains('NORMAL')])

col1.metric("🔴 Critical", critical, help="Needs immediate maintenance")
col2.metric("🟡 Warning", warning, help="Plan maintenance soon")
col3.metric("🟢 Normal", normal, help="Engine healthy")

st.dataframe(results_df, use_container_width=True)

# ---- ENGINE DEEP DIVE ----
st.markdown("---")
st.header("🔍 Engine Deep Dive")

selected_engine = st.selectbox("Select an engine to analyze", sorted(df['engine_id'].unique()))
engine_df = df[df['engine_id'] == selected_engine]

col1, col2 = st.columns(2)

with col1:
    # Sensor trends
    st.subheader("Sensor Trends Over Time")
    sensor_choice = st.selectbox("Choose sensor", ['sensor_11', 'sensor_4', 'sensor_9', 'sensor_12', 'sensor_7'])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(engine_df['cycle'], engine_df[sensor_choice], color='steelblue')
    ax.set_xlabel('Cycle')
    ax.set_ylabel('Reading')
    ax.set_title(f'{sensor_choice} — Engine {selected_engine}')
    st.pyplot(fig)

with col2:
    # RUL prediction at each cycle
    st.subheader("Predicted RUL Over Engine Life")
    sample_cycles = engine_df.iloc[::5]  # every 5th row
    scaled_cycles = scaler.transform(sample_cycles[feature_cols])
    rul_preds = model.predict(scaled_cycles)
    rul_preds = np.clip(rul_preds, 0, 125)

    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.plot(sample_cycles['cycle'], rul_preds, color='tomato')
    ax2.axhline(y=30, color='red', linestyle='--', label='Critical threshold')
    ax2.axhline(y=60, color='orange', linestyle='--', label='Warning threshold')
    ax2.set_xlabel('Cycle')
    ax2.set_ylabel('Predicted RUL')
    ax2.set_title(f'RUL Prediction — Engine {selected_engine}')
    ax2.legend()
    st.pyplot(fig2)

st.markdown("---")
st.caption("Built with XGBoost + Streamlit | NASA CMAPSS Dataset | Predictive Maintenance Project")