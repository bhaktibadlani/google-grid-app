import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# PAGE SETUP
st.set_page_config(page_title="Smart Grid AI", layout="centered")
st.title("⚡ AI Smart Grid Stability Predictor")
st.markdown("Use the sliders to adjust grid physics and see if the AI predicts a blackout.")

# 1. LOAD AND TRAIN (Cached so it only runs once!)
@st.cache_resource
def train_model():
    # Load Data
    data = pd.read_csv('Data_for_UCI_named.csv')
    data = data.drop(columns=['stab'])
    
    # Preprocessing
    encoder = LabelEncoder()
    data['stabf'] = encoder.fit_transform(data['stabf'])
    X = data.drop(columns=['stabf'])
    y = data['stabf']
    
    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train Model (Simple version for App)
    model = Sequential()
    model.add(Dense(64, input_dim=X_scaled.shape[1], activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    model.fit(X_scaled, y, epochs=20, batch_size=32, verbose=0)
    
    return model, scaler

# Show "Training..." spinner
with st.spinner('Initializing AI Model (This takes 10 seconds)...'):
    model, scaler = train_model()

st.success("AI Model Ready!")

# 2. USER INPUTS
st.sidebar.header("Grid Parameters")

# We only ask for the main ones to keep UI clean
tau1 = st.sidebar.slider("Reaction Time (Producer)", 0.5, 10.0, 2.0)
tau2 = st.sidebar.slider("Reaction Time (Consumer 1)", 0.5, 10.0, 2.0)
tau3 = st.sidebar.slider("Reaction Time (Consumer 2)", 0.5, 10.0, 2.0)
tau4 = st.sidebar.slider("Reaction Time (Consumer 3)", 0.5, 10.0, 2.0)

p1 = st.sidebar.slider("Power Output (Producer)", 1.0, 5.0, 3.5)
g1 = st.sidebar.slider("Price Elasticity (Gamma)", 0.05, 1.0, 0.5)

# For the hidden variables, we use averages so the user doesn't have to fill 12 sliders
input_data = np.array([[tau1, tau2, tau3, tau4, p1, -p1/3, -p1/3, -p1/3, g1, 0.5, 0.5, 0.5]])

# 3. PREDICTION
if st.button('Analyze Grid Stability'):
    # Scale Input
    input_scaled = scaler.transform(input_data)
    
    # Predict
    prediction_prob = model.predict(input_scaled)[0][0]
    
    st.divider()
    
    # Logic: 1 = Stable, 0 = Unstable
    # Note: Neural Network output > 0.5 is usually Stable (Class 1)
    
    if prediction_prob > 0.5:
        st.balloons()
        st.success(f"### Result: GRID STABLE")
        st.metric(label="Confidence Score", value=f"{prediction_prob:.2%}")
        st.info("The system simulates that the grid can handle these parameters.")
    else:
        st.error(f"### Result: GRID UNSTABLE")
        st.metric(label="Failure Probability", value=f"{(1-prediction_prob):.2%}")
        st.warning("Warning: Reaction times or Elasticity are too risky. Blackout imminent.")