import streamlit as st
import pandas as pd
import joblib

# Load the NEW .pkl files you just generated
model = joblib.load('survival_model_fin.pkl')
scaler = joblib.load('scaler_fin.pkl')

# Map AI output to ranges based on the CFPB survey bins
zone_day_map = {
    0: "0 - 60 Days",      # High Risk (Matches "Less than 2 months")
    1: "90 - 180 Days",    # Moderate (Matches "3-6 months")
    2: "180+ Days"         # Resilient (Matches "6+ months")
}

st.title("Emergency Buffer Calculator")

size = st.slider("Family Size", 1, 8, 1)
habit = st.slider("Savings Habit (1: Never, 6: Always)", 1, 6, 1)
debt = st.slider("Debt/Bills Burden (0: Low, 10: High)", 0, 10, 0)
fin_confidence = st.slider("Financial Knowledge (1-5)", 1, 5, 3)
rent_burden = st.slider("Rent/Mortgage Burden (0: Low, 10: High)", 0, 10, 0)

if st.button("Calculate Risk"):
    # (habit * 12): You are giving Savings a high "weight." Since habit goes from 1 to 6, this creates a base score between 12 and 72. This confirms that being a "saver" is the strongest indicator of a high FWB score.
    
    #(30 - debt * 4): You are giving Debt a negative weight. It starts at a "neutral" 30 and subtracts points as the debt slider increases. If a user has 0 debt, they get a +30 bonus; if they have a 10 (max debt), they lose 40 points, effectively punishing the score for bad debt habits.
    fwb_approx = (habit * 10) + (fin_confidence * 5) - (rent_burden * 4) + (50 - debt * 2)
    fwb_approx = max(10, min(fwb_approx, 95))
    
    #Standard data science technique called Clamping or Clipping. For scale to ve (0-100)
    connect_burden = debt * 10 
    
    user_input = pd.DataFrame([[size, habit, connect_burden, fwb_approx]], 
                              columns=['PPHHSIZE', 'SAVEHABIT', 'CONNECT_BURDEN', 'FWBscore'])
    
    # AI Inference
    user_scaled = scaler.transform(user_input)
    predicted_zone = model.predict(user_scaled)[0]
    
    # Display results as ranges
    range_text = zone_day_map[predicted_zone]
    
    st.subheader(f"Predicted Survival Buffer: {range_text}")
    
    # Clean UI Status
    if predicted_zone == 0:
        st.error("RISK STATUS: [HIGH] - Immediate intervention suggested.")
    elif predicted_zone == 1:
        st.warning("RISK STATUS: [MODERATE] - Some buffer available.")
    else:
        st.success("RISK STATUS: [RESILIENT] - Strong financial foundation.")