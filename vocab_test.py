import streamlit as st
import pandas as pd
import random
import uuid
from datetime import datetime
import os
import numpy as np

# Config
DATA_FILE = "Uyghur_Word_List_With_Distractors.csv"
RESPONSE_FILE = "responses.csv"
THETA_FILE = "theta_estimates.csv"
NUM_QUESTIONS = 50

# Load CSV
@st.cache_data
def load_words():
    df = pd.read_csv(DATA_FILE)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df[:NUM_QUESTIONS]

# Estimate θ using log-likelihood grid search
def estimate_theta(responses):
    levels = 6 - np.array([r["level"] for r in responses])
    correct = np.array([r["is_correct"] for r in responses])
    theta_grid = np.arange(-4, 4.01, 0.1)
    log_likelihoods = []

    for theta in theta_grid:
        probs = 1 / (1 + np.exp(-(theta - levels)))
        ll = np.sum(correct * np.log(probs + 1e-8) + (1 - correct) * np.log(1 - probs + 1e-8))
        log_likelihoods.append(ll)

    best_index = int(np.argmax(log_likelihoods))
    return theta_grid[best_index]

# Session state setup
if "current_q" not in st.session_state:
    st.session_state.current_q = 0
    st.session_state.responses = []
    st.session_state.user_id = str(uuid.uuid4())[:8]
    st.session_state.df = load_words()

st.title("Uyghur Vocabulary Test")

df = st.session_state.df
row = df.iloc[st.session_state.current_q]

# Prepare and shuffle options
if f"options_{st.session_state.current_q}" not in st.session_state:
    shuffled = [row['Correct Meaning'], row['Distractor 1'], row['Distractor 2'], row['Distractor 3']]
    random.shuffle(shuffled)
    shuffled.append("I don't know")
    st.session_state[f"options_{st.session_state.current_q}"] = shuffled

options = st.session_state[f"options_{st.session_state.current_q}"]

# Display question
st.markdown(f"### Word {st.session_state.current_q + 1} of {NUM_QUESTIONS}")
st.markdown(f"**{row['Uyghur Word']}**")

selected = st.radio("Choose the correct meaning:", options)

if st.button("Submit"):
    is_correct = int(selected == row['Correct Meaning'])
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    st.session_state.responses.append({
        "user_id": st.session_state.user_id,
        "word": row['Uyghur Word'],
        "options": options,
        "selected_option": selected,
        "correct_option": row['Correct Meaning'],
        "is_correct": is_correct,
        "level": row['Level'],
        "timestamp": timestamp
    })

    st.session_state.current_q += 1

    # Done with all questions
    if st.session_state.current_q == NUM_QUESTIONS:
        # Save responses
        result_df = pd.DataFrame(st.session_state.responses)
        if os.path.exists(RESPONSE_FILE):
            result_df.to_csv(RESPONSE_FILE, mode='a', index=False, header=False)
        else:
            result_df.to_csv(RESPONSE_FILE, index=False)

        # Estimate θ
        theta = estimate_theta(st.session_state.responses)

        # Show result
        st.success("✅ Test complete. Thank you!")
        st.write("**Your session ID:**", st.session_state.user_id)
        st.write(f"**Estimated θ (vocabulary ability):** {theta:.2f}")

        # Save theta
        theta_row = pd.DataFrame([{
            "user_id": st.session_state.user_id,
            "theta": theta,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }])

        if os.path.exists(THETA_FILE):
            theta_row.to_csv(THETA_FILE, mode='a', index=False, header=False)
        else:
            theta_row.to_csv(THETA_FILE, index=False)

        st.stop()

    st.rerun()
