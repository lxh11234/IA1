# Load the new model
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from io import BytesIO

# =========================================================
# Page config
# =========================================================
st.set_page_config(
    page_title="Inadequate Analgesia Predictor",
    page_icon="💊",
    layout="wide"
)

# =========================================================
# CSS styling
# =========================================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 0.3rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #475569;
        margin-bottom: 1rem;
    }
    .result-card {
        padding: 18px 18px 12px 18px;
        border-radius: 16px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.04);
        margin-top: 8px;
        margin-bottom: 12px;
    }
    .high-risk {
        background: #fff1f2;
        border-left: 8px solid #e11d48;
    }
    .low-risk {
        background: #ecfdf5;
        border-left: 8px solid #10b981;
    }
    .small-note {
        color: #**748b;
        font-size: 0.92rem;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# Title
# =========================================================
st.markdown('<div class="main-header">Inadequate Analgesia Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Only continuous variables are standardized; categorical variables remain unchanged. '
    'Enter raw values to get the predicted risk.</div>',
    unsafe_allow_html=True
)

# =========================================================
# Load model and scaler
# =========================================================
@st.cache_resource
def load_objects():
    scaler = joblib.load("standard_scaler.pkl")
    model = joblib.load("ensemble_model.pkl")
    return scaler, model

try:
    scaler, model = load_objects()
except Exception as e:
    st.error(f"Failed to load model or scaler: {e}")
    st.stop()

# =========================================================
# Feature definitions
# =========================================================
cont_cols = ['PCS', 'Amount_of_bleeding', 'Pre_NRS', 'Duration_of_surgery']
cat_cols = ['neurovascular_injury', 'PCA', 'Anesthesia_type', 'OFA']
feature_names = cont_cols + cat_cols

# =========================================================
# Load raw X_test for SHAP background
# =========================================================
@st.cache_data
def load_test_data():
    return pd.read_csv("X_test.csv")

try:
    X_test = load_test_data()
except Exception as e:
    st.error(f"Failed to load X_test.csv: {e}")
    st.stop()

# =========================================================
# Preprocess: only standardize continuous variables
# =========================================================
def preprocess_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    missing_cols = [col for col in feature_names if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Standardize only continuous variables
    scaled_cont = scaler.transform(df[cont_cols])
    df_cont = pd.DataFrame(scaled_cont, columns=cont_cols, index=df.index)

    # Keep categorical/binary variables unchanged
    df_cat = df[cat_cols].copy()

    # Combine in training order
    final_df = pd.concat([df_cont, df_cat], axis=1)[feature_names]
    return final_df

# Preprocess X_test for SHAP
try:
    X_test_processed = preprocess_features(X_test)
except Exception as e:
    st.error(f"Failed to preprocess X_test.csv: {e}")
    st.stop()

# SHAP background: use a small sample for speed
background_size = min(100, len(X_test_processed))
background = shap.sample(X_test_processed, background_size, random_state=42)

# =========================================================
# Helper functions
# =========================================================
def get_positive_class_index(model):
    """
    Return index of class 1 if possible.
    If classes_ doesn't exist, assume binary output [0, 1].
    """
    if hasattr(model, "classes_"):
        classes = list(model.classes_)
        if 1 in classes:
            return classes.index(1)
        # fallback to the last class
        return len(classes) - 1
    return 1

def extract_shap_for_class(shap_values, expected_value, class_idx):
    """
    Handle different SHAP return formats for multi-class/binary classification.
    """
    # Most common for KernelExplainer + predict_proba: list of arrays
    if isinstance(shap_values, list):
        vals = shap_values[class_idx][0]
        base = expected_value[class_idx]
        return vals, base

    # Sometimes ndarray: (n_samples, n_features, n_classes)
    arr = np.array(shap_values)
    if arr.ndim == 3:
        vals = arr[0, :, class_idx]
        base = expected_value[class_idx] if isinstance(expected_value, (list, np.ndarray)) else expected_value
        return vals, base

    # Fallback: (n_samples, n_features)
    vals = arr[0]
    base = expected_value[class_idx] if isinstance(expected_value, (list, np.ndarray)) else expected_value
    return vals, base

def render_result_card(pred_class, risk_pct):
    if pred_class == 1:
        card_class = "high-risk"
        title = "High Risk of Inadequate Analgesia"
        message = f"The model predicts a **high risk**. Estimated probability of Inadequate Analgesia: **{risk_pct:.1f}%**."
    else:
        card_class = "low-risk"
        title = "Low Risk of Inadequate Analgesia"
        message = f"The model predicts a **low risk**. Estimated probability of Inadequate Analgesia: **{risk_pct:.1f}%**."

    st.markdown(
        f"""
        <div class="result-card {card_class}">
            <div style="font-size:1.2rem;font-weight:800;margin-bottom:6px;">{title}</div>
            <div style="font-size:1.02rem;line-height:1.6;">{message}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

# =========================================================
# Layout
# =========================================================
col1, col2 = st.columns([1.1, 1.2])

with col1:
    st.subheader("Input Features")

    PCS = st.number_input("PCS", min_value=0.0, max_value=120.0, value=32.0, step=0.1)
    Amount_of_bleeding = st.number_input("Amount_of_bleeding", min_value=0.0, max_value=3000.0, value=50.0, step=1.0)
    Pre_NRS = st.number_input("Pre_NRS", min_value=0.0, max_value=100.0, value=3.0, step=0.1)
    Duration_of_surgery = st.number_input("Duration_of_surgery", min_value=0.0, max_value=100.0, value=1.0, step=0.1)

    neurovascular_injury = st.selectbox(
        "neurovascular_injury (NO / YES)",
        options=[0, 1],
        format_func=lambda x: "NO" if x == 0 else "YES"
    )
    PCA = st.selectbox(
        "PCA (NO / YES)",
        options=[0, 1],
        format_func=lambda x: "NO" if x == 0 else "YES"
    )
    Anesthesia_type = st.selectbox(
        "Anesthesia_type (Regional_anesthesia / General_anesthesia)",
        options=[0, 1],
        format_func=lambda x: "Regional_anesthesia" if x == 0 else "General_anesthesia"
    )
    OFA = st.selectbox(
        "OFA (NO / YES)",
        options=[0, 1],
        format_func=lambda x: "NO" if x == 0 else "YES"
    )

    st.caption("Note: Only continuous variables are standardized before prediction.")

with col2:
    st.subheader("Prediction Results")

    raw_input = pd.DataFrame([{
        "PCS": PCS,
        "Amount_of_bleeding": Amount_of_bleeding,
        "Pre_NRS": Pre_NRS,
        "Duration_of_surgery": Duration_of_surgery,
        "neurovascular_injury": neurovascular_injury,
        "PCA": PCA,
        "Anesthesia_type": Anesthesia_type,
        "OFA": OFA
    }])

    if st.button("Predict", type="primary"):
        try:
            # Preprocess input
            processed_input = preprocess_features(raw_input)

            # Predict
            X_model = processed_input.values
            predicted_class = model.predict(X_model)[0]
            predicted_proba = model.predict_proba(X_model)[0]

            pos_idx = get_positive_class_index(model)
            risk = float(predicted_proba[pos_idx])   # class 1 probability
            no_risk = float(predicted_proba[1 - pos_idx]) if len(predicted_proba) > 1 else 1 - risk

            # Highlighted result card
            render_result_card(predicted_class, risk * 100)

            # Risk gauge
            st.write("### Risk Gauge")
            st.progress(risk)
            st.write(f"**Inadequate Analgesia Risk:** {risk*100:.1f}%")
            st.write(f"**No Inadequate Analgesia:** {no_risk*100:.1f}%")

            # Metrics
            m1, m2 = st.columns(2)
            m1.metric("Predicted Class", str(int(predicted_class)))
            m2.metric("Risk (%)", f"{risk*100:.1f}")

            # Show raw vs processed input
            with st.expander("View input values"):
                st.write("#### Raw input")
                st.dataframe(raw_input, use_container_width=True)

                st.write("#### Processed input (only continuous variables standardized)")
                st.dataframe(processed_input, use_container_width=True)

            # Advice
            if predicted_class == 1:
                st.error(
                    f"According to the model, this sample is at **high risk** of Inadequate Analgesia "
                    f"({risk*100:.1f}%)."
                )
            else:
                st.success(
                    f"According to the model, this sample is at **low risk** of Inadequate Analgesia "
                    f"({risk*100:.1f}%)."
                )

            # =========================================================
            # SHAP explanation
            # =========================================================
            st.subheader("SHAP Explanation")
            st.markdown('<div class="small-note">Waterfall plot shows how each feature pushes the prediction toward higher or lower risk.</div>', unsafe_allow_html=True)

            with st.spinner("Calculating SHAP values..."):
                # KernelExplainer is model-agnostic but can be slow
                explainer = shap.KernelExplainer(model.predict_proba, background.values)

                # Use a small nsamples value for web responsiveness
                shap_values = explainer.shap_values(X_model, nsamples=100)

                shap_contrib, base_value = extract_shap_for_class(
                    shap_values=shap_values,
                    expected_value=explainer.expected_value,
                    class_idx=pos_idx
                )

                # Build SHAP explanation object for waterfall plot
                explanation = shap.Explanation(
                    values=shap_contrib,
                    base_values=base_value,
                    data=processed_input.iloc[0].values,
                    feature_names=feature_names
                )

                # Waterfall plot (better for web display than force plot)
                fig = plt.figure(figsize=(10, 6))
                shap.plots.waterfall(explanation, max_display=8, show=False)
                st.pyplot(fig, bbox_inches="tight")
                plt.close(fig)

                # Optional: show SHAP contributions table
                shap_df = pd.DataFrame({
                    "Feature": feature_names,
                    "SHAP value": shap_contrib
                }).sort_values(by="SHAP value", key=lambda s: np.abs(s), ascending=False)

                with st.expander("View SHAP values table"):
                    st.dataframe(shap_df, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")
