import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

MODEL_PATH = Path(__file__).parent / "house_price_model.joblib"

# These names must match the feature columns used to train the saved model.
FEATURE_COLUMNS = [
    "LivingArea",
    "BedroomsTotal",
    "BathroomsTotalInteger",
    "LotSizeSquareFeet",
]

st.set_page_config(
    page_title="Home Price Predictor",
    page_icon="🏠",
    layout="centered",
)

st.title("Home Price Predictor")
st.write("Enter the property's basic details to estimate its sale price.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Save your trained model as house_price_model.joblib "
            "in the same folder as app.py."
        )
    return joblib.load(MODEL_PATH)

with st.form("property_form"):
    living_area = st.number_input(
        "Living area (sq ft)",
        min_value=1,
        max_value=50000,
        value=1800,
        step=50,
    )
    beds = st.number_input(
        "Bedrooms",
        min_value=0,
        max_value=20,
        value=3,
        step=1,
    )
    baths = st.number_input(
        "Bathrooms",
        min_value=0,
        max_value=20,
        value=2,
        step=0,
    )
    lot_size = st.number_input(
        "Lot size (sq ft)",
        min_value=0,
        max_value=5000000,
        value=5000,
        step=250,
    )

    submitted = st.form_submit_button("Predict price")

if submitted:
    try:
        model = load_model()

        input_data = pd.DataFrame(
            [[living_area, beds, baths, lot_size]],
            columns=FEATURE_COLUMNS,
        )

        prediction = float(model.predict(input_data)[0])

        st.subheader("Estimated price")
        st.metric(
            label="Predicted sale price",
            value=f"${prediction:,.0f}",
        )
        st.caption(
            "This is a model estimate, not an appraisal or guaranteed sale price."
        )

    except FileNotFoundError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"Prediction failed: {e}")
