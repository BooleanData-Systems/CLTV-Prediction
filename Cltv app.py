# streamlit_app.py
import io
import os
import gzip
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from snowflake.snowpark.context import get_active_session

# ------------------------
# PAGE CONFIG
# ------------------------
st.set_page_config(page_title="CLTV Status & Value Predictor", layout="wide")

# ------------------------
# CONSTANTS
# ------------------------
DB = 'CLTV_PREDICTION'
SCHEMA = 'CLTV_PREDICTION_SCHEMA'
TABLE = 'CLTV_PREDICTION_TABLE'
TARGET_COL = 'CLV_STATUS'
VALUE_COL = 'CLV'
CATEGORICAL_COLS = ['REGION', 'PREFERRED_CHANNEL']
NUMERIC_COLS_ALL = [
    'AGE','AVG_MONTHLY_SPEND','AVG_TRANSACTION_VALUE','CHURN_RISK_SCORE','CREDIT_SCORE',
    'DISCOUNT_USAGE_RATE','INCOME','INVESTMENT_BALANCE','LAST_PURCHASE_DAYS_AGO','LOGIN_FREQUENCY',
    'MISSED_PAYMENTS','NUM_PRODUCTS','REFERRALS_MADE','SAVINGS_BALANCE','TENURE_MONTHS','LOYALTY_POINTS'
]
TOP_FEATURES = [
    'AGE', 'INCOME', 'REGION', 'AVG_MONTHLY_SPEND', 'AVG_TRANSACTION_VALUE',
    'CREDIT_SCORE', 'NUM_PRODUCTS', 'TENURE_MONTHS', 'PREFERRED_CHANNEL', 'DISCOUNT_USAGE_RATE'
]
FRIENDLY = {
    'AGE': 'Age (years)',
    'INCOME': 'Annual Income',
    'REGION': 'Region',
    'AVG_MONTHLY_SPEND': 'Average Monthly Spend',
    'AVG_TRANSACTION_VALUE': 'Average Transaction Value',
    'CREDIT_SCORE': 'Credit Score',
    'NUM_PRODUCTS': 'Number of Products',
    'TENURE_MONTHS': 'Tenure (months)',
    'PREFERRED_CHANNEL': 'Preferred Channel',
    'DISCOUNT_USAGE_RATE': 'Discount Usage Rate'
}

def friendly(col):
    return FRIENDLY.get(col, col.replace('_', ' ').title())

# ------------------------
# LOAD DATA
# ------------------------
@st.cache_data(show_spinner=False)
def load_data():
    session = get_active_session()
    df = session.table(f'"{DB}"."{SCHEMA}"."{TABLE}"').to_pandas()
    df.columns = [c.upper() for c in df.columns]
    return df

df = load_data()

# ------------------------
# SNOWFLAKE STAGE PATH
# ------------------------
STAGE_NAME = "CLTV_STAGE"
MODEL_CLF_STAGE = f"@{STAGE_NAME}/clf_model.joblib.gz"
MODEL_REG_STAGE = f"@{STAGE_NAME}/reg_model.joblib.gz"
MODEL_ACC_STAGE = f"@{STAGE_NAME}/holdout_acc.txt.gz"

# ------------------------
# LOAD MODELS FROM STAGE
# ------------------------
def load_models_from_stage():
    session = get_active_session()
    try:
        tmp_dir = tempfile.mkdtemp()

        # Download files from Snowflake stage
        session.file.get(MODEL_CLF_STAGE, tmp_dir)
        session.file.get(MODEL_REG_STAGE, tmp_dir)
        session.file.get(MODEL_ACC_STAGE, tmp_dir)

        # Paths to downloaded files
        clf_gz_path = os.path.join(tmp_dir, "clf_model.joblib.gz")
        reg_gz_path = os.path.join(tmp_dir, "reg_model.joblib.gz")
        acc_gz_path = os.path.join(tmp_dir, "holdout_acc.txt.gz")

        # Load classifier
        with gzip.open(clf_gz_path, "rb") as f:
            clf = joblib.load(f)

        # Load regressor
        with gzip.open(reg_gz_path, "rb") as f:
            reg = joblib.load(f)

        # Load holdout accuracy
        with gzip.open(acc_gz_path, "rt") as f:
            holdout_acc = float(f.read().strip())

        return clf, reg, holdout_acc

    except Exception as e:
        st.error(f"Models not found in stage or could not be loaded.\nError: {e}")
        st.stop()

clf, reg, holdout_acc = load_models_from_stage()

# ------------------------
# SIDEBAR
# ------------------------
with st.sidebar:
    # Logo
    st.image(
        "https://booleandata.ai/wp-content/uploads/2022/09/Boolean-logo_Boolean-logo-USA-1.png",
        use_container_width=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # # Model accuracy
    # st.subheader("📊 Model Accuracy")
    # st.metric("Hold-out Accuracy", f"{holdout_acc:.2%}")

    # Spacer
    st.markdown("<br><br><br><br><br>", unsafe_allow_html=True)

    # About Us
    st.markdown("""
<div style="font-size:15px; line-height:1.4; color:#333;text-align: center;">
<h5 style="font-size:18px;">🚀 About Us</h5>
We leverage Snowflake to plan and design emerging data architectures that facilitate incorporation of high-quality and flexible data. 
<br><br>
These solutions lower costs and enhance output, designed to transform smoothly as your enterprise, and your data continue to increase over time.
</div>
    """, unsafe_allow_html=True)

    # Social media links
    st.markdown("""
<div style="text-align:center; display:flex; justify-content:center; gap:15px; margin-top:10px;">
<a href="https://booleandata.ai/" target="_blank">🌐</a>
<a href="https://www.facebook.com/Booleandata" target="_blank">
<img src="https://cdn-icons-png.flaticon.com/24/1384/1384005.png" width="24">
</a>
<a href="https://www.youtube.com/channel/UCd4PC27NqQL5v9-1jvwKE2w" target="_blank">
<img src="https://cdn-icons-png.flaticon.com/24/1384/1384060.png" width="24">
</a>
<a href="https://www.linkedin.com/company/boolean-data-systems" target="_blank">
<img src="https://cdn-icons-png.flaticon.com/24/145/145807.png" width="24">
</a>
</div>
    """, unsafe_allow_html=True)

# ------------------------
# MAIN PAGE
# ------------------------
st.title("CLTV Status & Value Predictor")

with st.form("predict_form"):
    cols_ui = st.columns(2)
    user_inputs = {}

    for i, colname in enumerate(TOP_FEATURES):
        c = cols_ui[i % 2]
        if colname in CATEGORICAL_COLS:
            choices = sorted(df[colname].dropna().astype(str).unique().tolist())
            user_inputs[colname] = c.selectbox(f"{friendly(colname)}", choices, index=0 if choices else None)
        else:
            series = df[colname].dropna()
            lo, hi = float(series.quantile(0.05)), float(series.quantile(0.95))
            default = float(series.median())
            if colname == "CREDIT_SCORE": lo, hi = 300, 762
            if colname == "AGE": lo, hi = 18, 100
            user_inputs[colname] = c.number_input(
                f"{friendly(colname)}",
                min_value=float(np.floor(lo)),
                max_value=float(np.ceil(hi)),
                value=float(default),
                step=1.0
            )

    submitted = st.form_submit_button("Predict CLV")

    if submitted:
        x_new = pd.DataFrame({k: [v] for k, v in user_inputs.items()})
        pred_status = clf.predict(x_new)[0]
        pred_proba = clf.predict_proba(x_new)[0]
        labels = clf.classes_
        pred_value = reg.predict(x_new)[0]
        pred_value = float(max(0.0, pred_value))

        st.success(f"Predicted CLV Status: **{pred_status}**")
        st.info(f"Predicted Lifetime Value (CLV): **${pred_value:,.2f}**")

        prob_df = pd.DataFrame({
            "CLV Status": labels,
            "Probability (%)": [round(p*100, 2) for p in pred_proba]
        })
        st.table(prob_df)
