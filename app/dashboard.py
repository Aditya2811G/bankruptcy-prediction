import streamlit as st
import pandas as pd
import requests
import os
import sys
import matplotlib.pyplot as plt
import json

# Ensure project root in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_loader import load_config
from src.preprocessor import BankruptcyPreprocessor
from src.model import load_model

# Streamlit Page Setup
st.set_page_config(
    page_title="Bankruptcy Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Design Aesthetics
st.markdown("""
<style>
    .main-title {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #FF4B4B, #FF8F8F);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1.1rem;
        color: #7d8597;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        padding: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
    }
    .danger-text {
        color: #FF4B4B;
        font-weight: bold;
    }
    .success-text {
        color: #00C851;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

API_URL = os.getenv("API_URL", "http://localhost:8000")

# Local fallback load logic
@st.cache_resource
def load_local_model_and_preprocessor():
    """Loads preprocessor and model locally as fallback if API is offline."""
    try:
        config = load_config()
        paths = config["paths"]
        
        preprocessor = BankruptcyPreprocessor()
        preprocessor.load(
            model_dir=paths["model_dir"],
            scaler_name=paths["scaler_name"],
            features_name=paths["features_name"]
        )
        
        model = load_model(
            model_dir=paths["model_dir"],
            model_name=paths["model_name"]
        )
        return model, preprocessor, config
    except Exception as e:
        return None, None, None

# Try loading local resources
local_model, local_preprocessor, local_config = load_model_and_preprocessor()

# Verify API status
api_online = False
try:
    response = requests.get(f"{API_URL}/health", timeout=2)
    if response.status_code == 200:
        api_online = True
except Exception:
    pass

# Title Section
st.markdown("<h1 class='main-title'>Bankruptcy Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Production-grade corporate solvency evaluation using machine learning ensembles</p>", unsafe_allow_html=True)

# Sidebar Info
with st.sidebar:
    st.image("https://img.icons8.com/isometric-line/100/warning-shield.png", width=60)
    st.markdown("### System Architecture")
    
    # Render API Status
    if api_online:
        st.markdown(f"API Server Status: <span class='success-text'>● ONLINE</span>", unsafe_allow_html=True)
        st.caption(f"Connected to API Gateway: {API_URL}")
    else:
        st.markdown(f"API Server Status: <span class='danger-text'>○ OFFLINE</span>", unsafe_allow_html=True)
        if local_model is not None:
            st.caption("Running in Local Embedded Mode (loaded model into app context)")
        else:
            st.error("No model found. Train model or launch FastAPI backend.")
            
    st.markdown("---")
    
    st.markdown("### Top Contributing Features")
    st.caption("Financial ratios with highest diagnostic power:")
    st.write("1. ROA(C) before Interest")
    st.write("2. Operating Gross Margin")
    st.write("3. Debt Ratio %")
    st.write("4. Net Value Growth Rate")
    st.write("5. Borrowing Dependency")

# Main Content: Tabs
tab1, tab2, tab3 = st.tabs(["📊 Single Company Diagnostics", "📁 Batch Prediction CSV", "⚙️ Model Reports"])

with tab1:
    st.markdown("### Enter Financial Ratios")
    st.write("Input the company's financial indicators below to evaluate risk:")
    
    # Group inputs in columns
    col1, col2, col3 = st.columns(3)
    
    # We will pick 9 representative features for the UI to prevent clutter, and default the rest
    with col1:
        roa_c = st.number_input("ROA(C) before interest & dep.", min_value=0.0, max_value=1.0, value=0.46, step=0.01)
        gross_margin = st.number_input("Operating Gross Margin", min_value=0.0, max_value=1.0, value=0.60, step=0.01)
        debt_ratio = st.number_input("Debt Ratio %", min_value=0.0, max_value=1.0, value=0.12, step=0.01)
        
    with col2:
        roa_a = st.number_input("ROA(A) before interest & tax", min_value=0.0, max_value=1.0, value=0.51, step=0.01)
        interest_rate = st.number_input("After-tax Net Interest Rate", min_value=0.0, max_value=1.0, value=0.80, step=0.01)
        borrowing_dep = st.number_input("Borrowing Dependency", min_value=0.0, max_value=1.0, value=0.37, step=0.01)
        
    with col3:
        roa_b = st.number_input("ROA(B) before interest & tax", min_value=0.0, max_value=1.0, value=0.51, step=0.01)
        sales_margin = st.number_input("Realized Sales Gross Margin", min_value=0.0, max_value=1.0, value=0.60, step=0.01)
        net_worth_assets = st.number_input("Net Worth / Assets Ratio", min_value=0.0, max_value=1.0, value=0.88, step=0.01)

    if st.button("Evaluate Solvency Risk", type="primary"):
        # Build payload
        input_payload = {
            "ROA(C) before interest and depreciation before interest": roa_c,
            "ROA(A) before interest and % after tax": roa_a,
            "ROA(B) before interest and depreciation after tax": roa_b,
            "Operating Gross Margin": gross_margin,
            "Realized Sales Gross Margin": sales_margin,
            "After-tax net Interest Rate": interest_rate,
            "Debt ratio": debt_ratio,
            "Borrowing dependency": borrowing_dep,
            "Net Value/Assets": net_worth_assets
        }
        
        # Predict
        is_bankrupt = None
        prob = None
        
        if api_online:
            try:
                res = requests.post(f"{API_URL}/predict", json={"features": input_payload})
                if res.status_code == 200:
                    data = res.json()
                    is_bankrupt = data["is_bankrupt"]
                    prob = data["bankruptcy_probability"]
            except Exception as e:
                st.error(f"API request failed: {e}. Attempting local fallback.")
                
        # Local fallback execution
        if prob is None and local_model is not None:
            # Construct dummy full row
            orig_features = getattr(local_preprocessor.scaler, "feature_names_in_", [])
            full_row = {}
            for col in orig_features:
                clean_col = col.strip()
                full_row[col] = input_payload.get(clean_col, 0.0)
                
            df_inst = pd.DataFrame([full_row])
            processed = local_preprocessor.transform(df_inst)
            prob = float(local_model.predict_proba(processed)[0, 1])
            is_bankrupt = int(local_model.predict(processed)[0])
            
        # Display Result
        if prob is not None:
            st.markdown("---")
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                st.markdown("### Risk Diagnostic")
                if is_bankrupt == 1 or prob > 0.5:
                    st.markdown("<h2 class='danger-text'>⚠️ High Bankruptcy Risk</h2>", unsafe_allow_html=True)
                    st.warning(f"Company shows critical signs of financial distress. Model probability is **{prob:.2%}**.")
                else:
                    st.markdown("<h2 class='success-text'>✅ Solvency Confirmed</h2>", unsafe_allow_html=True)
                    st.success(f"Company exhibits stable financial metrics. Solvency probability is **{(1-prob):.2%}**.")
            
            with res_col2:
                # Simple gauge drawing using progress bar
                st.markdown("### Risk Level Gauge")
                st.metric(label="Bankruptcy Probability", value=f"{prob:.2%}")
                st.progress(prob)
        else:
            st.error("Solvency risk evaluation failed. Ensure the model has been trained.")

with tab2:
    st.markdown("### Bulk CSV Solvency Checker")
    st.write("Upload a CSV file containing multiple companies' financial ratios to execute batch predictions.")
    
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    
    if uploaded_file is not None:
        raw_upload = pd.read_csv(uploaded_file)
        st.write(f"Uploaded CSV shape: {raw_upload.shape}")
        st.dataframe(raw_upload.head())
        
        if st.button("Run Batch Prediction", type="primary"):
            predictions = []
            probs = []
            
            if api_online:
                try:
                    # Prepare API payload
                    instances = []
                    for _, row in raw_upload.iterrows():
                        instances.append({"features": row.to_dict()})
                        
                    res = requests.post(f"{API_URL}/predict_batch", json={"instances": instances})
                    if res.status_code == 200:
                        batch_res = res.json()["predictions"]
                        predictions = [p["is_bankrupt"] for p in batch_res]
                        probs = [p["bankruptcy_probability"] for p in batch_res]
                except Exception as e:
                    st.error(f"API Batch request failed: {e}. Running local fallback.")
                    
            if len(probs) == 0 and local_model is not None:
                # Local fallback batch run
                # Clean columns
                original_cols = getattr(local_preprocessor.scaler, "feature_names_in_", [])
                # Re-align raw_upload columns to original_cols
                aligned_df = pd.DataFrame(index=raw_upload.index)
                for col in original_cols:
                    clean_col = col.strip()
                    # Find a column in upload that matches clean_col
                    matching_col = [c for c in raw_upload.columns if c.strip() == clean_col]
                    if matching_col:
                        aligned_df[col] = raw_upload[matching_col[0]]
                    else:
                        aligned_df[col] = 0.0
                
                processed = local_preprocessor.transform(aligned_df)
                probs = local_model.predict_proba(processed)[:, 1].tolist()
                predictions = local_model.predict(processed).tolist()
                
            if len(probs) > 0:
                output_df = raw_upload.copy()
                output_df["Bankruptcy_Probability"] = probs
                output_df["Predicted_Bankrupt"] = predictions
                
                st.markdown("### Batch Results Summary")
                
                # Summary cards
                tot_comp = len(output_df)
                bankrupts = sum(1 for x in predictions if x == 1)
                st.write(f"Diagnosed {tot_comp} companies. Identified **{bankrupts}** at high risk ({bankrupts/tot_comp:.1%}).")
                
                st.dataframe(output_df[["Bankruptcy_Probability", "Predicted_Bankrupt"] + list(raw_upload.columns[:3])].head(10))
                
                # Download link
                csv_data = output_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Annotated Predictions CSV",
                    data=csv_data,
                    file_name="bankruptcy_predictions_output.csv",
                    mime="text/csv"
                )
            else:
                st.error("Batch processing failed. Make sure dataset shape matches expected features.")

with tab3:
    st.markdown("### Model Diagnostics & Reports")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Performance Metrics")
        metrics_path = "reports/metrics.json"
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                metrics = json.load(f)
            st.json(metrics)
        else:
            st.info("No training metrics metrics.json found. Run model training pipeline first.")
            
    with col2:
        st.markdown("#### Evaluation Curves")
        roc_path = "reports/roc_curve.png"
        pr_path = "reports/precision_recall_curve.png"
        
        if os.path.exists(roc_path):
            st.image(roc_path, caption="Receiver Operating Characteristic (ROC) Curve")
        if os.path.exists(pr_path):
            st.image(pr_path, caption="Precision-Recall Curve (Crucial for Imbalance)")
            
    st.markdown("---")
    st.markdown("#### Explainability Summary (SHAP)")
    shap_path = "reports/shap_summary.png"
    if os.path.exists(shap_path):
        st.image(shap_path, caption="SHAP Summary Plot - Feature Importance Details")
    else:
        st.info("No SHAP explainability plot found. Install `shap` and execute pipeline to generate SHAP values.")
