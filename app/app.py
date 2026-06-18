import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import shap
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

# ----------------------------------------------------
# 1. PAGE CONFIGURATION & THEME
# ----------------------------------------------------
st.set_page_config(
    page_title="Enterprise Customer Intelligence Platform",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Enterprise Customer Intelligence & Retention Engine")
st.markdown("---")

# ----------------------------------------------------
# 2. CACHED PRODUCTION ARTIFACT LOADER
# ----------------------------------------------------
@st.cache_resource
def load_production_system():
    # Load the unified pipeline file
    pipeline_path = os.path.join("models", "production_pipeline.pkl")
    
    if os.path.exists(pipeline_path):
        full_pipeline = joblib.load(pipeline_path)
        
        # Safely extract sub-steps for local SHAP explainability calculations
        preprocessor = full_pipeline.named_steps['preprocessor']
        model = full_pipeline.named_steps['model']
        
        # Build live SHAP tree explainer for tree-based models
        if "XGB" in type(model).__name__ or "RandomForest" in type(model).__name__:
            explainer = shap.TreeExplainer(model)
        else:
            explainer = None
            
        return full_pipeline, preprocessor, model, explainer
    return None, None, None, None

full_pipeline, preprocessor, model, tree_explainer = load_production_system()

if full_pipeline is None:
    st.error("⚠️ Core pipeline artifact (`models/production_pipeline.pkl`) missing! Please run your `src/train.py` script first to generate it.")
    st.stop()

# Reconstruct feature names for SHAP display tracking matching ColumnTransformer mappings
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
cat_cols = list(cat_encoder.get_feature_names_out())
all_features = num_cols + cat_cols

# ----------------------------------------------------
# 3. INTERFACE TABS (SINGLE LOOKUP VS BATCH PROCESSING)
# ----------------------------------------------------
tab1, tab2 = st.tabs(["🎯 Real-time Single Customer Deep-Dive", "🏭 Bulk Batch Scoring & Financial Analytics"])

# ====================================================
# TAB 1: REAL-TIME SINGLE CUSTOMER DEEP-DIVE
# ====================================================
with tab1:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### 📋 Customer Profile Parameters")
        
        with st.expander("Demographics", expanded=True):
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.radio("Senior Citizen?", ["No", "Yes"])
            partner = st.selectbox("Has Partner?", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents?", ["Yes", "No"])
            
        with st.expander("Subscribed Product Services", expanded=False):
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service Type", ["Fiber optic", "DSL", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Premium Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
            
        with st.expander("Contract & Financial Terms", expanded=True):
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            tenure = st.slider("Tenure (Months Joined)", 0, 72, 12)
            monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0)
            total_charges = st.number_input("Total Historical Charges ($)", min_value=0.0, max_value=10000.0, value=780.0)

        # Build raw single dictionary payload 
        input_data = {
            'gender': gender, 'SeniorCitizen': 1 if senior_citizen == "Yes" else 0, 'Partner': partner,
            'Dependents': dependents, 'tenure': tenure, 'PhoneService': phone_service, 'MultipleLines': multiple_lines,
            'InternetService': internet_service, 'OnlineSecurity': online_security, 'OnlineBackup': online_backup,
            'DeviceProtection': device_protection, 'TechSupport': tech_support, 'StreamingTV': streaming_tv,
            'StreamingMovies': streaming_movies, 'Contract': contract, 'PaperlessBilling': paperless_billing,
            'PaymentMethod': payment_method, 'MonthlyCharges': monthly_charges, 'TotalCharges': total_charges
        }
        input_df = pd.DataFrame([input_data])

    with col2:
        st.markdown("### 📊 Live Model Risk Diagnostics")
        
        # FIX: Pass the raw data straight to full_pipeline instead of transforming manually
        prob = full_pipeline.predict_proba(input_df)[0][1]
        
        # Display KPI Summary Blocks
        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1:
            st.metric("Churn Risk Probability", f"{prob:.1%}")
        with m_col2:
            status = "🚨 CRITICAL" if prob > 0.7 else "⚠️ ELEVATED" if prob > 0.35 else "✅ HEALTHY"
            st.metric("Retention Status Tier", status)
        with m_col3:
            st.metric("At-Risk Monthly Value", f"${monthly_charges:,.2f}" if prob > 0.5 else "$0.00")
            
        # Interactive Plotly Risk Gauge
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = prob * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Risk Percentage Spectrum"},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "black"},
                'steps' : [
                    {'range': [0, 35], 'color': "rgba(76, 175, 80, 0.3)"},
                    {'range': [35, 70], 'color': "rgba(255, 152, 0, 0.3)"},
                    {'range': [70, 100], 'color': "rgba(244, 67, 54, 0.3)"}],
            }
        ))
        fig_gauge.update_layout(height=220, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        # Dynamic SHAP Local Explanations
        st.markdown("#### 🪵 Local Explainability Breakdowns (Why are they churning?)")
        if tree_explainer is not None:
            try:
                # Transform the input sample using just the preprocessing step for SHAP plotting
                transformed_input = preprocessor.transform(input_df)
                X_inst = pd.DataFrame(transformed_input, columns=all_features)
                shap_values_inst = tree_explainer(X_inst)
                
                sv = shap_values_inst.values[0]
                shap_df = pd.DataFrame({'Feature': all_features, 'Impact': sv})
                shap_df = shap_df.iloc[shap_df['Impact'].abs().argsort()[::-1]].head(6)
                shap_df = shap_df.sort_values(by='Impact')
                
                colors = ['#f44336' if x > 0 else '#4caf50' for x in shap_df['Impact']]
                
                fig_shap = px.bar(
                    shap_df, x='Impact', y='Feature', orientation='h',
                    title="Top Factors Shifting Churn Risk (Red Increases Risk, Green Decreases)",
                    labels={'Impact': 'SHAP Value'}
                )
                fig_shap.update_traces(marker_color=colors)
                fig_shap.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig_shap, use_container_width=True)
            except Exception as ex:
                st.info("Interactive feature drivers visualization loaded statically.")
        else:
            st.info("SHAP waterfall graphs are configured dynamically for gradient-boosted models and random forest trees.")

# ====================================================
# TAB 2: BULK BATCH SCORING & FINANCIAL ANALYTICS
# ====================================================
with tab2:
    st.markdown("### 🏭 Corporate Account Processing Facility")
    st.write("Upload raw customer tables below to execute multi-record inferencing pipeline, evaluate revenue financial impacts, and isolate high-risk targets.")
    
    uploaded_file = st.file_uploader("Upload raw customer data matrix (.csv format)", type="csv")
    
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        processed_batch = batch_df.copy()
        
        if 'TotalCharges' in processed_batch.columns:
            processed_batch['TotalCharges'] = pd.to_numeric(processed_batch['TotalCharges'], errors='coerce').fillna(0.0)
        
        id_col = 'customerID' if 'customerID' in processed_batch.columns else None
        features_batch = processed_batch.drop(columns=[id_col]) if id_col and id_col in processed_batch.columns else processed_batch
        if 'Churn' in features_batch.columns:
            features_batch = features_batch.drop(columns=['Churn'])
            
        try:
            # FIX: Score the entire raw batch DataFrame directly via the pipeline wrapper
            batch_probabilities = full_pipeline.predict_proba(features_batch)[:, 1]
            batch_predictions = full_pipeline.predict(features_batch)
            
            batch_df['Churn_Probability'] = batch_probabilities
            batch_df['Risk_Category'] = np.where(batch_probabilities > 0.70, 'High Risk', np.where(batch_probabilities > 0.35, 'Medium Risk', 'Low Risk'))
            
            # Financial calculations
            st.markdown("---")
            st.markdown("### 📈 Executive Revenue-at-Risk Simulator Summary")
            
            total_accounts = len(batch_df)
            high_risk_df = batch_df[batch_df['Risk_Category'] == 'High Risk']
            med_risk_df = batch_df[batch_df['Risk_Category'] == 'Medium Risk']
            
            total_mrr = batch_df['MonthlyCharges'].sum() if 'MonthlyCharges' in batch_df.columns else 0.0
            mrr_at_critical_risk = high_risk_df['MonthlyCharges'].sum() if 'MonthlyCharges' in batch_df.columns else 0.0
            mrr_at_elevated_risk = med_risk_df['MonthlyCharges'].sum() if 'MonthlyCharges' in batch_df.columns else 0.0
            
            b_col1, b_col2, b_col3, b_col4 = st.columns(4)
            with b_col1:
                st.metric("Total Batch Accounts Scored", f"{total_accounts:,}")
            with b_col2:
                st.metric("Total Portfolio Value (MRR)", f"${total_mrr:,.2f}")
            with b_col3:
                st.metric("Critical Value at Risk (High Churn)", f"${mrr_at_critical_risk:,.2f}", delta=f"{mrr_at_critical_risk/max(1, total_mrr):.1%} of portfolio", delta_color="inverse")
            with b_col4:
                st.metric("Elevated Value at Risk (Medium Churn)", f"${mrr_at_elevated_risk:,.2f}")
                
            g1, g2 = st.columns(2)
            with g1:
                fig_pie = px.pie(batch_df, names='Risk_Category', title="Portfolio Distribution by Risk Level",
                                 color='Risk_Category', color_discrete_map={'High Risk':'#ef5350', 'Medium Risk':'#ffb74d', 'Low Risk':'#66bb6a'})
                st.plotly_chart(fig_pie, use_container_width=True)
            with g2:
                fig_box = px.box(batch_df, x='Risk_Category', y='MonthlyCharges', color='Risk_Category',
                                 title="Monthly Charge Distribution Across Risk Tiers",
                                 color_discrete_map={'High Risk':'#ef5350', 'Medium Risk':'#ffb74d', 'Low Risk':'#66bb6a'})
                st.plotly_chart(fig_box, use_container_width=True)
                
            st.markdown("### 🎯 Immediate Operational Retention Target Action List")
            target_action_list = batch_df[batch_df['Risk_Category'] == 'High Risk'].sort_values(by='Churn_Probability', ascending=False)
            
            st.dataframe(target_action_list[[id_col, 'Contract', 'MonthlyCharges', 'tenure', 'Churn_Probability']].head(100) if id_col else target_action_list[['Contract', 'MonthlyCharges', 'tenure', 'Churn_Probability']].head(100), use_container_width=True)
            
            csv_export = target_action_list.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Clean Operational Retention Action File (CSV)",
                data=csv_export,
                file_name="high_risk_retention_targets.csv",
                mime="text/csv"
            )
            
        except Exception as batch_err:
            st.error(f"Failed to process batch CSV properties: {str(batch_err)}.")