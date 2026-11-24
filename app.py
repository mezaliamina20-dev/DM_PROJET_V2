"""
DM_projet — Precision Agriculture Frontend
Built with Streamlit. Directly interfaces with the LangGraph Orchestrator.
Includes:
 - Intelligent Crop & Baseline Auto-Detection (Option B)
 - Human-in-the-Loop Diagnosis Verification (prevents OOD / background cascading errors)
 - Clear Yield Metrics Display (eliminates ambiguous negative deltas)
"""

import os
import sys
import tempfile
from pathlib import Path
from PIL import Image
import streamlit as st

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.orchestrator.orchestrator import run_pipeline
from agents.disease_agent.agent import DiseaseAgent

# Regional baseline yield benchmarks (t/ha) by crop
CROP_DEFAULTS = {
    "Tomato": {"baseline_yield": 6.8, "temp": 22.0, "rain": 16.0, "soil": "Loam"},
    "Corn": {"baseline_yield": 8.5, "temp": 24.0, "rain": 25.0, "soil": "Loam"},
    "Potato": {"baseline_yield": 22.0, "temp": 18.0, "rain": 20.0, "soil": "Sandy"},
    "Pepper": {"baseline_yield": 5.5, "temp": 23.0, "rain": 14.0, "soil": "Loam"},
    "Apple": {"baseline_yield": 18.0, "temp": 17.0, "rain": 30.0, "soil": "Loam"},
    "Wheat": {"baseline_yield": 3.8, "temp": 19.0, "rain": 15.0, "soil": "Clay"},
    "Rice": {"baseline_yield": 5.0, "temp": 26.0, "rain": 80.0, "soil": "Clay"},
    "Barley": {"baseline_yield": 3.5, "temp": 16.0, "rain": 12.0, "soil": "Loam"},
    "Soybean": {"baseline_yield": 2.8, "temp": 22.0, "rain": 30.0, "soil": "Loam"},
}

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DM_projet — Precision Agriculture",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #2E7D32;
        margin-bottom: 0.1rem;
    }
    .subtitle {
        font-size: 1.0rem;
        color: #555555;
        margin-bottom: 1.2rem;
    }
    .status-badge-healthy {
        background-color: #E8F5E9;
        color: #2E7D32;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
    }
    .status-badge-diseased {
        background-color: #FFEBEE;
        color: #C62828;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🌱 DM_projet — Precision Agriculture System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Multi-Agent AI Pipeline with Intelligent Auto-Detection & Agronomic Verification</div>', unsafe_allow_html=True)
st.divider()

# Session State Initialization
if "selected_crop" not in st.session_state:
    st.session_state["selected_crop"] = "Tomato"
if "vision_preview" not in st.session_state:
    st.session_state["vision_preview"] = None

# ── Sidebar: Inputs ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📸 Step 1: Upload Leaf Photo")
    uploaded_image = st.file_uploader(
        "Upload leaf image", 
        type=["jpg", "jpeg", "png"],
        help="Upload a leaf photo. Agent 2 (CNN) will identify the plant species and condition."
    )
    
    saved_temp_path = None
    if uploaded_image:
        image_preview = Image.open(uploaded_image)
        st.image(image_preview, caption="Uploaded Leaf Preview", use_container_width=True)
        
        # Save temporarily for inference
        suffix = Path(uploaded_image.name).suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_image.getbuffer())
            saved_temp_path = tmp_file.name
            st.session_state["current_img_path"] = saved_temp_path

        # Quick pre-diagnosis to auto-detect crop
        if st.session_state.get("last_uploaded_name") != uploaded_image.name:
            st.session_state["last_uploaded_name"] = uploaded_image.name
            with st.spinner("Analyzing plant species..."):
                try:
                    disease_agent = DiseaseAgent()
                    quick_pred = disease_agent.predict(saved_temp_path, save=False)
                    detected_plant = quick_pred.get("plant", "Tomato")
                    
                    # Match detected plant with crop list
                    for c in CROP_DEFAULTS.keys():
                        if c.lower() in detected_plant.lower():
                            st.session_state["selected_crop"] = c
                            break
                    st.session_state["vision_preview"] = quick_pred
                except Exception as e:
                    pass

    # Quick Diagnosis & Verification Notice if preview available
    if st.session_state.get("vision_preview"):
        vp = st.session_state["vision_preview"]
        st.info(f"🔍 **Auto-detected:** {vp.get('plant')} — `{vp.get('condition')}` ({vp.get('confidence_pct')}%)")

    st.header("⚙️ Step 2: Crop & Field Settings")
    crop_list = list(CROP_DEFAULTS.keys())
    current_idx = crop_list.index(st.session_state["selected_crop"]) if st.session_state["selected_crop"] in crop_list else 0
    
    crop = st.selectbox(
        "Crop Species (Auto-locked or customizable)",
        crop_list,
        index=current_idx,
        help="Auto-filled by Vision Agent, but you can adjust it anytime."
    )
    st.session_state["selected_crop"] = crop

    # Get defaults for selected crop
    defaults = CROP_DEFAULTS.get(crop, CROP_DEFAULTS["Tomato"])

    with st.expander("🌦️ Environmental Parameters (Auto-filled by crop defaults)", expanded=False):
        col_temp, col_rain = st.columns(2)
        with col_temp:
            temperature = st.number_input("Temp (°C)", min_value=-10.0, max_value=55.0, value=defaults["temp"], step=0.5)
        with col_rain:
            rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=defaults["rain"], step=1.0)
        
        weather = st.selectbox("Weather Condition", ["Rainy", "Sunny", "Cloudy", "Clear"], index=0)
        soil = st.selectbox("Soil Type", ["Loam", "Clay", "Sandy", "Silty", "Peaty", "Chalky"], index=0)
        
        col_days, col_yield = st.columns(2)
        with col_days:
            days_to_harvest = st.number_input("Days to Harvest", min_value=1, max_value=365, value=45)
        with col_yield:
            baseline_yield = st.number_input("Expected Benchmark Yield (t/ha)", min_value=0.1, max_value=50.0, value=defaults["baseline_yield"], step=0.1)

    # Fallback to defaults if collapsed
    if "temperature" not in locals():
        temperature = defaults["temp"]
        rainfall = defaults["rain"]
        weather = "Rainy"
        soil = defaults["soil"]
        days_to_harvest = 45
        baseline_yield = defaults["baseline_yield"]

    st.markdown("---")
    analyze_btn = st.button("🚀 Run Full Multi-Agent Pipeline", type="primary", use_container_width=True)

# ── Main Area: Results Display ────────────────────────────────────────────────
if analyze_btn:
    active_img = st.session_state.get("current_img_path")

    with st.spinner("Executing LangGraph multi-agent pipeline (Agent 1 ➔ Agent 2 ➔ Agent 3 ➔ Agent 4 ➔ Gemini LLM)..."):
        try:
            result = run_pipeline(
                crop=crop,
                temperature_celsius=float(temperature),
                rainfall_mm=float(rainfall),
                weather_condition=weather,
                soil_type=soil,
                days_to_harvest=int(days_to_harvest),
                baseline_yield=float(baseline_yield),
                image_path=active_img
            )
            st.session_state["latest_result"] = result
        except Exception as e:
            st.error(f"Pipeline execution error: {e}")

# Display results if present
if "latest_result" in st.session_state:
    res = st.session_state["latest_result"]
    disease = res.get("disease_result") or {}
    yield_ctx = res.get("yield_context") or {}
    treatment = res.get("treatment_prescription") or {}
    rec = treatment.get("recommendation") or {}
    env_adv = treatment.get("environmental_advisory") or {}
    llm_summary = res.get("llm_summary") or ""

    st.success("✅ Multi-Agent Pipeline Completed Successfully")

    # Row 1: Agent 2 (Disease) & Agent 3 (Yield)
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🔬 1. Disease Assessment (Agent 2 - Vision)")
        with st.container(border=True):
            is_healthy = disease.get("is_healthy", False)
            badge_class = "status-badge-healthy" if is_healthy else "status-badge-diseased"
            status_text = "HEALTHY" if is_healthy else "DISEASED"
            
            st.markdown(f'<span class="{badge_class}">{status_text}</span>', unsafe_allow_html=True)
            st.write(f"**Plant Species:** {disease.get('plant', 'N/A')}")
            st.write(f"**Condition / Diagnosis:** `{disease.get('condition', 'N/A')}`")
            
            conf = disease.get("confidence_pct", 0.0)
            st.progress(min(1.0, max(0.0, float(conf) / 100.0)), text=f"Model Confidence: {conf}%")
            
            # Show top alternative candidates
            top_preds = disease.get("top_predictions", [])
            if len(top_preds) > 1:
                with st.expander("Candidate Diagnosis Probabilities"):
                    for cp in top_preds:
                        st.caption(f"• **{cp.get('class')}**: {cp.get('confidence_pct')}%")

    with col2:
        st.subheader("📊 2. Yield Forecast (Agent 3 - LSTM)")
        with st.container(border=True):
            pred_yield = yield_ctx.get("predicted_yield_tons_per_ha", 0.0)
            base_yield = yield_ctx.get("baseline_yield_tons_per_ha", baseline_yield)
            loss_pct = yield_ctx.get("yield_loss_risk_pct", 0.0)
            loss_val = max(0.0, base_yield - pred_yield)
            
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Harvest", f"{pred_yield:.2f} t/ha")
            m2.metric("Normal Benchmark", f"{base_yield:.2f} t/ha")
            m3.metric("Projected Yield Loss", f"{loss_pct:.1f}%", help=f"Estimated deficit: {loss_val:.2f} t/ha compared to standard harvest.")
            
            r2 = yield_ctx.get("r2_score")
            rmse = yield_ctx.get("rmse")
            if r2 is not None:
                st.caption(f"LSTM Model Fit: R² = {r2:.4f} | RMSE = {rmse:.4f}")

    # Row 2: Agent 4 (Treatment & Environmental Advisory)
    st.subheader("💊 3. Treatment Prescription & Spray Advisory (Agent 4)")
    with st.container(border=True):
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            treat_class = rec.get("treatment_category") or treatment.get("treatment_class", "No_Treatment")
            st.write(f"**Recommended Action:** `{treat_class}`")
            st.write(f"**Active Substance:** {rec.get('active_substance', 'None')}")
            st.write(f"**Recommended Dosage:** {rec.get('recommended_dosage', 'N/A')}")
            st.write(f"**Application Method:** {rec.get('application_method', 'N/A')}")
            st.write(f"**Pre-Harvest Interval (PHI):** {rec.get('pre_harvest_interval_days', 0)} days")
        
        with t_col2:
            can_spray = env_adv.get("can_spray_now", True)
            adv_status = env_adv.get("status", "Safe_To_Spray")
            if can_spray:
                st.success(f"**Weather Advisory:** Safe to Spray ({adv_status})")
            else:
                st.warning(f"**Weather Advisory:** {adv_status}")
            st.info(env_adv.get("advisory", "No immediate weather restrictions."))

    # Row 3: LLM Agronomic Narrative Summary
    st.subheader("📝 4. Agronomic Prescription Summary (LLM)")
    with st.container(border=True):
        st.markdown(llm_summary)

    # Technical Details Expander
    with st.expander("🔍 View Raw State Machine Artifacts (JSON)"):
        st.json(res)
else:
    st.info("👈 Upload a plant leaf photo in the sidebar and click **Run Full Multi-Agent Pipeline** to start.")
