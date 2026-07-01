import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import json
import glob
from pathlib import Path

# ==========================================
# 0. PATH CONFIGURATION & SETUP
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

st.set_page_config(page_title="AI Clock Sync Command Center", layout="wide")
st.title("🤖 IoT Clock Synchronization Platform")

# ==========================================
# 1. UTILITY FUNCTIONS (Dynamic File Loaders)
# ==========================================
def get_dataset_list():
    """Scans the data directory for all generated telemetry datasets."""
    files = sorted(glob.glob(str(DATA_DIR / "dataset_*.csv")), reverse=True)
    return [Path(f).name for f in files]

def get_model_list():
    """Scans the models directory for all compiled AI brains (.keras)."""
    files = sorted(glob.glob(str(MODELS_DIR / "*.keras")), reverse=True)
    return [Path(f).name for f in files]

# Create 3 Main UI Tabs
tab1, tab2, tab3 = st.tabs(["1. Data Generation", "2. Model Training", "3. A/B Testing"])

# ==========================================
# TAB 1: DATA GENERATION (Physics Simulation)
# ==========================================
with tab1:
    st.markdown("### Generate Training Data")
    num_random = st.number_input("Synthetic Device Count", min_value=1, max_value=500, value=97)
    
    # ---------------------------------------------------------
    # MOVED: Simulation Settings relocated here from Sidebar
    # ---------------------------------------------------------
    st.markdown("#### ⚙️ Simulation Bounds & Constants")
    col_sim1, col_sim2, col_sim3 = st.columns(3)
    
    with col_sim1:
        # How long the digital twin physics engine will run
        days_to_sim = st.slider("Days to Simulate", 1, 30, 7)
    with col_sim2:
        # The "dumb" fallback timer used by traditional devices
        sync_interval = st.selectbox("Base Sync Interval (Seconds)", [60, 300, 3600], index=2)
    with col_sim3:
        # The maximum allowed clock drift before a breach is recorded
        global_threshold = st.slider("Strict SLA Threshold (ms)", 5.0, 50.0, 30.0, step=1.0)
        
    st.markdown("---")
    
    with st.expander("🛠️ Custom Hardware Drift Profile"):
        use_custom = st.checkbox("Include custom hardware into the dataset.")
        
        sub_col1, sub_col2 = st.columns(2)
        with sub_col1:
            c_ppm = st.number_input("Base Drift of Quartz Crystals (ppm)", value=15.0, format="%.2f")
            # Beta represents the parabolic temperature curve of 32.768kHz quartz
            c_beta = st.number_input("Temperature Coefficient (ppm/°C²)", value=-0.034, format="%.4f")
            c_svolt = st.number_input("Start Voltage (V)", value=3.3, format="%.2f")
            # Voltage coefficient represents LDO regulator sensitivity
            c_vcoeff = st.number_input("Voltage Coefficient (ppm/V)", value=0.5, format="%.3f")
            
        with sub_col2:
            # Turnover Temp is the exact vertex of the quartz performance parabola
            c_temp = st.number_input("Turnover Temp (°C)", value=25.0, format="%.1f")
            # Aging is the physical mass-loading degradation of the crystal
            c_age = st.number_input("Aging Rate (ppm/day)", value=0.01, format="%.3f")
            c_evolt = st.number_input("End Voltage (V)", value=2.7, format="%.2f")

    # Execution Block for Data Generation
    if st.button("🚀 Run Physics Simulation", width="stretch", type="primary"):
        from src.generate_data import run_stopwatch_simulation
        
        # 1. Initialize the Streamlit Progress Bar
        progress_bar = st.progress(0.0, text="Waking up the God Mode Physics Engine...")
        
        # 2. Define the callback function to update the UI
        def generation_callback(current, total):
            percent_complete = current / total
            progress_bar.progress(percent_complete, text=f"Simulating Device Lifecycles: {current}/{total} devices processed")

        # Build the comprehensive dictionary
        if use_custom:
            custom_config = [{
                "quality": "manual_custom", 
                "base_drift_ppm": c_ppm,
                "turnover_temp": c_temp,
                "beta": c_beta / 1_000_000,
                "start_voltage": c_svolt,
                "end_voltage": c_evolt,
                "voltage_coeff": c_vcoeff / 1_000_000,
                "aging_rate_per_day": c_age / 1_000_000
            }]
        else:
            custom_config = None
            
        # Execute the physics engine, passing our callback function
        csv_name, json_name, _ = run_stopwatch_simulation(
            days_per_device=days_to_sim,
            num_random_devices=num_random, 
            threshold_ms=global_threshold,
            manual_configs=custom_config,
            progress_callback=generation_callback # Injecting the UI updater
        )
        
        # Clear the progress bar when finished
        progress_bar.empty()
        st.success(f"✅ Dataset {csv_name} generated successfully!")

    st.markdown("---")
    st.markdown("#### 📂 Dataset Explorer")
    datasets = get_dataset_list()
    
    # Dataset Inspection UI
    if datasets:
        selected_ds = st.selectbox("Select Dataset to Inspect:", datasets)
        
        # Load Metadata JSON (The Buddy System linking CSV to its parameters)
        json_path = DATA_DIR / selected_ds.replace(".csv", "_info.json")
        if json_path.exists():
            with open(json_path, "r") as f:
                meta = json.load(f)
            st.write(f"📊 Inspect Dataset ({selected_ds})")
            st.json(meta)

        # Draw Preview Plot for a specific device in the fleet
        df_train = pd.read_csv(DATA_DIR / selected_ds)
        sample_dev = st.selectbox("View Survival Curve for Device:", df_train['Device_ID'].unique()[:5])
        dev_df = df_train[df_train['Device_ID'] == sample_dev]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dev_df.index, y=dev_df["Target_Survival_Sec"]/3600, name="Survival Time (Hours)"))
        
        fig.update_layout(
            title=f"Target Survival Capacity - {sample_dev}", 
            xaxis_title="Sync Event Sequence",
            yaxis_title="Survival Time (Hours)",
            height=500
        )
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("No datasets found in data/ folder.")

# ==========================================
# TAB 2: AI TRAINING (LSTM Model Forge)
# ==========================================
with tab2:
    st.markdown("### Train Predictive LSTM Model")
    
    datasets = get_dataset_list()
    if not datasets:
        st.warning("⚠️ No training data found. Generate data in Tab 1 first.")
    else:
        selected_train_ds = st.selectbox("Choose Training Dataset:", datasets)
        
        # Load dataset metadata to display feature engineering info
        dataset_info_path = DATA_DIR / selected_train_ds.replace(".csv", "_info.json")
        if dataset_info_path.exists():
            with open(dataset_info_path, "r") as f:
                d_info = json.load(f)
            st.write(f"📊 Dataset Metadata ({selected_train_ds})")
            st.json(d_info)
            
        train_epochs = st.slider("Training Epochs", 5, 100, 30)
        
        # Execution Block for LSTM Training
        if st.button("🧠 Start Model Training", width="stretch", type="primary"):
            from src.train_lstm import run_training
            
            # Setup Progress Bar
            progress_bar = st.progress(0.0, text="Initializing Neural Network and Self-Normalizing Layers...")
            
            def training_callback(current_epoch, total_epochs):
                percent = current_epoch / total_epochs
                progress_bar.progress(percent, text=f"Training AI over sequence windows: Epoch {current_epoch}/{total_epochs}")

            # Execute
            history = run_training(
                dataset_name=selected_train_ds, 
                epochs=train_epochs,
                progress_callback=training_callback
            )
            
            progress_bar.empty()
            st.success("✅ Training Complete! Model (.keras) and Meta (.json) saved to models/ folder.")
            
            # Plot AI Learning Curve (Validation vs Training Loss)
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(y=history['loss'], name="Train Loss (MSE)"))
            fig_loss.add_trace(go.Scatter(y=history['val_loss'], name="Validation Loss (MSE)"))
            fig_loss.update_layout(title="LSTM Learning Curve", xaxis_title="Epoch", yaxis_title="Mean Squared Error", height=400)
            st.plotly_chart(fig_loss, width="stretch")

# ==========================================
# TAB 3: A/B TEST (Live Simulation)
# ==========================================
with tab3:
    st.markdown("### A/B Testing")
    
    models = get_model_list()
    if not models:
        st.warning("⚠️ No trained models found. Train a model in Tab 2 first.")
    else:
        selected_model = st.selectbox("Select AI Model for Test:", models)
        
        # Cross-reference Model Metadata with its Origin Dataset
        model_info_path = MODELS_DIR / selected_model.replace(".keras", "_info.json")
        if model_info_path.exists():
            with open(model_info_path, "r") as f:
                m_info = json.load(f)
            
            # Fetch the exact dataset JSON used to train this specific model
            dataset_name = m_info.get("dataset_used", "")
            dataset_info_path = DATA_DIR / dataset_name.replace(".csv", "_info.json")
            
            d_info = {}
            if dataset_info_path.exists():
                with open(dataset_info_path, "r") as f:
                    d_info = json.load(f)

            # Hide explicit input features from UI to save screen space
            m_info.pop("input_features", None) 
            
            st.markdown("---")
            st.markdown("#### 📄 Cross-Validated Run Configuration")
            col_m, col_d = st.columns(2)
            with col_m:
                st.caption("**🧠 Model Parameters**")
                st.json(m_info)
            with col_d:
                st.caption(f"**📊 Origin Dataset Metadata ({dataset_name})**")
                if d_info:
                    st.json(d_info)
                else:
                    st.warning("Dataset metadata JSON not found.")
            st.markdown("---")

        # Execution Block for A/B Race
        if st.button("🏁 Run Race: AI vs. Traditional", width="stretch", type="primary"):
            from src.live_production import run_production_ab_test
            
            progress_bar = st.progress(0.0, text="Initializing Parallel Digital Twins...")
            
            def ab_test_callback(current, total):
                percent = current / total
                progress_bar.progress(percent, text=f"Running Live A/B Simulation: Hour {current}/{total}")

            # Execute A/B test
            metrics = run_production_ab_test(
                model_filename=selected_model,
                days_to_simulate=days_to_sim, 
                traditional_sync_interval=sync_interval, 
                threshold_ms=global_threshold,
                progress_callback=ab_test_callback
            )
            
            progress_bar.empty()
            
            # Results UI - Core KPIs
            col1, col2, col3 = st.columns(3)
            col1.metric("Syncs Reduced (Energy Saved)", f"{metrics['savings']:.1f}%", f"AI Pings: {metrics['syncs_B']}")
            col2.metric("Traditional SLA Breaches", f"{metrics['breaches_A']}", f"Max Error: {metrics['max_A']:.1f}ms", delta_color="inverse")
            col3.metric("AI SLA Breaches", f"{metrics['breaches_B']}", f"Max Error: {metrics['max_B']:.1f}ms")
            
            # Load and render the generated A/B chart payload
            df_ab = pd.read_csv(ASSETS_DIR / "ab_test_results.csv")
            
            fig_race = go.Figure()
            # Plot Clone A (Dumb Fixed Timer)
            fig_race.add_trace(go.Scatter(x=df_ab["True_Time_Hours"], y=df_ab["Traditional_Drift_ms"],
                                          name='Traditional (Fixed Timer)', line=dict(color='red', width=1)))
            # Plot Clone B (LSTM Predictive Timer)
            fig_race.add_trace(go.Scatter(x=df_ab["True_Time_Hours"], y=df_ab["AI_Drift_ms"],
                                          name='AI Smart Sync', line=dict(color='green', width=2)))
            
            # Draw Strict SLA Boundaries
            fig_race.add_hline(y=global_threshold, line_dash="dash", line_color="black", annotation_text="Upper SLA")
            fig_race.add_hline(y=-global_threshold, line_dash="dash", line_color="black", annotation_text="Lower SLA")
            
            fig_race.update_layout(title="Live Hardware Trace: Traditional vs AI Sawtooth Comparison", 
                                   xaxis_title="Simulation Time (Hours)", 
                                   yaxis_title="Absolute Clock Drift (ms)")
            st.plotly_chart(fig_race, width="stretch")