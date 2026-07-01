import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import sys
from tensorflow.keras.models import load_model

# ==========================================
# 0. PATH CONFIGURATION
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR)) # Ensure we can find the simulation module

MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

from simulation.device_environment import VirtualEnvironment, ComprehensiveIoTDevice
from simulation.network import NetworkSimulator

def run_production_ab_test(
    model_filename, 
    days_to_simulate=30, 
    traditional_sync_interval=3600, 
    threshold_ms=15.0,
    progress_callback=None  # <--- ADDED: Hook for the Streamlit UI Progress Bar
):
    print("\n=====================================================")
    print("🚀 INITIATING LIVE DIGITAL TWIN A/B TEST")
    print("=====================================================")
    
    # 1. LOAD THE AI BRAIN (Scalers are baked in now!)
    model_path = MODELS_DIR / model_filename
    
    if not model_path.exists():
        print(f"❌ Error: Could not find {model_filename}. Did you run train_lstm.py first?")
        return None
        
    try:
        model = load_model(model_path)
    except Exception as e:
        print(f"❌ Error loading AI model: {e}")
        return None
    
    # ---------------------------------------------------------
    # THE FIX: Dynamically load the EXACT feature order the AI learned
    # ---------------------------------------------------------
    json_path = MODELS_DIR / model_filename.replace(".keras", "_info.json")
    
    try:
        import json
        with open(json_path, "r") as f:
            model_info = json.load(f)
        expected_features = model_info["input_features"]
    except Exception as e:
        print(f"❌ Error loading JSON Buddy file: {e}")
        return None

    # 2. SETUP THE CLONES (Completely Isolated Environments)
    env_A = VirtualEnvironment()
    env_B = VirtualEnvironment()
    network = NetworkSimulator()

    # Identical Hardware DNA
    identical_config = {
        "quality": "standard_device",
        "base_drift_ppm": 3.5, 
        "turnover_temp": 25.0,
        "beta": -0.034 / 1_000_000,
        "start_voltage": 3.3,
        "end_voltage": 2.7,
        "voltage_coeff": 0.5 / 1_000_000,
        "aging_rate_per_day": 0.01 / 1_000_000
    }

    clone_A_dumb = ComprehensiveIoTDevice(env_A, device_id="Clone_A_Dumb", config=identical_config)
    clone_B_smart = ComprehensiveIoTDevice(env_B, device_id="Clone_B_Smart", config=identical_config)

    max_sim_time = days_to_simulate * 86400

    syncs_A, breaches_A = 0, 0
    syncs_B, breaches_B = 0, 0
    
    trace_A = [] 
    trace_B = []

    # 3. AI PREDICTION HELPER
    def get_ai_sleep_recommendation(memory_buffer):
        df_mem = pd.DataFrame(memory_buffer)
        
        tier_col = f"Quality_Tier_{identical_config['quality']}"
        df_mem[tier_col] = 1
        
        for col in expected_features:
            if col not in df_mem.columns:
                df_mem[col] = 0
                
        df_mem = df_mem[expected_features]
        
        X_tensor = np.array([df_mem.values]).astype(np.float32)
        scaled_pred = model.predict(X_tensor, verbose=0)
        
        MAX_SURVIVAL_SEC = 86400.0 
        predicted_seconds = scaled_pred[0][0] * MAX_SURVIVAL_SEC
        
        safe_sleep = int(predicted_seconds * 0.60)
        return max(300, min(safe_sleep, 86400)) 

    # 4. RUN CLONE A
    print(f"\n🏃 Running Clone A (Traditional {traditional_sync_interval}s Timer)...")
    rtt, offset = network.simulate_sync_exchange(env_A, clone_A_dumb)
    clone_A_dumb.local_time += offset
    trace_A.append((env_A.sim_time / 3600, offset * 1000))

    while env_A.sim_time < max_sim_time:
        clone_A_dumb.sleep_and_drift(traditional_sync_interval, days_to_simulate)
        
        true_error_ms = (clone_A_dumb.local_time - env_A.sim_time) * 1000
        trace_A.append((env_A.sim_time / 3600, true_error_ms)) 
        if abs(true_error_ms) > threshold_ms:
            breaches_A += 1
            
        rtt, offset = network.simulate_sync_exchange(env_A, clone_A_dumb)
        clone_A_dumb.local_time += offset
        syncs_A += 1
        post_sync_error_ms = (clone_A_dumb.local_time - env_A.sim_time) * 1000
        trace_A.append((env_A.sim_time / 3600, post_sync_error_ms))

    # 5. RUN CLONE B
    print("🧠 Running Clone B (AI Predictive Engine)...")
    rtt, offset = network.simulate_sync_exchange(env_B, clone_B_smart)
    clone_B_smart.local_time += offset
    trace_B.append((env_B.sim_time / 3600, offset * 1000))
    
    wake_ambient = 25.0 + 10 * np.sin((2 * np.pi * env_B.sim_time) / 86400)
    current_wake_temp = wake_ambient + np.random.uniform(1.0, 3.0) 
    current_voltage = clone_B_smart._get_current_voltage(days_to_simulate)
    
    current_rtt = rtt
    last_measured_offset = offset
    last_sleep_duration = traditional_sync_interval
    
    ai_memory_buffer = []
    pbar = tqdm(total=max_sim_time, unit="s", desc="AI Timeline")
    
    while env_B.sim_time < max_sim_time:
        current_state = {
            "Time_of_Day_Hours": (env_B.sim_time % 86400) / 3600,
            "Wake_Temp_C": current_wake_temp,
            "Battery_Voltage_V": current_voltage,
            "Wake_Sync_RTT_Sec": current_rtt,
            "Previous_Cycle_Drift_Sec": last_measured_offset,
            "Previous_Sleep_Sec": last_sleep_duration
        }
        
        ai_memory_buffer.append(current_state)
        if len(ai_memory_buffer) > 20:
            ai_memory_buffer.pop(0)
            
        if len(ai_memory_buffer) < 20:
            target_sleep = traditional_sync_interval 
        else:
            target_sleep = get_ai_sleep_recommendation(ai_memory_buffer)
            
        next_temp, next_volt = clone_B_smart.sleep_and_drift(target_sleep, days_to_simulate)
        pbar.update(target_sleep)
        
        # Trigger the Streamlit UI update
        if progress_callback:
            # Convert current simulation seconds to hours for human-readable output
            current_hour = int(env_B.sim_time / 3600)
            total_hours = int(max_sim_time / 3600)
            # Ensure it never accidentally passes a value higher than 100%
            progress_callback(min(current_hour, total_hours), total_hours)
        
        true_error_ms = (clone_B_smart.local_time - env_B.sim_time) * 1000
        trace_B.append((env_B.sim_time / 3600, true_error_ms)) 
        if abs(true_error_ms) > threshold_ms:
            breaches_B += 1
            
        rtt, offset = network.simulate_sync_exchange(env_B, clone_B_smart)
        clone_B_smart.local_time += offset
        syncs_B += 1
        post_sync_error_ms = (clone_B_smart.local_time - env_B.sim_time) * 1000
        trace_B.append((env_B.sim_time / 3600, post_sync_error_ms))

        current_wake_temp = next_temp
        current_voltage = next_volt
        current_rtt = rtt
        last_measured_offset = offset
        last_sleep_duration = target_sleep

    pbar.close()

    # 6. RESULTS & EXPORT
    df_A = pd.DataFrame(trace_A, columns=["Hours", "Error"])
    df_B = pd.DataFrame(trace_B, columns=["Hours", "Error"])

    max_drift_A = df_A["Error"].abs().max()
    max_drift_B = df_B["Error"].abs().max()
    avg_drift_A = df_A["Error"].abs().mean()
    avg_drift_B = df_B["Error"].abs().mean()
    battery_saved = ((syncs_A - syncs_B) / syncs_A) * 100 if syncs_A > 0 else 0

    print("\n===========================================================")
    print("🏆 FINAL A/B TEST SCORECARD")
    print("===========================================================")
    print(f"{'METRIC':<25} | {'CLONE A (Traditional)':<22} | {'CLONE B (AI Smart)'}")
    print("-----------------------------------------------------------")
    print(f"{'Network Pings (Energy)':<25} | {syncs_A:<22} | {syncs_B}")
    print(f"SLA Breaches >{threshold_ms}ms{'':<5} | {breaches_A:<22} | {breaches_B}")
    print(f"{'Max Drift Peak':<25} | {max_drift_A:<19.2f} ms | {max_drift_B:.2f} ms")
    print(f"{'Average Daily Drift':<25} | {avg_drift_A:<19.2f} ms | {avg_drift_B:.2f} ms")
    print("-----------------------------------------------------------")
    print(f"⚡ Total Battery/Network Saved by AI: {battery_saved:.1f}%")
    print("===========================================================")

    # Prepare CSV payload
    df_A_out = df_A.rename(columns={"Hours": "True_Time_Hours", "Error": "Traditional_Drift_ms"})
    df_B_out = df_B.rename(columns={"Hours": "True_Time_Hours", "Error": "AI_Drift_ms"})
    
    df_ab = pd.merge(df_A_out, df_B_out, on="True_Time_Hours", how="outer").sort_values("True_Time_Hours")
    df_ab = df_ab.set_index("True_Time_Hours")
    df_ab["Traditional_Drift_ms"] = df_ab["Traditional_Drift_ms"].interpolate(method='index')
    df_ab["AI_Drift_ms"] = df_ab["AI_Drift_ms"].interpolate(method='index')
    df_ab = df_ab.reset_index()
    # Save the chart payload to the assets folder
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    df_ab.to_csv(ASSETS_DIR / "ab_test_results.csv", index=False)
    
    # Return ONLY the core metrics dictionary
    return {
        "syncs_A": syncs_A,
        "syncs_B": syncs_B,
        "breaches_A": breaches_A,
        "breaches_B": breaches_B,
        "max_A": max_drift_A,
        "max_B": max_drift_B,
        "savings": battery_saved
    }

# ==========================================
# TERMINAL EXECUTION BLOCK (Isolated UI Logic)
# ==========================================
if __name__ == "__main__":
    import glob
    import matplotlib.pyplot as plt # Safe to import here!

    models_found = sorted(glob.glob(str(MODELS_DIR / "*.keras")))
    if not models_found:
        print("❌ No .keras models found in the models directory.")
    else:
        latest_model = Path(models_found[-1]).name
        print(f"--- Running Production Test using {latest_model} ---")
        
        # 1. Run the simulation (It writes the CSV automatically)
        SLA_THRESHOLD = 30.0
        metrics = run_production_ab_test(
            model_filename=latest_model, 
            days_to_simulate=30, 
            traditional_sync_interval=3600, 
            threshold_ms=SLA_THRESHOLD
        )
        
        if metrics:
            # 2. Render the graph EXACTLY how the dashboard will (Reading the CSV)
            print("\n📊 Reading generated assets to render the A/B Test Graph...")
            results_path = ASSETS_DIR / "ab_test_results.csv"
            
            if results_path.exists():
                plot_df = pd.read_csv(results_path)
                
                plt.figure(figsize=(14, 7))
                
                # Plot Traditional Clone A
                plt.plot(plot_df["True_Time_Hours"], plot_df["Traditional_Drift_ms"], 
                         label="Clone A (Traditional Fixed Timer)", color="red", alpha=0.7, linewidth=1.5)
                
                # Plot AI Clone B
                plt.plot(plot_df["True_Time_Hours"], plot_df["AI_Drift_ms"], 
                         label="Clone B (AI Predictive Smart Timer)", color="green", alpha=0.9, linewidth=2)
                
                # Add SLA Limits
                plt.axhline(y=SLA_THRESHOLD, color="black", linestyle="--", label="Upper SLA Limit")
                plt.axhline(y=-SLA_THRESHOLD, color="black", linestyle="--", label="Lower SLA Limit")
                
                plt.title("A/B Test Results: Traditional Fixed Timer vs AI Predictive Timer")
                plt.xlabel("Simulation Time (Hours)")
                plt.ylabel("Absolute Clock Error (Milliseconds)")
                plt.legend(loc="upper left")
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                
                # Show the interactive terminal popup
                plt.show()
            else:
                print(f"❌ Error: Could not find chart payload at {results_path}")