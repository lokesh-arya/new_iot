import pandas as pd
import numpy as np
from tqdm import tqdm
import os
import json
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt

# If running from src/, we need to ensure Python can find the simulation folder
import sys
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from simulation.device_environment import VirtualEnvironment, ComprehensiveIoTDevice
from simulation.network import NetworkSimulator

# ==========================================
# 0. PATH CONFIGURATION
# ==========================================
DATA_DIR = BASE_DIR / "data"

def run_stopwatch_simulation(
    days_per_device=180,       # 6 months of data per device for deep learning
    num_random_devices=97,     # 97 random + 3 Device = 100 total devices
    threshold_ms=25.0,         # SLA Limit
    manual_configs=None,       # Hook for your future frontend UI
    progress_callback=None     # <--- ADDED: Hook for the Streamlit UI Progress Bar
):
    print(f"--- Waking up the God Mode Physics Engine ---")
    
    # 1. SETUP THE DEVICES (Including the Representative Device)
    devices = []
    
    # Secret Telemetry Device
    Device_configs = [
        {"device_id": "Device_Cheap", "quality": "low_cost_sensor"},
        {"device_id": "Device_Standard", "quality": "standard_device"},
        {"device_id": "Device_Premium", "quality": "high_end_robot"}
    ]
    for config in Device_configs:
        devices.append(ComprehensiveIoTDevice(env=None, device_id=config["device_id"], config=config))
        
    # Add frontend manual configs if provided
    if manual_configs:
        for idx, config in enumerate(manual_configs):
            dev_id = config.get("device_id", f"Manual_Dev_{idx}")
            devices.append(ComprehensiveIoTDevice(env=None, device_id=dev_id, config=config))
            
    # Fill the rest with random devices
    for i in range(num_random_devices):
        devices.append(ComprehensiveIoTDevice(env=None, device_id=f"Random_Dev_{i}"))

    print(f"Total Devices: {len(devices)} | Simulation Horizon: {days_per_device} days | SLA: {threshold_ms}ms")

    dataset = []          # The AI's Sparse "Stopwatch" Data
    telemetry_trace = []  # The Human's Dense "Minute-by-Minute" Data
    
    network = NetworkSimulator()
    max_sim_time = days_per_device * 86400
    telemetry_limit = 10 * 86400  # Only track telemetry for the first 10 days to save RAM

    # 2. RUN THE SIMULATION
    total_devices = len(devices) # <--- ADDED: Count the total devices for the math
    
    # <--- ADDED: Wrap tqdm with enumerate so we know which device number we are on (idx)
    for idx, device in enumerate(tqdm(devices, desc="Simulating Device Lifecycles")):
        
        # <--- ADDED: Trigger the Streamlit callback if it exists
        if progress_callback:
            progress_callback(idx + 1, total_devices)
            
        env = VirtualEnvironment()
        device.env = env
        
        # --- COLD START (Phase 1) ---
        # Unpack the 2 OBSERVABLE values. 
        rtt, calculated_offset = network.simulate_sync_exchange(env, device)
        
        wake_ambient = 25.0 + 10 * np.sin((2 * np.pi * env.sim_time) / 86400)
        current_wake_temp = wake_ambient + np.random.uniform(1.0, 3.0) 
        current_voltage = device._get_current_voltage(days_per_device)
        
        current_rtt = rtt
        current_measured_drift = calculated_offset # What the device calculated its error was
        last_sleep_duration = 3600 

        # --- THE LIFECYCLE LOOP ---
        while env.sim_time < max_sim_time:
            start_time_of_day = (env.sim_time % 86400) / 3600
            survival_sec = 0
            
            # Step forward in 60-second chunks
            while True:
                ambient_temp = 25.0 + 10 * np.sin((2 * np.pi * env.sim_time) / 86400)
                temp_drift_rate = device.beta * ((ambient_temp - device.turnover_temp) ** 2)
                
                volt = device._get_current_voltage(days_per_device)
                volt_drift_rate = device.voltage_coeff * (device.start_voltage - volt)
                aging_drift_rate = device.aging_rate_per_day * np.log(max(1, (env.sim_time / 86400)))
                
                total_drift_rate = (device.base_drift_ppm / 1_000_000) + temp_drift_rate + volt_drift_rate + aging_drift_rate
                
                env.advance_time(60)
                device.local_time += 60 + (60 * total_drift_rate)
                survival_sec += 60
                
                absolute_error_ms = (device.local_time - env.sim_time) * 1000
                
                if "Device" in device.device_id and env.sim_time <= telemetry_limit:
                    telemetry_trace.append({
                        "Device_ID": device.device_id,
                        "True_Time_Hours": env.sim_time / 3600,
                        "Absolute_Error_ms": absolute_error_ms
                    })
                
                if abs(absolute_error_ms) >= threshold_ms or survival_sec > 86400:
                    break 
                    
            dataset.append({
                "Device_ID": device.device_id,
                "Quality_Tier": device.quality,
                "Time_of_Day_Hours": round(start_time_of_day, 2),
                "Wake_Temp_C": round(current_wake_temp, 2),
                "Battery_Voltage_V": round(current_voltage, 3),
                "Wake_Sync_RTT_Sec": round(current_rtt, 4), 
                "Previous_Cycle_Drift_Sec": round(current_measured_drift, 6), 
                "Previous_Sleep_Sec": last_sleep_duration,
                "Target_Survival_Sec": survival_sec
            })
            
            # THE SYNC EVENT
            # The clock automatically corrects here, resetting absolute_error_ms to near zero
            rtt, calculated_offset = network.simulate_sync_exchange(env, device)
            
            wake_ambient = 25.0 + 10 * np.sin((2 * np.pi * env.sim_time) / 86400)
            current_wake_temp = wake_ambient + np.random.uniform(1.0, 3.0) 
            current_voltage = device._get_current_voltage(days_per_device)
            
            current_rtt = rtt
            current_measured_drift = calculated_offset
            last_sleep_duration = survival_sec

    # 3. EXPORT ARTIFACTS (The Buddy System)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Create unique timestamps
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_filename = f"dataset_{timestamp}.csv"
    json_filename = f"dataset_{timestamp}_info.json"
    telemetry_filename = f"telemetry_{timestamp}.csv"
    
    # Save Main Dataset
    df = pd.DataFrame(dataset)
    df.to_csv(DATA_DIR / dataset_filename, index=False)
    
    # Save Metadata JSON
    metadata = {
        "run_date": timestamp,
        "days_per_device": days_per_device,
        "total_devices": len(devices),
        "threshold_ms": threshold_ms,
        "total_sleep_cycles_generated": len(df)
    }
    with open(DATA_DIR / json_filename, "w") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"\n✅ Generation Complete!")
    print(f"📊 Dataset Saved: data/{dataset_filename} ({len(df)} cycles)")
    print(f"📄 Meta Saved:    data/{json_filename}")

    # 4. SAVE & DRAW TELEMETRY GRAPH
    if telemetry_trace:
        trace_df = pd.DataFrame(telemetry_trace)
        trace_df.to_csv(DATA_DIR / telemetry_filename, index=False)
        print(f"📈 Telemetry Saved: data/{telemetry_filename}")
        
        # We only plot if run from the terminal directly. 
        # If the dashboard imports this, we don't want to block the thread with a popup plot.
        if __name__ == "__main__":
            plt.figure(figsize=(14, 7))
            colors = {"Device_Cheap": "red", "Device_Standard": "orange", "Device_Premium": "green"}
            for dev_id in trace_df["Device_ID"].unique():
                dev_data = trace_df[trace_df["Device_ID"] == dev_id]
                plt.plot(dev_data["True_Time_Hours"], dev_data["Absolute_Error_ms"], 
                         label=dev_id.replace("Device_", ""), color=colors.get(dev_id, "blue"), linewidth=1.5)
                
            plt.axhline(y=threshold_ms, color="black", linestyle="--", label="Upper SLA Limit")
            plt.axhline(y=-threshold_ms, color="black", linestyle="--", label="Lower SLA Limit")
            
            plt.title(f"Physics Validation: Device Drift Trajectories")
            plt.xlabel("Simulation Time (Hours)")
            plt.ylabel("Absolute Clock Error (Milliseconds)")
            plt.legend(loc="upper right")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

    # Return the filenames so the Dashboard app can use them immediately
    return dataset_filename, json_filename, telemetry_filename

if __name__ == "__main__":
    # Terminal execution
    run_stopwatch_simulation(
        days_per_device=180, 
        num_random_devices=97,
        threshold_ms=30.0
    )