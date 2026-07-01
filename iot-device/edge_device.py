import time
import json
import queue
import paho.mqtt.client as mqtt
import sys
from pathlib import Path
import ntplib

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from simulation.device_environment import VirtualEnvironment, ComprehensiveIoTDevice
from simulation.network import NetworkSimulator

# ==========================================
# 0. HARDWARE & NETWORK CONFIGURATION
# ==========================================
DEVICE_ID = "Live_Edge_001"
BROKER_ADDRESS = "127.0.0.1" # MQTT Broker
BROKER_PORT = 1883

TOPIC_TELEMETRY = f"iot/telemetry/{DEVICE_ID}"
TOPIC_COMMAND = f"iot/commands/{DEVICE_ID}"

# Initialize the "Physical Hardware" locally
env = VirtualEnvironment()
network = NetworkSimulator()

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
hardware = ComprehensiveIoTDevice(env, device_id=DEVICE_ID, config=identical_config)

# ==========================================
# 1. STATE MANAGEMENT
# ==========================================
# We use a Queue to safely pass commands from the radio thread to the main thread
command_queue = queue.Queue()

# Default Cold-Start State
last_sleep_duration = 3600
current_temp = 25.0
current_volt = 3.3

# ==========================================
# 2. MQTT CALLBACKS (The Radio Antenna)
# ==========================================
def on_connect(client, userdata, flags, rc):
    print(f"[{DEVICE_ID}] 📡 Connected to MQTT Broker. Listening for AI commands...")
    client.subscribe(TOPIC_COMMAND)

def on_message(client, userdata, msg):
    """Triggered when the Cloud AI responds. Safely hands the payload to the main thread."""
    payload = json.loads(msg.payload.decode())
    command_queue.put(payload)

# ==========================================
# 3. CORE DEVICE LOOP
# ==========================================
def perform_ntp_sync():
    """Pings a real URL for RTT, but uses physics for the hardware clock offset."""
    print(f"[{DEVICE_ID}] ⏱️ Pinging REAL NTP Server (time.google.com)...")
    
    try:
        # Create the client and hit Google's actual time servers
        ntp_client = ntplib.NTPClient()
        response = ntp_client.request('time.google.com', version=3, timeout=5)
        
        # 1. REAL WORLD NETWORK LATENCY
        # This is your actual home Wi-Fi/ISP latency right now!
        real_rtt = response.delay
        
        # 2. SIMULATED HARDWARE DRIFT
        # We ask the physics engine how much the battery/temp ruined the clock
        _, simulated_offset = network.simulate_sync_exchange(env, hardware)
        
        print(f"[{DEVICE_ID}] ⏱️ Sync Complete! Real Internet RTT: {real_rtt * 1000:.2f}ms | Hardware Drift: {simulated_offset * 1000:.2f}ms")
        
        return real_rtt, simulated_offset
        
    except Exception as e:
        # If your actual internet drops, it safely falls back to the physics simulator
        print(f"[{DEVICE_ID}] ⚠️ Real NTP Ping Failed! Falling back to simulated network. Error: {e}")
        return network.simulate_sync_exchange(env, hardware)

def transmit_telemetry(rtt, calculated_offset):
    """Packages the exact features the AI expects and fires them to the cloud."""
    payload = {
        "device_id": DEVICE_ID,
        "quality_tier": "standard_device",
        "Time_of_Day_Hours": round((env.sim_time % 86400) / 3600, 2),
        "Wake_Temp_C": round(current_temp, 2),
        "Battery_Voltage_V": round(current_volt, 3),
        "Wake_Sync_RTT_Sec": round(rtt, 4),
        "Previous_Cycle_Drift_Sec": round(calculated_offset, 6),
        "Previous_Sleep_Sec": last_sleep_duration
    }
    print(f"[{DEVICE_ID}] 🚀 Transmitting telemetry to Cloud AI...")
    client.publish(TOPIC_TELEMETRY, json.dumps(payload))

# ==========================================
# BOOT SEQUENCE
# ==========================================
if __name__ == "__main__":
    client = mqtt.Client(client_id=DEVICE_ID)
    client.on_connect = on_connect
    client.on_message = on_message

    try:
        client.connect(BROKER_ADDRESS, BROKER_PORT, 60)
        client.loop_start() # Start network background thread
        
        # --- COLD START SEQUENCE ---
        print(f"\n[{DEVICE_ID}] ⚡ Booting up physical hardware...")
        rtt, offset = perform_ntp_sync()
        transmit_telemetry(rtt, offset)
        
        # --- THE ENDLESS LIFECYCLE LOOP ---
        while True:
            try:
                # 1. Wait for Cloud AI to command us (10-second timeout if backend fails)
                command = command_queue.get(timeout=10)
                sleep_target = command.get("safe_sleep_seconds", 3600)
                
                # 2. Enter Deep Sleep (In absolute REAL TIME)
                print(f"[{DEVICE_ID}] 💤 Shutting off radio. Entering Deep Sleep for {sleep_target} seconds...\n")
                sleep_start = time.time()
                time.sleep(sleep_target) 
                actual_slept_seconds = time.time() - sleep_start
                
                # 3. Wake Up & Calculate Physical Damage
                print(f"[{DEVICE_ID}] ⚡ Waking up! Processing hardware thermodynamics...")
                current_temp, current_volt = hardware.sleep_and_drift(actual_slept_seconds, total_sim_days=30)
                last_sleep_duration = actual_slept_seconds
                
                # 4. Sync & Transmit
                rtt, offset = perform_ntp_sync()
                transmit_telemetry(rtt, offset)

            except queue.Empty:
                # EDGE SAFETY FALLBACK: If the cloud goes offline, protect the hardware.
                print(f"[{DEVICE_ID}] ❌ Cloud AI failed to respond! Engaging offline safety fallback.")
                command_queue.put({"safe_sleep_seconds": 3600}) # Force a safe 1-hour sleep
                
    except KeyboardInterrupt:
        print(f"\n[{DEVICE_ID}] Powering down.")
        client.loop_stop()
        client.disconnect()