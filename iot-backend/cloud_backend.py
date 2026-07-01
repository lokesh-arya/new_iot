"""cloud_backend.py

This module runs the cloud backend for an IoT demo project. It:
- Listens for device telemetry via MQTT
- Writes telemetry to InfluxDB (time-series DB)
- Maintains a local cryptographic audit trail (JSONL) to detect tampering
- Runs a pretrained LSTM model to predict safe sleep durations for devices
- Exposes a small FastAPI app used by the frontend for device listing and audit

"""

import json
import numpy as np
import pandas as pd
import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import paho.mqtt.client as mqtt
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS
import hashlib
import os
import time
from datetime import datetime, timezone
from dotenv import load_dotenv
from pathlib import Path

# Suppress TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from tensorflow.keras.models import load_model

load_dotenv()

# ------------------------------------------
# 1. Deployment / Networking configuration
# ------------------------------------------
# Environment variables are loaded from a .env file when available. Defaults
# are provided so the code can still run in local development or inside
# a Docker Compose network where service names act as hostnames.
MQTT_BROKER = os.getenv("MQTT_BROKER", "mosquitto")
MQTT_PORT = 1883
# Topic subscription uses a wildcard to listen for telemetry from any device
TELEMETRY_TOPIC = "iot/telemetry/+"

INFLUX_URL = os.getenv("INFLUX_URL", "http://influxdb:8086")
INFLUX_TOKEN = os.getenv("INFLUX_TOKEN")
INFLUX_ORG = os.getenv("INFLUX_ORG")
INFLUX_BUCKET = os.getenv("INFLUX_BUCKET")

# Safety margin reduces the model's prediction to keep devices operating
# conservatively (e.g. reduce predicted survival by 20%)
SAFETY_MARGIN = 0.80

# Resolve project-relative directories (works inside Docker and locally)
BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
MODELS_DIR = BASE_DIR / "models"

# ------------------------------------------
# 2. Time-series DB interface & Ledger
# ------------------------------------------
class TimeSeriesDB:
    """Light wrapper around InfluxDB client for this project.

    Methods intentionally return lightweight Python structures suitable for
    passing into other parts of the system (AI engine, API responses).
    If InfluxDB is unavailable the instance sets internal clients to None and
    the rest of the code falls back to printing/logging only.
    """

    def __init__(self):
        try:
            self.client = InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
            # Synchronous writes simplify the demo semantics (no batching)
            self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
            self.query_api = self.client.query_api()
            print(f"🗄️ InfluxDB Connection initialized at {INFLUX_URL} (Read/Write Ready).")
        except Exception as e:
            # If DB connection fails, keep object usable but mark write/query APIs as None
            print(f"⚠️ InfluxDB Connection Error: {e}")
            print("⚠️ Telemetry will only print to terminal.")
            self.write_api = None
            self.query_api = None

    def log_telemetry(self, device_id, payload, predicted_sleep, sync_mode, timestamp=None):
        """Write a single telemetry point to InfluxDB.

        The point contains device metadata as tags and the relevant numeric
        telemetry as fields. If `timestamp` is provided (used during ledger
        recovery), the historical timestamp is preserved when writing.
        """
        if not self.write_api: return

        point = Point("device_sync") \
            .tag("device_id", device_id) \
            .tag("quality_tier", payload.get("quality_tier", "standard_device")) \
            .tag("sync_mode", sync_mode) \
            .field("temperature_c", float(payload["Wake_Temp_C"])) \
            .field("voltage_v", float(payload["Battery_Voltage_V"])) \
            .field("rtt_sec", float(payload["Wake_Sync_RTT_Sec"])) \
            .field("measured_offset_sec", float(payload["Previous_Cycle_Drift_Sec"])) \
            .field("predicted_sleep_sec", int(predicted_sleep)) \
            .field("Time_of_Day_Hours", float(payload["Time_of_Day_Hours"])) \
            .field("Previous_Sleep_Sec", float(payload["Previous_Sleep_Sec"]))
            
        # FORCE UTC TIMEZONE TO PREVENT CROSS-COMPUTER ERRORS
        if timestamp:
            point = point.time(datetime.fromtimestamp(timestamp, tz=timezone.utc))
            
        try:
            self.write_api.write(bucket=INFLUX_BUCKET, org=INFLUX_ORG, record=point)
        except Exception as e:
            print(f"❌ Error writing to InfluxDB: {e}")

    def get_recent_features(self, device_id, limit=20):
        """Fetch the last `limit` records for a device and return a list of
        dicts shaped to match the AI model's expected input.
        If the DB is unavailable, return an empty list so callers can fall back
        to calibration behavior.
        """
        if not self.query_api: return []
        # Flux query selects the measurement and pivots fields into columns
        query = f'''
        from(bucket: "{INFLUX_BUCKET}")
        |> range(start: -7d)
        |> filter(fn: (r) => r._measurement == "device_sync" and r.device_id == "{device_id}")
        |> filter(fn: (r) => 
            r._field == "temperature_c" or
            r._field == "voltage_v" or
            r._field == "rtt_sec" or
            r._field == "measured_offset_sec" or
            r._field == "Time_of_Day_Hours" or
            r._field == "Previous_Sleep_Sec"
        )
        |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
        |> sort(columns: ["_time"], desc: false)
        |> tail(n: {limit})
        '''

        try:
            tables = self.query_api.query(query, org=INFLUX_ORG)
            results = []
            for table in tables:
                for record in table.records:
                    v = record.values
                    # Map DB fields to the shape used throughout the service
                    results.append({
                        "Time_of_Day_Hours": v.get("Time_of_Day_Hours", 0),
                        "Wake_Temp_C": v.get("temperature_c", 0),
                        "Battery_Voltage_V": v.get("voltage_v", 0),
                        "Wake_Sync_RTT_Sec": v.get("rtt_sec", 0),
                        "Previous_Cycle_Drift_Sec": v.get("measured_offset_sec", 0),
                        "Previous_Sleep_Sec": v.get("Previous_Sleep_Sec", 0),
                        "quality_tier": v.get("quality_tier", "standard_device")
                    })
            return results
        except Exception as e:
            print(f"❌ Error fetching AI features from InfluxDB: {e}")
            return []

    def get_active_devices(self):
        """Return a list of device IDs active in the last 24 hours.
        If the DB is not available, return a safe default so the frontend still
        renders something useful in development.
        """
        if not self.query_api: return ["Clone_B_Smart_001"]

        query = f'''
        import "influxdata/influxdb/schema"
        schema.tagValues(bucket: "{INFLUX_BUCKET}", tag: "device_id", start: -24h)
        '''
        try:
            tables = self.query_api.query(query, org=INFLUX_ORG)
            devices = [record.get_value() for table in tables for record in table.records]
            return devices if devices else ["Waiting for data..."]
        except Exception as e:
            print(f"❌ Error fetching active devices: {e}")
            return ["Database Error"]

    def get_device_history(self, device_id):
        """Return a recent timeline (dictionary list) of important metrics for
        one device. This is used by the API to render device timelines and
        by the ledger recovery routine to compare DB state with the audit trail.
        """
        if not self.query_api: return []

        query = f'''
        from(bucket: "{INFLUX_BUCKET}")
        |> range(start: -24h)
        |> filter(fn: (r) => r._measurement == "device_sync" and r.device_id == "{device_id}")
        |> filter(fn: (r) => 
            r._field == "measured_offset_sec" or 
            r._field == "predicted_sleep_sec" or 
            r._field == "temperature_c" or 
            r._field == "voltage_v" or 
            r._field == "rtt_sec"
        )
        |> tail(n: 100)
        '''
        try:
            tables = self.query_api.query(query, org=INFLUX_ORG)
            timeline = {}
            for table in tables:
                for record in table.records:
                    # Use a human readable time key for simple comparison later
                    time_str = record.get_time().astimezone().strftime("%H:%M:%S")
                    field = record.get_field()

                    if time_str not in timeline:
                        timeline[time_str] = {"time": time_str}

                    # Convert values to friendly units used by the frontend
                    if field == "measured_offset_sec":
                        timeline[time_str]["error"] = round(record.get_value() * 1000, 2)
                    elif field == "predicted_sleep_sec":
                        timeline[time_str]["predicted_sleep"] = int(record.get_value())
                    elif field == "temperature_c":
                        timeline[time_str]["temperature"] = round(record.get_value(), 2)
                    elif field == "voltage_v":
                        timeline[time_str]["voltage"] = round(record.get_value(), 2)
                    elif field == "rtt_sec":
                        timeline[time_str]["rtt_sec"] = round(record.get_value(), 3)

            sorted_history = sorted(list(timeline.values()), key=lambda x: x['time'])
            # Return the most recent 20 entries
            return sorted_history[-20:]
        except Exception as e:
            print(f"❌ Query Error in get_device_history: {e}")
            return []

class HashChainLogger:
    """Simple append-only cryptographic ledger using JSON Lines.

    Each ledger entry stores the serialized payload, the prior block hash and
    a SHA256 digest. This allows the service to detect tampering and recover
    missing/corrupted DB records by replaying backed-up telemetry.
    """
    def __init__(self):
        os.makedirs(LOGS_DIR, exist_ok=True)
        # Use a .jsonl file for O(1) appends and streaming reads
        self.log_file = LOGS_DIR / "audit_trail.jsonl"
        # Genesis previous-hash value for the first block
        self.last_hash = "0000000000000000000000000000000000000000000000000000000000000000"

        # If a ledger already exists, read the last line to pick up the chain
        if os.path.exists(self.log_file):
            try:
                with open(self.log_file, "r") as f:
                    last_line = None
                    for line in f:
                        last_line = line
                    if last_line:
                        self.last_hash = json.loads(last_line)["hash"]
            except Exception as e:
                print(f"❌ Error reading ledger file: {e}")

        print(f"🔗 Cryptographic Ledger initialized at {self.log_file}")

    def log_sync_event(self, device_id, payload, predicted_sleep, sync_mode, timestamp):
        """Append a new audit record containing the entire payload.

        Storing the full payload lets us restore DB entries later if needed.
        """
        data_to_hash = {
            "timestamp": timestamp,
            "device_id": device_id,
            "payload": payload,
            "predicted_sleep": predicted_sleep,
            "sync_mode": sync_mode
        }

        # Deterministic JSON string is required so hash checks are reproducible
        data_string = json.dumps(data_to_hash, sort_keys=True)
        combined_string = f"{data_string}_{self.last_hash}"
        new_hash = hashlib.sha256(combined_string.encode()).hexdigest()
        
        log_entry = {
            "data": data_to_hash,
            "previous_hash": self.last_hash,
            "hash": new_hash
        }
        
        # Append to the JSONL ledger; update in-memory last_hash on success
        try:
            with open(self.log_file, "a") as f:
                f.write(json.dumps(log_entry) + "\n")

            self.last_hash = new_hash
            print(f"   [Audit] 🔒 Payload anchored. Chain Hash: {new_hash[:8]}...")
        except Exception as e:
            print(f"❌ Failed to write to Cryptographic Ledger: {e}")

    def audit_and_recover(self, db_instance: TimeSeriesDB):
        """Verify the chain and restore any records that differ from the ledger.

        The routine:
        1. Loads a small cache of recent DB state for comparison
        2. Streams through the ledger, verifying each block's hash
        3. When a mismatch between the ledger and DB is detected, the
           original payload is re-inserted into InfluxDB using the stored
           timestamp so the DB is restored to the ledger's truth.
        """
        if not os.path.exists(self.log_file):
            return {"status": "error", "message": "No ledger found."}

        print("\n🔍 INITIATING BLOCKCHAIN AUDIT & RECOVERY...")
        expected_prev_hash = "0000000000000000000000000000000000000000000000000000000000000000"
        blocks_verified = 0
        records_recovered = 0

        try:
            # Pre-fetch a compact view of recent DB state for each device so we
            # can cheaply detect discrepancies without querying per-block.
            db_cache = {}
            for dev_id in db_instance.get_active_devices():
                if dev_id not in ["Waiting for data...", "Database Error"]:
                    history = db_instance.get_device_history(dev_id)
                    # Map time -> error(ms) for quick lookup
                    db_cache[dev_id] = {h["time"]: h["error"] for h in history}

            with open(self.log_file, "r") as f:
                for line_number, line in enumerate(f, 1):
                    block = json.loads(line)

                    # 1) Verify chain integrity: previous_hash must match
                    if block["previous_hash"] != expected_prev_hash:
                        return {"status": "breach", "message": f"🚨 CHAIN BROKEN at Block {line_number}! Previous hash mismatch."}

                    # 2) Recalculate the hash for the block to check for tampering
                    data_string = json.dumps(block["data"], sort_keys=True)
                    combined_string = f"{data_string}_{expected_prev_hash}"
                    calculated_hash = hashlib.sha256(combined_string.encode()).hexdigest()

                    if calculated_hash != block["hash"]:
                        return {"status": "breach", "message": f"🚨 DATA TAMPERED at Block {line_number}! Hash invalid."}

                    expected_prev_hash = block["hash"]
                    blocks_verified += 1

                    # 3) Compare the ledger's payload against DB cached state
                    d = block["data"]
                    dev_id = d["device_id"]
                    
                    # FORCE TIMEZONE AWARE PARSING
                    dt_local = datetime.fromtimestamp(d["timestamp"], tz=timezone.utc).astimezone()
                    time_str = dt_local.strftime("%H:%M:%S")
                    
                    expected_error_ms = round(float(d["payload"]["Previous_Cycle_Drift_Sec"]) * 1000, 2)
                    
                    # ASSUME MISSING OR CORRUPTED BY DEFAULT
                    needs_recovery = True 
                    
                    if dev_id in db_cache and time_str in db_cache[dev_id]:
                        actual_error_ms = db_cache[dev_id][time_str]
                        if abs(expected_error_ms - actual_error_ms) <= 0.05:
                            needs_recovery = False 
                    
                    if needs_recovery:
                        try:
                            db_instance.log_telemetry(
                                device_id=dev_id, 
                                payload=d["payload"], 
                                predicted_sleep=d["predicted_sleep"], 
                                sync_mode=d["sync_mode"],
                                timestamp=d["timestamp"]
                            )
                            records_recovered += 1
                        except Exception as e:
                            print(f"⚠️ Failed to recover record at block {line_number} to DB: {e}")

            # Summary message for operators
            if records_recovered == 0:
                message = "Chain verified. No database corruption detected."
            else:
                message = f"Chain verified. Restored {records_recovered} corrupted DB records."

            print(f"✅ Audit Passed. {blocks_verified} blocks verified. {records_recovered} records restored to DB.")
            return {
                "status": "secure", 
                "blocks_verified": blocks_verified, 
                "records_recovered": records_recovered,
                "message": message
            }
        except Exception as e:
            return {"status": "error", "message": f"Critical error during audit: {e}"}

# ==========================================
# 3. AI PREDICTION ENGINE
# ==========================================
class AIEngine:
    def __init__(self):
        print("🧠 Loading LSTM Brain (Self-Normalizing)...")
        
        model_files = sorted(MODELS_DIR.glob("lstm_run_*.keras"))
        
        if not model_files:
            raise FileNotFoundError(f"❌ No .keras models found in {MODELS_DIR}! Run train_lstm.py first.")
            
        latest_model_path = model_files[-1]
        self.model = load_model(latest_model_path)
        
        json_path = str(latest_model_path).replace(".keras", "_info.json")
        try:
            with open(json_path, "r") as f:
                model_info = json.load(f)
            self.expected_features = model_info["input_features"]
            self.MAX_SURVIVAL_SEC = model_info["max_survival_sec_constant"]
        except Exception as e:
            raise RuntimeError(f"❌ Failed to load JSON info file: {e}")
            
        print(f"✅ Active Model: {latest_model_path.name}")
        
    def predict_safe_sleep(self, memory_buffer):
        df_mem = pd.DataFrame(memory_buffer)
        
        tier_col = f"Quality_Tier_{memory_buffer[-1].get('quality_tier', 'standard_device')}"
        df_mem[tier_col] = 1
        
        for col in self.expected_features:
            if col not in df_mem.columns:
                df_mem[col] = 0
                
        df_mem = df_mem[self.expected_features]
        
        X_tensor = np.array([df_mem.values]).astype(np.float32)
        scaled_pred = self.model.predict(X_tensor, verbose=0)
        
        predicted_seconds = scaled_pred[0][0] * self.MAX_SURVIVAL_SEC
        safe_sleep = int(predicted_seconds * SAFETY_MARGIN)
        return max(300, min(safe_sleep, 86400)) 

# ==========================================
# 4. MQTT BROKER (The Listener)
# ==========================================
db = TimeSeriesDB()
ledger = HashChainLogger()
ai = None 

def on_connect(client, userdata, flags, rc):
    print("📡 Connected to MQTT Broker. Listening for all device telemetry...")
    client.subscribe(TELEMETRY_TOPIC)

def on_message(client, userdata, msg):
    try:
        payload = json.loads(msg.payload.decode())
        device_id = payload.pop("device_id") 
        quality_tier = payload.get("quality_tier", "standard_device")
        
        print(f"\n📩 Incoming Telemetry from {device_id}...")
        
        current_timestamp = time.time()
        
        past_features = db.get_recent_features(device_id, limit=19)
        
        payload_for_ai = payload.copy()
        payload_for_ai["quality_tier"] = quality_tier
        past_features.append(payload_for_ai)
        
        if len(past_features) < 20:
            sync_mode = "Calibration Mode"
            safe_sleep_sec = 3600
            print(f"   ⚙️ Calibration Mode ({len(past_features)}/20). Commanding fixed sleep: 3600s")
        else:
            sync_mode = "AI Managed"
            safe_sleep_sec = ai.predict_safe_sleep(past_features)
            print(f"   🤖 AI Predicts safe survival limit. Commanding sleep: {safe_sleep_sec}s")

        # Database Log
         
        # PASSING YOUR TIMESTAMP TO BOTH
        db.log_telemetry(device_id, payload, safe_sleep_sec, sync_mode, timestamp=current_timestamp)
        # Master Ledger Backup
        ledger.log_sync_event(device_id, payload, safe_sleep_sec, sync_mode, timestamp=current_timestamp)
        
        command_topic = f"iot/commands/{device_id}"
        client.publish(command_topic, json.dumps({"safe_sleep_seconds": safe_sleep_sec}))
    except Exception as e:
        print(f"❌ Error processing incoming MQTT message: {e}")

def start_mqtt_listener():
    try:
        client = mqtt.Client(client_id="Cloud_Backend_Core")
        client.on_connect = on_connect
        client.on_message = on_message
        client.connect(MQTT_BROKER, MQTT_PORT, 60)
        client.loop_forever()
    except Exception as e:
        print(f"❌ Fatal Error in MQTT Listener: {e}")

# ==========================================
# 5. FASTAPI APP (For the React Frontend)
# ==========================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global ai
    try:
        ai = AIEngine()
    except Exception as e:
        print(f"⚠️ Warning: AI Engine failed to load during startup: {e}")
        
    threading.Thread(target=start_mqtt_listener, daemon=True).start()
    yield

app = FastAPI(title="IoT Stopwatch Core", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"], 
    allow_headers=["*"], 
)

@app.get("/status")
def get_status():
    return {"status": "online", "ai_model": "loaded", "mqtt_broker": MQTT_BROKER}

# ==========================================
# 🛑 MALICIOUS ENDPOINT (For Demo Purposes)
# ==========================================
@app.get("/api/system/simulate-hack")
def simulate_cyber_attack(device_id: str):
    """Maliciously alters the database to hide SLA breaches, but DOES NOT touch the ledger."""
    if not db.query_api:
        return {"status": "error", "message": "Database not connected."}
        
    print(f"\n🚨 WARNING: Malicious attack initiated on {device_id}'s database records!")
    
    # 1. Fetch the last 5 real records
    query = f'''
    from(bucket: "{INFLUX_BUCKET}")
    |> range(start: -24h)
    |> filter(fn: (r) => r._measurement == "device_sync" and r.device_id == "{device_id}")
    |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
    |> sort(columns: ["_time"], desc: false)
    |> tail(n: 5)
    '''
    
    try:
        tables = db.query_api.query(query, org=INFLUX_ORG)
        points_hacked = 0
        
        for table in tables:
            for record in table.records:
                v = record.values
                
                # 2. Overwrite the record. 
                # By passing the EXACT same timestamp, InfluxDB overwrites the old data.
                # THE HACK: We force "measured_offset_sec" to 0.002 (2ms) to fake perfect health.
                point = Point("device_sync") \
                    .tag("device_id", device_id) \
                    .tag("quality_tier", v.get("quality_tier", "standard_device")) \
                    .tag("sync_mode", v.get("sync_mode", "AI Managed")) \
                    .field("temperature_c", float(v.get("temperature_c", 25.0))) \
                    .field("voltage_v", float(v.get("voltage_v", 3.0))) \
                    .field("rtt_sec", float(v.get("rtt_sec", 0.02))) \
                    .field("measured_offset_sec", 0.002) \
                    .field("predicted_sleep_sec", int(v.get("predicted_sleep_sec", 3600))) \
                    .field("Time_of_Day_Hours", float(v.get("Time_of_Day_Hours", 12.0))) \
                    .field("Previous_Sleep_Sec", float(v.get("Previous_Sleep_Sec", 3600))) \
                    .time(record.get_time()) 
                    
                db.write_api.write(bucket=INFLUX_BUCKET, org=INFLUX_ORG, record=point)
                points_hacked += 1
                
        print(f"💀 SUCCESS: {points_hacked} records altered. Fake data injected.")
        return {"status": "success", "message": f"Altered {points_hacked} records."}
        
    except Exception as e:
        print(f"❌ Hack failed: {e}")
        return {"status": "error", "message": str(e)}
    
# Trigger Tamper Check & Recovery
@app.get("/api/system/audit")
def trigger_audit_and_recovery():
    """Validates the cryptographic ledger and restores any altered/deleted DB data."""
    try:
        result = ledger.audit_and_recover(db)
        return result
    except Exception as e:
        return {"status": "error", "message": f"Endpoint execution failed: {e}"}

@app.get("/api/devices")
def get_all_devices():
    try:
        active_ids = db.get_active_devices()
        if not active_ids or active_ids == ["Waiting for data..."] or active_ids == ["Database Error"]:
            return {"devices": []}
            
        detailed_devices = []
        for did in active_ids:
            history = db.get_device_history(did)
            sync_count = len(history)
            status = f"Calibration Mode ({sync_count}/20 Syncs)" if sync_count < 20 else "Online (AI Managed)"
            latest_sleep = history[-1].get("predicted_sleep", 0) if history else 0
            
            detailed_devices.append({
                "id": did,
                "status": status,
                "predicted_sleep_remaining": latest_sleep
            })
        return {"devices": detailed_devices}
    except Exception as e:
        print(f"❌ Error in /api/devices endpoint: {e}")
        return {"devices": []}

@app.get("/api/device/{device_id}")
def get_device_data(device_id: str):
    try:
        history = db.get_device_history(device_id)
        sync_count = len(history)
        
        status = f"Calibration Mode ({sync_count}/20 Syncs)" if sync_count < 20 else "Online (AI Managed)"
        current_drift = history[-1].get("error", 0.0) if history else 0.0
        latest_sleep = history[-1].get("predicted_sleep", 0) if history else 0
        latest_temp = history[-1].get("temperature", None) if history else None
        latest_voltage = history[-1].get("voltage", None) if history else None
        latest_rtt = history[-1].get("rtt_sec", None) if history else None

        return {
            "device_id": device_id,
            "status": status,
            "current_drift_ms": current_drift,
            "predicted_sleep_remaining": latest_sleep,
            "temperature": latest_temp,
            "voltage": latest_voltage,
            "rtt_sec": latest_rtt,
            "recent_telemetry": history
        }
    except Exception as e:
        print(f"❌ Error in /api/device/{device_id} endpoint: {e}")
        return {"error": "Failed to fetch device data"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("cloud_backend:app", host="0.0.0.0", port=8000, reload=False)