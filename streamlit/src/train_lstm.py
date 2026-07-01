import pandas as pd
import numpy as np
import json
from datetime import datetime
from pathlib import Path
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Normalization, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, Callback 

# ==========================================
# 0. PATH CONFIGURATION (The Bulletproof Way)
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

def run_training(dataset_name=None, epochs=30, batch_size=32, progress_callback=None):
    # Use pathlib to point exactly to the data folder
    dataset_path = DATA_DIR / dataset_name
    print(f"Loading Time-to-Event dataset from {dataset_path}...")
    
    if not dataset_path.exists():
        raise FileNotFoundError(f"Cannot find {dataset_name} in data folder. Please run your generator first.")
        
    df = pd.read_csv(dataset_path)

    # 1. FEATURE SELECTION
    core_features = [
        'Time_of_Day_Hours',       
        'Wake_Temp_C',             
        'Battery_Voltage_V',       
        'Wake_Sync_RTT_Sec',          
        'Previous_Cycle_Drift_Sec',   
        'Previous_Sleep_Sec'       
    ]
    target_col = 'Target_Survival_Sec'
    
    # One-Hot Encode the Hardware Tier
    df = pd.get_dummies(df, columns=['Quality_Tier'], drop_first=False)
    quality_cols = [col for col in df.columns if 'Quality_Tier' in col]
    input_features = core_features + quality_cols

    # 2. MANUAL SCALING 
    print("Applying Absolute Target Scaling (Max 24h)...")
    MAX_SURVIVAL_SEC = 86400.0  
    scaled_target = (df[target_col] / MAX_SURVIVAL_SEC).values

    features_df = df[input_features].copy()
    features_df['Device_ID'] = df['Device_ID'].values 

    # 3. SLICING INTO TIME HORIZONS
    WINDOW_SIZE = 20

    def create_sequences(features_data, target_data, window_size):
        X, y = [], []
        for i in range(len(features_data) - window_size):
            X.append(features_data[i : i + window_size])
            y.append(target_data[i + window_size]) 
        return np.array(X), np.array(y)

    print(f"Slicing data into {WINDOW_SIZE}-event sequences...")
    X_list, y_list = [], []

    for device_id, group_indices in df.groupby('Device_ID').groups.items():
        dev_features = features_df.loc[group_indices].drop('Device_ID', axis=1).values
        dev_target = scaled_target[group_indices]
        
        if len(dev_features) > WINDOW_SIZE:
            X_device, y_device = create_sequences(dev_features, dev_target, WINDOW_SIZE)
            X_list.append(X_device)
            y_list.append(y_device)

    X = np.vstack(X_list).astype(np.float32)
    y = np.concatenate(y_list).astype(np.float32)

    print(f"Final Input Tensor Shape (X): {X.shape}")
    print(f"Final Output Tensor Shape (y): {y.shape}")
    
    # 4. BUILD THE COUNTDOWN LSTM
    print("Building the Neural Network...")
    
    # REMOVED input_shape from here!
    normalizer = Normalization(axis=-1)
    normalizer.adapt(X)

    model = Sequential()
    # ADDED explicit Input layer here!
    model.add(Input(shape=(X.shape[1], X.shape[2])))
    # The normalizer goes next
    model.add(normalizer)
    model.add(LSTM(units=64, return_sequences=False))
    model.add(Dropout(0.1)) 
    model.add(Dense(units=32, activation='relu'))
    model.add(Dense(units=16, activation='relu'))
    # Linear output handles >1.0 numbers beautifully
    model.add(Dense(units=1, activation='linear'))

    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    
    # --- ADDED: Custom Streamlit Callback ---
    # We dynamically create a Keras Callback class that triggers our UI hook
    callbacks_list = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    ]
    
    if progress_callback:
        class StreamlitProgressCallback(Callback):
            def on_epoch_end(self, epoch, logs=None):
                # Keras epochs are 0-indexed, so we add 1 for the human-readable UI
                progress_callback(epoch + 1, epochs)
                
        # Inject our custom UI hook into the training loop
        callbacks_list.append(StreamlitProgressCallback())

    # 5. TRAIN
    history = model.fit(
        X, y, 
        epochs=epochs, 
        batch_size=batch_size, 
        validation_split=0.3, 
        verbose=1,
        callbacks=callbacks_list
    )

    # 6. EXPORT ARTIFACTS (The Buddy System)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Create a unique timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_filename = f"lstm_run_{timestamp}.keras"
    json_filename = f"lstm_run_{timestamp}_info.json"
    
    # Save the single all-inclusive model file
    model.save(MODELS_DIR / model_filename)
    
    # Create and save the Metadata JSON
    metadata = {
        "run_date": timestamp,
        "dataset_used": dataset_name,
        "epochs_run": len(history.history['loss']),
        "batch_size": batch_size,
        "window_size": WINDOW_SIZE,
        "max_survival_sec_constant": MAX_SURVIVAL_SEC,
        "input_features": input_features,
        "final_val_loss": round(history.history['val_loss'][-1], 5)
    }
    
    with open(MODELS_DIR / json_filename, "w") as f:
        json.dump(metadata, f, indent=4)
        
    print("\n=======================================================")
    print("✅ AI Training Complete!")
    print(f"🧠 Model Saved: models/{model_filename}")
    print(f"📄 Meta  Saved: models/{json_filename}")
    print("=======================================================")
    
    return history.history

# ==========================================
# TERMINAL EXECUTION BLOCK
# ==========================================
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import glob
    
    print("--- Starting AI Training Session ---")
    
    # Automatically find the most recently generated dataset
    datasets_found = sorted(glob.glob(str(DATA_DIR / "dataset_*.csv")))
    
    if not datasets_found:
        print("❌ No datasets found in the data directory. Please run generate_data.py first.")
    else:
        latest_dataset = Path(datasets_found[-1]).name
        print(f"📊 Auto-selected latest dataset: {latest_dataset}")
        
        training_history = run_training(dataset_name=latest_dataset, epochs=50, batch_size=64)

        # Render the Learning Curve
        plt.figure(figsize=(10, 6))
        plt.plot(training_history['loss'], label='Training Loss (MSE)', color='blue')
        plt.plot(training_history['val_loss'], label='Validation Loss', color='orange')
        plt.title('Stopwatch AI: Learning Curve')
        plt.xlabel('Epochs')
        plt.ylabel('Mean Squared Error (Scaled Time)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()