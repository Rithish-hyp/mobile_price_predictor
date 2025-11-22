"""
Mobile Phone Price Predictor - EASY TO USE VERSION
After training the model, use this script to predict prices for new phones
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler

# ============================================================================
# OPTION 1: SAVE THE TRAINED MODEL (Run this once after training)
# ============================================================================

def save_model(model, scaler, feature_names):
    """Save the trained model for future use"""
    print("\n" + "="*80)
    print("SAVING MODEL")
    print("="*80)
    
    # Save model
    with open('phone_price_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("[OK] Model saved as: phone_price_model.pkl")
    
    # Save scaler
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("[OK] Scaler saved as: scaler.pkl")
    
    # Save feature names
    with open('feature_names.pkl', 'wb') as f:
        pickle.dump(feature_names, f)
    print("[OK] Feature names saved as: feature_names.pkl")
    
    print("\n[SUCCESS] Model saved successfully!")
    print("You can now use predict_phone_price() anytime without retraining!")

# ============================================================================
# OPTION 2: LOAD THE SAVED MODEL
# ============================================================================

def load_model():
    """Load the previously trained model"""
    print("\n" + "="*80)
    print("LOADING MODEL")
    print("="*80)
    
    try:
        # Load model
        with open('phone_price_model.pkl', 'rb') as f:
            model = pickle.load(f)
        print("[OK] Model loaded")
        
        # Load scaler
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        print("[OK] Scaler loaded")
        
        # Load feature names
        with open('feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
        print("[OK] Feature names loaded")
        
        print("\n[SUCCESS] Model ready for predictions!")
        return model, scaler, feature_names
        
    except FileNotFoundError:
        print("\n[ERROR] Model files not found!")
        print("Please run the training script first and save the model.")
        return None, None, None

# ============================================================================
# OPTION 3: PREDICT PHONE PRICE - EASY METHOD
# ============================================================================

def predict_phone_price_easy(battery_power, ram, px_height, px_width, 
                             front_camera=5, primary_camera=12, 
                             int_memory=32, four_g=1, wifi=1):
    """
    Predict phone price with minimal inputs (easy method)
    
    Required Parameters:
        battery_power: Battery capacity in mAh (e.g., 3000)
        ram: RAM in MB (e.g., 4096 for 4GB)
        px_height: Screen resolution height (e.g., 1920)
        px_width: Screen resolution width (e.g., 1080)
    
    Optional Parameters (have defaults):
        front_camera: Front camera MP (default: 5)
        primary_camera: Primary camera MP (default: 12)
        int_memory: Internal memory in GB (default: 32)
        four_g: Has 4G? 1=Yes, 0=No (default: 1)
        wifi: Has WiFi? 1=Yes, 0=No (default: 1)
    """
    
    print("\n" + "="*80)
    print("PREDICTING PHONE PRICE - EASY METHOD")
    print("="*80)
    
    # Load model
    model, scaler, feature_names = load_model()
    if model is None:
        return None
    
    # Create full specification with defaults
    phone_specs = {
        'battery_power': battery_power,
        'blue': 1,  # Most phones have Bluetooth
        'clock_speed': 2.0,  # Average processor speed
        'dual_sim': 1,  # Most phones have dual SIM
        'fc': front_camera,
        'four_g': four_g,
        'int_memory': int_memory,
        'm_dep': 0.8,  # Average depth
        'mobile_wt': 150,  # Average weight
        'n_cores': 8,  # Modern phones have 8 cores
        'pc': primary_camera,
        'px_height': px_height,
        'px_width': px_width,
        'ram': ram,
        'sc_h': 14,  # Average screen height
        'sc_w': 7,  # Average screen width
        'talk_time': 18,  # Average talk time
        'three_g': 1,  # Most phones have 3G
        'touch_screen': 1,  # All modern phones have touch screen
        'wifi': wifi,
    }
    
    # Calculate engineered features
    phone_specs['screen_area'] = phone_specs['sc_h'] * phone_specs['sc_w']
    phone_specs['pixel_density'] = (phone_specs['px_height'] * phone_specs['px_width']) / (phone_specs['screen_area'] + 1)
    phone_specs['camera_total'] = phone_specs['fc'] + phone_specs['pc']
    phone_specs['connectivity_score'] = phone_specs['blue'] + phone_specs['four_g'] + phone_specs['three_g'] + phone_specs['wifi']
    phone_specs['ram_weight_ratio'] = phone_specs['ram'] / (phone_specs['mobile_wt'] + 1)
    
    # Print specifications
    print("\nPhone Specifications:")
    print("-"*80)
    print(f"Battery Power: {battery_power} mAh")
    print(f"RAM: {ram/1024:.0f} GB")
    print(f"Screen Resolution: {px_width} x {px_height}")
    print(f"Front Camera: {front_camera} MP")
    print(f"Primary Camera: {primary_camera} MP")
    print(f"Internal Memory: {int_memory} GB")
    print(f"4G Support: {'Yes' if four_g else 'No'}")
    print(f"WiFi: {'Yes' if wifi else 'No'}")
    
    # Prepare for prediction
    input_array = [phone_specs[feature] for feature in feature_names]
    input_df = pd.DataFrame([input_array], columns=feature_names)
    input_scaled = scaler.transform(input_df)
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    price_labels = {0: 'Low Cost', 1: 'Medium Cost', 2: 'High Cost', 3: 'Very High Cost'}
    
    print("\n" + "="*80)
    print(f"PREDICTED PRICE RANGE: {price_labels[prediction]}")
    print("="*80)
    
    # Show probabilities
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(input_scaled)[0]
        print("\nPrediction Confidence:")
        print("-"*80)
        for idx, prob in enumerate(probabilities):
            bar = '█' * int(prob * 40)
            print(f"{price_labels[idx]:.<20} {prob*100:>5.1f}% {bar}")
    
    return prediction, price_labels[prediction]

# ============================================================================
# OPTION 4: PREDICT PHONE PRICE - DETAILED METHOD
# ============================================================================

def predict_phone_price_detailed(phone_specs_dict):
    """
    Predict phone price with full specification details
    
    Parameters:
        phone_specs_dict: Dictionary with ALL phone specifications
    
    Example:
        specs = {
            'battery_power': 3000,
            'blue': 1,
            'clock_speed': 2.5,
            'dual_sim': 1,
            'fc': 8,
            'four_g': 1,
            'int_memory': 64,
            'm_dep': 0.8,
            'mobile_wt': 150,
            'n_cores': 8,
            'pc': 16,
            'px_height': 1920,
            'px_width': 1080,
            'ram': 4096,
            'sc_h': 14,
            'sc_w': 7,
            'talk_time': 20,
            'three_g': 1,
            'touch_screen': 1,
            'wifi': 1
        }
    """
    
    print("\n" + "="*80)
    print("PREDICTING PHONE PRICE - DETAILED METHOD")
    print("="*80)
    
    # Load model
    model, scaler, feature_names = load_model()
    if model is None:
        return None
    
    # Calculate engineered features
    phone_specs_dict['screen_area'] = phone_specs_dict['sc_h'] * phone_specs_dict['sc_w']
    phone_specs_dict['pixel_density'] = (phone_specs_dict['px_height'] * phone_specs_dict['px_width']) / (phone_specs_dict['screen_area'] + 1)
    phone_specs_dict['camera_total'] = phone_specs_dict['fc'] + phone_specs_dict['pc']
    phone_specs_dict['connectivity_score'] = (phone_specs_dict['blue'] + phone_specs_dict['four_g'] + 
                                              phone_specs_dict['three_g'] + phone_specs_dict['wifi'])
    phone_specs_dict['ram_weight_ratio'] = phone_specs_dict['ram'] / (phone_specs_dict['mobile_wt'] + 1)
    
    # Print all specifications
    print("\nDetailed Phone Specifications:")
    print("-"*80)
    for key, value in phone_specs_dict.items():
        print(f"{key:.<30} {value}")
    
    # Prepare for prediction
    input_array = [phone_specs_dict[feature] for feature in feature_names]
    input_df = pd.DataFrame([input_array], columns=feature_names)
    input_scaled = scaler.transform(input_df)
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    price_labels = {0: 'Low Cost', 1: 'Medium Cost', 2: 'High Cost', 3: 'Very High Cost'}
    
    print("\n" + "="*80)
    print(f"PREDICTED PRICE RANGE: {price_labels[prediction]}")
    print("="*80)
    
    # Show probabilities
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(input_scaled)[0]
        print("\nPrediction Confidence:")
        print("-"*80)
        for idx, prob in enumerate(probabilities):
            bar = '█' * int(prob * 40)
            print(f"{price_labels[idx]:.<20} {prob*100:>5.1f}% {bar}")
    
    return prediction, price_labels[prediction]

# ============================================================================
# OPTION 5: BATCH PREDICTION (Multiple Phones at Once)
# ============================================================================

def predict_batch_from_csv(csv_file):
    """
    Predict prices for multiple phones from a CSV file
    
    Parameters:
        csv_file: Path to CSV file containing phone specifications
    """
    
    print("\n" + "="*80)
    print("BATCH PREDICTION FROM CSV")
    print("="*80)
    
    # Load model
    model, scaler, feature_names = load_model()
    if model is None:
        return None
    
    # Load phones data
    print(f"\nLoading phones from: {csv_file}")
    df = pd.read_csv(csv_file)
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    
    # Calculate engineered features
    df['screen_area'] = df['sc_h'] * df['sc_w']
    df['pixel_density'] = (df['px_height'] * df['px_width']) / (df['screen_area'] + 1)
    df['camera_total'] = df['fc'] + df['pc']
    df['connectivity_score'] = df['blue'] + df['four_g'] + df['three_g'] + df['wifi']
    df['ram_weight_ratio'] = df['ram'] / (df['mobile_wt'] + 1)
    
    # Prepare data
    X = df[feature_names]
    X_scaled = scaler.transform(X)
    
    # Make predictions
    predictions = model.predict(X_scaled)
    price_labels = {0: 'Low Cost', 1: 'Medium Cost', 2: 'High Cost', 3: 'Very High Cost'}
    df['predicted_price_range'] = [price_labels[p] for p in predictions]
    
    # Save results
    output_file = 'predicted_prices.csv'
    df.to_csv(output_file, index=False)
    
    print(f"\n[SUCCESS] Predictions completed for {len(df)} phones")
    print(f"[SUCCESS] Results saved to: {output_file}")
    
    # Show summary
    print("\nPrediction Summary:")
    print("-"*80)
    print(df['predicted_price_range'].value_counts().to_string())
    
    return df

# ============================================================================
# EXAMPLES - HOW TO USE
# ============================================================================

if __name__ == "__main__":
    
    print("="*80)
    print("MOBILE PHONE PRICE PREDICTOR")
    print("="*80)
    print("\nChoose how you want to use the predictor:\n")
    print("1. EASY METHOD - Predict with basic specs (recommended)")
    print("2. DETAILED METHOD - Predict with full specifications")
    print("3. BATCH METHOD - Predict multiple phones from CSV")
    print("4. INTERACTIVE METHOD - Input specs interactively")
    print("\n" + "="*80)
    
    choice = input("\nEnter your choice (1-4): ").strip()
    
    if choice == '1':
        # EXAMPLE 1: Easy Method
        print("\n--- EXAMPLE: Budget Phone ---")
        predict_phone_price_easy(
            battery_power=2500,
            ram=2048,  # 2GB RAM
            px_height=1280,
            px_width=720,
            front_camera=5,
            primary_camera=8,
            int_memory=16
        )
        
        print("\n" + "="*80)
        print("\n--- EXAMPLE: Flagship Phone ---")
        predict_phone_price_easy(
            battery_power=5000,
            ram=8192,  # 8GB RAM
            px_height=2400,
            px_width=1080,
            front_camera=32,
            primary_camera=108,
            int_memory=256
        )
    
    elif choice == '2':
        # EXAMPLE 2: Detailed Method
        print("\n--- EXAMPLE: Mid-Range Phone ---")
        phone_specs = {
            'battery_power': 4000,
            'blue': 1,
            'clock_speed': 2.3,
            'dual_sim': 1,
            'fc': 16,
            'four_g': 1,
            'int_memory': 128,
            'm_dep': 0.8,
            'mobile_wt': 180,
            'n_cores': 8,
            'pc': 48,
            'px_height': 2340,
            'px_width': 1080,
            'ram': 6144,  # 6GB RAM
            'sc_h': 15.5,
            'sc_w': 7.2,
            'talk_time': 22,
            'three_g': 1,
            'touch_screen': 1,
            'wifi': 1
        }
        predict_phone_price_detailed(phone_specs)
    
    elif choice == '3':
        # EXAMPLE 3: Batch Prediction
        csv_file = input("\nEnter CSV filename (or press Enter for 'mobile_price_data.csv'): ").strip()
        if not csv_file:
            csv_file = 'mobile_price_data.csv'
        predict_batch_from_csv(csv_file)
    
    elif choice == '4':
        # EXAMPLE 4: Interactive Input
        print("\n--- INTERACTIVE PHONE PRICE PREDICTOR ---")
        print("Enter phone specifications (press Enter for default values):\n")
        
        battery = input("Battery Power (mAh) [default: 3000]: ").strip() or "3000"
        ram = input("RAM (MB, e.g., 4096 for 4GB) [default: 4096]: ").strip() or "4096"
        px_h = input("Screen Height (pixels) [default: 1920]: ").strip() or "1920"
        px_w = input("Screen Width (pixels) [default: 1080]: ").strip() or "1080"
        fc = input("Front Camera (MP) [default: 8]: ").strip() or "8"
        pc = input("Primary Camera (MP) [default: 16]: ").strip() or "16"
        memory = input("Internal Memory (GB) [default: 64]: ").strip() or "64"
        
        predict_phone_price_easy(
            battery_power=int(battery),
            ram=int(ram),
            px_height=int(px_h),
            px_width=int(px_w),
            front_camera=int(fc),
            primary_camera=int(pc),
            int_memory=int(memory)
        )
    
    else:
        print("\n[ERROR] Invalid choice!")
    
    print("\n" + "="*80)
    print("DONE!")
    print("="*80)

# Predict a Budget Phone
predict_phone_price_easy(
    battery_power=2500,
    ram=2048,           # 2GB RAM
    px_height=1280,
    px_width=720,
    front_camera=5,
    primary_camera=8,
    int_memory=16
)

# Predict a Flagship Phone
predict_phone_price_easy(
    battery_power=5000,
    ram=8192,           # 8GB RAM
    px_height=2400,
    px_width=1080,
    front_camera=32,
    primary_camera=108,
    int_memory=256
)