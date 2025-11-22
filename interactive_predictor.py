# Create: interactive_predictor.py

import pickle
import pandas as pd

# Load the saved model
with open('phone_price_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('feature_names.pkl', 'rb') as f:
    features = pickle.load(f)

print("="*60)
print("MOBILE PHONE PRICE PREDICTOR")
print("="*60)

# Get user input
print("\nEnter phone specifications:\n")
battery = int(input("Battery Power (mAh): "))
ram = int(input("RAM (MB, e.g., 4096 for 4GB): "))
px_h = int(input("Screen Height (pixels): "))
px_w = int(input("Screen Width (pixels): "))
fc = int(input("Front Camera (MP): "))
pc = int(input("Primary Camera (MP): "))
memory = int(input("Internal Memory (GB): "))

# Create specification
phone = {
    'battery_power': battery, 'blue': 1, 'clock_speed': 2.0,
    'dual_sim': 1, 'fc': fc, 'four_g': 1, 'int_memory': memory,
    'm_dep': 0.8, 'mobile_wt': 150, 'n_cores': 8, 'pc': pc,
    'px_height': px_h, 'px_width': px_w, 'ram': ram,
    'sc_h': 14, 'sc_w': 7, 'talk_time': 18,
    'three_g': 1, 'touch_screen': 1, 'wifi': 1
}

# Engineer features
phone['screen_area'] = phone['sc_h'] * phone['sc_w']
phone['pixel_density'] = (phone['px_height'] * phone['px_width']) / (phone['screen_area'] + 1)
phone['camera_total'] = phone['fc'] + phone['pc']
phone['connectivity_score'] = phone['blue'] + phone['four_g'] + phone['three_g'] + phone['wifi']
phone['ram_weight_ratio'] = phone['ram'] / (phone['mobile_wt'] + 1)

# Predict
input_array = [phone[f] for f in features]
input_scaled = scaler.transform([input_array])
prediction = model.predict(input_scaled)[0]

price_labels = {0: 'Low Cost', 1: 'Medium Cost', 2: 'High Cost', 3: 'Very High Cost'}

print("\n" + "="*60)
print(f"PREDICTED PRICE: {price_labels[prediction]}")
print("="*60)