import tkinter as tk
from tkinter import ttk, messagebox
import pickle

# Load model
with open('phone_price_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('feature_names.pkl', 'rb') as f:
    features = pickle.load(f)

def predict():
    try:
        # Get values
        battery = int(entry_battery.get())
        ram = int(entry_ram.get())
        px_h = int(entry_px_h.get())
        px_w = int(entry_px_w.get())
        fc = int(entry_fc.get())
        pc = int(entry_pc.get())
        memory = int(entry_memory.get())
        
        # Create specs
        phone = {
            'battery_power': battery, 'blue': 1, 'clock_speed': 2.0,
            'dual_sim': 1, 'fc': fc, 'four_g': 1, 'int_memory': memory,
            'm_dep': 0.8, 'mobile_wt': 150, 'n_cores': 8, 'pc': pc,
            'px_height': px_h, 'px_width': px_w, 'ram': ram,
            'sc_h': 14, 'sc_w': 7, 'talk_time': 18,
            'three_g': 1, 'touch_screen': 1, 'wifi': 1,
            'screen_area': 98, 'pixel_density': 0, 'camera_total': 0,
            'connectivity_score': 4, 'ram_weight_ratio': 0
        }
        
        phone['screen_area'] = phone['sc_h'] * phone['sc_w']
        phone['pixel_density'] = (phone['px_height'] * phone['px_width']) / (phone['screen_area'] + 1)
        phone['camera_total'] = phone['fc'] + phone['pc']
        phone['ram_weight_ratio'] = phone['ram'] / (phone['mobile_wt'] + 1)
        
        # Predict
        input_array = [phone[f] for f in features]
        input_scaled = scaler.transform([input_array])
        prediction = model.predict(input_scaled)[0]
        
        price_labels = {0: 'Low Cost', 1: 'Medium Cost', 2: 'High Cost', 3: 'Very High Cost'}
        result = price_labels[prediction]
        
        # Show result
        messagebox.showinfo("Prediction Result", f"Predicted Price Range:\n\n{result}")
        
    except Exception as e:
        messagebox.showerror("Error", f"Invalid input: {str(e)}")

# Create GUI
root = tk.Tk()
root.title("Phone Price Predictor")
root.geometry("400x500")

# Input fields
ttk.Label(root, text="Battery Power (mAh):").pack(pady=5)
entry_battery = ttk.Entry(root)
entry_battery.pack()
entry_battery.insert(0, "3000")

ttk.Label(root, text="RAM (MB, e.g., 4096):").pack(pady=5)
entry_ram = ttk.Entry(root)
entry_ram.pack()
entry_ram.insert(0, "4096")

ttk.Label(root, text="Screen Height (pixels):").pack(pady=5)
entry_px_h = ttk.Entry(root)
entry_px_h.pack()
entry_px_h.insert(0, "1920")

ttk.Label(root, text="Screen Width (pixels):").pack(pady=5)
entry_px_w = ttk.Entry(root)
entry_px_w.pack()
entry_px_w.insert(0, "1080")

ttk.Label(root, text="Front Camera (MP):").pack(pady=5)
entry_fc = ttk.Entry(root)
entry_fc.pack()
entry_fc.insert(0, "8")

ttk.Label(root, text="Primary Camera (MP):").pack(pady=5)
entry_pc = ttk.Entry(root)
entry_pc.pack()
entry_pc.insert(0, "16")

ttk.Label(root, text="Internal Memory (GB):").pack(pady=5)
entry_memory = ttk.Entry(root)
entry_memory.pack()
entry_memory.insert(0, "64")

# Predict button
ttk.Button(root, text="Predict Price", command=predict).pack(pady=20)

root.mainloop()