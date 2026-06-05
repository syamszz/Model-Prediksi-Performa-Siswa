import subprocess
import time
import os

# Start Streamlit app in background
print("Memulai Streamlit...")
streamlit_process = subprocess.Popen(
    ["python", "-m", "streamlit", "run", "app.py", "--server.port", "8501"],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE
)

time.sleep(3) # Wait for streamlit to initialize

# Start ngrok
print("Memulai ngrok...")
ngrok_process = subprocess.Popen(
    ["ngrok", "http", "8501"],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE
)

time.sleep(2) # Wait for ngrok to initialize

import requests
try:
    response = requests.get("http://localhost:4040/api/tunnels")
    tunnels = response.json()["tunnels"]
    public_url = tunnels[0]["public_url"]
    print("\n" + "="*50)
    print("DEPLOYMENT BERHASIL!")
    print("="*50)
    print(f"\nAplikasi dapat diakses melalui URL publik berikut:\n\n{public_url}\n")
    print("Tekan Ctrl+C untuk menghentikan server.")
    
    # Keep the script running
    streamlit_process.wait()
except Exception as e:
    print(f"\nGagal mendapatkan URL ngrok. Pastikan ngrok sudah terinstall. Error: {e}")
    streamlit_process.terminate()
    ngrok_process.terminate()
