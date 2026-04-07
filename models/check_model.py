from tensorflow.keras.models import load_model

try:
    model = load_model("model.h5")
    print("File is valid ✅")
except Exception as e:
    print("Error ❌:", e)