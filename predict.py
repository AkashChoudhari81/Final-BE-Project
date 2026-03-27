import os
import cv2
import numpy as np
import tensorflow as tf
import joblib

# Import your custom feature extractor
from feature_extraction import extract_combined_features

# --- Configuration & Inputs ---
# Use the exact absolute path to your test image here
TEST_IMAGE_PATH = r"D:\RipenX\mango_dataset\test3.jpeg" 

ENVIRONMENT_TEMP = 35   
ENVIRONMENT_HUMIDITY = 50

# Model Paths
CNN_MODEL_PATH = "mango_ripeness_mobilenetv2.keras"
RF_MODEL_PATH = "random_forest_harvest.joblib"

# Define the class mapping (Alphabetical based on folder names)
CLASS_NAMES = {
    0: "Partially Ripe",
    1: "Ripe",
    2: "Unripe"
}

def predict_mango_system(image_path, temp, humidity):
    """
    Simulates the final user pipeline: Classifies the mango, extracts features, 
    and predicts the remaining days until harvest.
    """
    print("="*50)
    print(" 🥭 MANGO RIPENESS & HARVEST PREDICTOR")
    print("="*50)

    # --- Step 0: Load Models ---
    print("\n[1/4] Loading trained models...")
    if not os.path.exists(CNN_MODEL_PATH) or not os.path.exists(RF_MODEL_PATH):
        print("❌ Error: Could not find model files. Make sure Phases 3 & 4 are complete.")
        return

    # Suppress TensorFlow logging clutter for a cleaner console output
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
    cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
    rf_model = joblib.load(RF_MODEL_PATH)

    # --- Step 1: Load and Preprocess Image ---
    print(f"[2/4] Reading image from: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print("❌ Error: Could not load the image. Please check the TEST_IMAGE_PATH.")
        return
        
    # 🌟 THE FIX: Convert OpenCV's BGR format to TensorFlow's RGB format
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
    # Resize the RGB image to the shape MobileNetV2 expects (224x224)
    img_resized = cv2.resize(image_rgb, (224, 224))
    # Expand dimensions from (224, 224, 3) to (1, 224, 224, 3) to simulate a batch
    img_batch = np.expand_dims(img_resized, axis=0)

    # --- Step A: Ripeness Classification (MobileNetV2) ---
    print("[3/4] Running MobileNetV2 Classification...")
    # Get the raw probability array (e.g., [0.1, 0.8, 0.1])
    cnn_preds = cnn_model.predict(img_batch, verbose=0)[0] 
    
    # Find the index of the highest probability
    predicted_class_idx = np.argmax(cnn_preds)
    predicted_class_name = CLASS_NAMES.get(predicted_class_idx, "Unknown")
    confidence = cnn_preds[predicted_class_idx] * 100
    
    print(f"      ➔ Result: This mango is {predicted_class_name} ({confidence:.1f}% confidence).")

    # --- Step B: Feature Extraction (HSV & LBP) ---
    print("[4/4] Extracting texture and color features...")
    # Notice we pass the image_path here, so the feature extractor loads its own BGR version
    texture_color_features = extract_combined_features(image_path)
    
    if texture_color_features is None:
        print("❌ Error: Failed to extract features.")
        return

    # --- Step C: Harvest Time Estimation (Random Forest) ---
    # We combine the exact same way we did in Phase 4 during training:
    # [Prob0, Prob1, Prob2, Texture/Color array..., Temp, Humidity]
    final_features = np.hstack([
        cnn_preds,
        texture_color_features,
        temp,
        humidity
    ])

    # Scikit-learn expects a 2D array for prediction: shape (1, n_features)
    final_features_2d = final_features.reshape(1, -1)

    # Get the prediction from the Random Forest
    estimated_days = rf_model.predict(final_features_2d)[0]
    
    # Round to the nearest whole day
    final_days = int(round(estimated_days))

    print("\n" + "="*50)
    print(" 🎉 FINAL PREDICTION REPORT")
    print("="*50)
    print(f" Status:             {predicted_class_name}")
    print(f" Current Temp:       {temp}°C")
    print(f" Current Humidity:   {humidity}%")
    if final_days <= 0:
        print(" Harvest Estimate:   Ready to harvest TODAY! 🧺")
    else:
        print(f" Harvest Estimate:   {final_days} days until ready. ⏳")
    print("="*50 + "\n")

if __name__ == "__main__":
    predict_mango_system(TEST_IMAGE_PATH, ENVIRONMENT_TEMP, ENVIRONMENT_HUMIDITY)