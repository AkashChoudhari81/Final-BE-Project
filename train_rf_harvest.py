import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Import your custom feature extractor
from feature_extraction import extract_combined_features

# --- Configuration ---
from config import BASE_DATASET_DIR

IMAGE_DIR = BASE_DATASET_DIR
METADATA_CSV = r"mango_metadata.csv"        
FEATURES_CSV = r"extracted_features.csv"    
CNN_MODEL_PATH = r"mango_ripeness_mobilenetv2.keras"
RF_MODEL_PATH = r"random_forest_harvest.joblib"

def build_regression_dataset():
    """
    Loops through the metadata CSV, loads each image, gets CNN predictions,
    extracts LBP/HSV features, and saves a master CSV for Random Forest training.
    """
    print("--- Step 1: Building Regression Dataset ---")
    
    # 1. Load the metadata and the trained MobileNetV2 model
    try:
        df_meta = pd.read_csv(METADATA_CSV)
    except FileNotFoundError:
        print(f"Error: Could not find {METADATA_CSV}. Please create it first!")
        return False

    print(f"Loading CNN model from {CNN_MODEL_PATH}...")
    cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
    
    master_data = []
    
    # 2. Loop through every image listed in your metadata CSV
    print(f"Processing {len(df_meta)} images. This might take a few minutes...")
    for index, row in df_meta.iterrows():
        # Construct the full path to the image
        img_path = os.path.join(IMAGE_DIR, str(row['filename']))
        
        # Load and verify image
        image = cv2.imread(img_path)
        if image is None:
            print(f"Skipping {img_path}: Could not load image.")
            continue
            
        # --- A. Get MobileNetV2 Prediction ---
        # Resize to 224x224 and expand dimensions to create a batch of 1: shape (1, 224, 224, 3)
        img_resized = cv2.resize(image, (224, 224))
        img_batch = np.expand_dims(img_resized, axis=0)
        
        # Predict. We use the raw probability array (e.g., [0.1, 0.8, 0.1]) as features 
        # instead of just the final class. It gives the RF more nuanced data!
        cnn_preds = cnn_model.predict(img_batch, verbose=0)[0] 
        
        # --- B. Get HSV and LBP Features ---
        texture_color_features = extract_combined_features(img_path)
        if texture_color_features is None:
            continue
            
        # --- C. Combine Everything ---
        # Row format: [Prob_Class0, Prob_Class1, Prob_Class2, HSV/LBP array..., Temp, Humidity, Target]
        combined_row = np.hstack([
            cnn_preds,                  # 3 values
            texture_color_features,     # 538 values
            row['temperature'],         # 1 value
            row['humidity'],            # 1 value
            row['days_to_harvest']      # Target variable
        ])
        
        master_data.append(combined_row)
        
        if (index + 1) % 50 == 0:
            print(f"Processed {index + 1} / {len(df_meta)} images...")

    # 3. Save to a new CSV
    # Create dynamic column names
    col_names = ['prob_unripe', 'prob_partially_ripe', 'prob_ripe']
    col_names += [f'texture_color_f{i}' for i in range(len(texture_color_features))]
    col_names += ['temperature', 'humidity', 'days_to_harvest']
    
    df_master = pd.DataFrame(master_data, columns=col_names)
    df_master.to_csv(FEATURES_CSV, index=False)
    print(f"Dataset successfully saved to {FEATURES_CSV} with shape {df_master.shape}\n")
    return True

def train_random_forest():
    """
    Loads the newly created features CSV, trains a Random Forest Regressor,
    evaluates its performance, and saves the model to disk.
    """
    print("--- Step 2: Training Random Forest Regressor ---")
    
    # 1. Load the dataset
    df = pd.read_csv(FEATURES_CSV)
    
    # Separate Features (X) and Target (y)
    X = df.drop(columns=['days_to_harvest'])
    y = df['days_to_harvest']
    
    # Split into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 2. Initialize and train the Random Forest
    print("Training the Random Forest model...")
    rf_model = RandomForestRegressor(
        n_estimators=100,      # Number of trees in the forest
        max_depth=None,        # Let trees grow until pure (can be tuned later)
        random_state=42,
        n_jobs=-1              # Use all available CPU cores to speed up training
    )
    rf_model.fit(X_train, y_train)
    
    # 3. Evaluate the model
    y_pred = rf_model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\n--- Model Evaluation ---")
    print(f"Mean Absolute Error (MAE): {mae:.2f} days")
    print(f"Mean Squared Error (MSE):  {mse:.2f}")
    print(f"R-squared (R2 Score):      {r2:.2f}")
    print(f"Interpretation: On average, the model's harvest prediction is off by {mae:.2f} days.")
    
    # 4. Save the model
    joblib.dump(rf_model, RF_MODEL_PATH)
    print(f"\nRandom Forest successfully saved to {RF_MODEL_PATH}")

def main():
    # Step 1: Extract features and build CSV (Only run this if the CSV doesn't exist yet)
    if not os.path.exists(FEATURES_CSV):
        success = build_regression_dataset()
        if not success:
            return
    else:
        print(f"Found existing {FEATURES_CSV}. Skipping dataset generation.")

    # Step 2: Train the model
    train_random_forest()

if __name__ == "__main__":
    main()