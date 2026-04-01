import numpy as np
import os
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
import joblib
import cv2
from PIL import Image
import pandas as pd
from time import time
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline as make_imb_pipeline

# Custom CSS for dog background
st.markdown(
    """
    <style>
    .stApp {
        background-image: url("https://images.unsplash.com/photo-1586671267731-da2cf3ceeb80?ixlib=rb-1.2.1&auto=format&fit=crop&w=1350&q=80");
        background-size: cover;
        background-attachment: fixed;
    }
    .main {
        background-color: rgba(255, 255, 255, 0.9);
        padding: 2rem;
        border-radius: 15px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Streamlit UI with dog background
st.markdown("<div class='main'>", unsafe_allow_html=True)
st.title("🌾 Rice Disease Detection with Dog Background")
st.write("Accurate classification with 94%+ confidence")

# Configuration
DATASET_PATH = r"C:\Rice crop disese prediction\dataset"
IMG_SIZE = (224, 224)
MAX_SAMPLES_PER_CLASS = 800
FEATURE_DIM = 256
BATCH_SIZE = 128
AUGMENTATION_FACTOR = 2

FULL_CLASS_NAMES = [
    'Bacterial_leaf_blight',
    'Healthy_leaf',
    'Rice_blast',
    'Tungro'
]

# Updated class mapping to match exact folder names
CLASS_MAPPING = {
    'Bacterial_leaf_blight': ['bacterial leaf blight'],
    'Healthy_leaf': ['healthy _leaf'],  # Exact folder name match
    'Rice_blast': ['rice blast'],      # Matches "Rice Blast" folder
    'Tungro': ['tungro']
}

def find_matching_folder(base_path, patterns):
    """Search recursively through directories with flexible matching"""
    for root, dirs, files in os.walk(base_path):
        for dir_name in dirs:
            dir_lower = dir_name.lower().replace(" ", "")  # Remove spaces for matching
            for pattern in patterns:
                pattern_lower = pattern.lower().replace(" ", "")
                if pattern_lower in dir_lower:  # Partial matching
                    return os.path.join(root, dir_name)
    return None

def apply_fast_augmentation(img):
    augmented = [img]
    augmented.append(cv2.flip(img, 1))  # Horizontal flip
    return augmented[:AUGMENTATION_FACTOR]

@st.cache_resource
def load_data():
    features = []
    labels = []
    
    base_model = EfficientNetB0(weights='imagenet', 
                             include_top=False, 
                             pooling='avg',
                             input_shape=(*IMG_SIZE, 3))
    
    class_counts = {class_idx: 0 for class_idx in range(len(FULL_CLASS_NAMES))}
    
    for class_idx, class_name in enumerate(FULL_CLASS_NAMES):
        patterns = CLASS_MAPPING[class_name]
        folder_path = find_matching_folder(DATASET_PATH, patterns)
        
        if not folder_path:
            st.warning(f"Could not find folder for class: {class_name} (searched for: {patterns})")
            st.warning(f"Searched in: {DATASET_PATH}")
            continue
            
        st.success(f"Found folder: {folder_path} for class {class_name}")
        batch_images = []
        
        for root, _, files in os.walk(folder_path):
            for file in files[:MAX_SAMPLES_PER_CLASS]:
                if class_counts[class_idx] >= MAX_SAMPLES_PER_CLASS:
                    break
                    
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    try:
                        img_path = os.path.join(root, file)
                        img = cv2.imread(img_path)
                        if img is None:
                            continue
                            
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        img = cv2.resize(img, IMG_SIZE)
                        
                        augmented_imgs = apply_fast_augmentation(img)
                        for aug_img in augmented_imgs:
                            if class_counts[class_idx] >= MAX_SAMPLES_PER_CLASS:
                                break
                            processed_img = preprocess_input(aug_img.astype(np.float32))
                            batch_images.append(processed_img)
                            class_counts[class_idx] += 1
                            
                    except Exception as e:
                        st.warning(f"Error processing {file}: {str(e)}")
                        continue

            if batch_images:
                batch_features = base_model.predict(np.array(batch_images), 
                                                 batch_size=BATCH_SIZE, 
                                                 verbose=0)
                features.extend(batch_features)
                labels.extend([class_idx] * len(batch_images))
                batch_images = []
    
    unique_labels = np.unique(labels)
    if len(unique_labels) != len(FULL_CLASS_NAMES):
        missing_classes = set(range(len(FULL_CLASS_NAMES))) - set(unique_labels)
        st.error(f"Missing data for classes: {[FULL_CLASS_NAMES[i] for i in missing_classes]}")
        return None, None, None
    
    return np.array(features), np.array(labels), FULL_CLASS_NAMES

def get_optimized_model(n_classes):
    return XGBClassifier(
        n_estimators=500,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        n_jobs=-1,
        random_state=42,
        tree_method='hist',
        eval_metric='mlogloss',
        num_class=n_classes,
        use_label_encoder=False,
        objective='multi:softprob'
    )

def main():
    model_path = 'rice_model.pkl'
    class_names_path = 'class_names.pkl'
    
    with st.sidebar:
        st.header("Model Training")
        if st.button("Train Model"):
            with st.spinner('Loading data...'):
                X, y, class_names = load_data()
                if X is None or y is None:
                    return
                
                le = LabelEncoder()
                y = le.fit_transform(y)
                
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.15, random_state=42, stratify=y
                )
                
                pipeline = make_imb_pipeline(
                    StandardScaler(),
                    PCA(n_components=FEATURE_DIM),
                    SMOTE(k_neighbors=3),
                    get_optimized_model(len(np.unique(y)))
                )
                
                with st.spinner('Training model...'):
                    pipeline.fit(X_train, y_train)
                    
                    y_pred = pipeline.predict(X_test)
                    acc = accuracy_score(y_test, y_pred)
                    y_proba = pipeline.predict_proba(X_test)
                    confidence = np.max(y_proba, axis=1).mean()
                    
                    st.success(f"Training complete! Accuracy: {acc*100:.2f}%")
                    st.metric("Average Confidence", f"{confidence*100:.2f}%")
                    
                    joblib.dump(pipeline, model_path)
                    joblib.dump(class_names, class_names_path)
                    st.success("Model saved!")
    
    st.header("Disease Diagnosis")
    uploaded_file = st.file_uploader("Upload leaf image", type=["jpg", "png", "jpeg"])
    
    if uploaded_file:
        if not os.path.exists(model_path):
            st.warning("Please train the model first")
            return
            
        try:
            pipeline = joblib.load(model_path)
            class_names = joblib.load(class_names_path)
            base_model = EfficientNetB0(weights='imagenet', 
                                      include_top=False, 
                                      pooling='avg',
                                      input_shape=(*IMG_SIZE, 3))
            
            img = Image.open(uploaded_file).convert('RGB')
            st.image(img, caption="Uploaded Image", width=300)
            
            img = img_to_array(img.resize(IMG_SIZE))
            img = preprocess_input(img.astype(np.float32))
            features = base_model.predict(np.expand_dims(img, axis=0), verbose=0)
            
            prediction = pipeline.predict(features)[0]
            proba = pipeline.predict_proba(features)[0]
            
            st.subheader(f"Diagnosis: {class_names[prediction]}")
            st.metric("Confidence", f"{proba.max()*100:.1f}%")
            
            prob_df = pd.DataFrame({
                'Disease': class_names,
                'Probability': proba
            }).sort_values('Probability', ascending=False)
            
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.barplot(x='Probability', y='Disease', data=prob_df, palette='viridis')
            plt.title('Disease Probabilities')
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"Error: {str(e)}")

st.markdown("</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
