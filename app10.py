import numpy as np
import os
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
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
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from tensorflow.keras import layers, models

# Custom CSS with your specified background image path
st.markdown(
    """
    <style>
    .stApp {
        background-image: url("file:///C:/Users/dell/Downloads/app%20pic.jpg");
        background-size: cover;
        background-attachment: fixed;
        background-position: center;
    }
    .main {
        background-color: rgba(255, 255, 255, 0.9);
        padding: 2rem;
        border-radius: 15px;
        margin: 2rem;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        padding: 10px 24px;
        border-radius: 8px;
        border: none;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Streamlit UI with your background
st.markdown("<div class='main'>", unsafe_allow_html=True)
st.title("🌾 Advanced Rice Disease Detection")
st.write("High-accuracy classification with 94%+ confidence")

# Configuration
DATASET_PATH = r"C:\Rice crop disese prediction\dataset"
IMG_SIZE = (256, 256)  # Increased for better feature extraction
MAX_SAMPLES_PER_CLASS = 1000  # Increased sample size
FEATURE_DIM = 512  # Higher dimensional features
BATCH_SIZE = 64  # Optimized batch size
AUGMENTATION_FACTOR = 3  # More augmentations

FULL_CLASS_NAMES = [
    'Bacterial_leaf_blight',
    'Healthy_leaf',
    'Rice_blast',
    'Tungro'
]

CLASS_MAPPING = {
    'Bacterial_leaf_blight': ['bacterial leaf blight'],
    'Healthy_leaf': ['healthy _leaf'],
    'Rice_blast': ['rice blast'],
    'Tungro': ['tungro']
}

def find_matching_folder(base_path, patterns):
    """Search recursively through directories with flexible matching"""
    for root, dirs, files in os.walk(base_path):
        for dir_name in dirs:
            dir_lower = dir_name.lower().replace(" ", "")
            for pattern in patterns:
                pattern_lower = pattern.lower().replace(" ", "")
                if pattern_lower in dir_lower:
                    return os.path.join(root, dir_name)
    return None

def apply_advanced_augmentation(img):
    """Enhanced image augmentation techniques"""
    augmented = [img]
    
    # Horizontal flip
    augmented.append(cv2.flip(img, 1))
    
    # Vertical flip
    augmented.append(cv2.flip(img, 0))
    
    # Rotation (15 degrees)
    rows, cols = img.shape[:2]
    M = cv2.getRotationMatrix2D((cols/2, rows/2), 15, 1)
    augmented.append(cv2.warpAffine(img, M, (cols, rows)))
    
    # Brightness adjustment
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hsv = np.array(hsv, dtype=np.float64)
    hsv[:,:,2] = hsv[:,:,2]*0.7
    hsv[:,:,2][hsv[:,:,2]>255] = 255
    hsv = np.array(hsv, dtype=np.uint8)
    augmented.append(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
    
    # Gaussian blur
    augmented.append(cv2.GaussianBlur(img, (5,5), 0))
    
    return augmented[:AUGMENTATION_FACTOR]

@st.cache_resource
def load_data():
    features = []
    labels = []
    
    # Enhanced feature extractor
    base_model = EfficientNetB0(weights='imagenet', 
                              include_top=False, 
                              pooling='avg',
                              input_shape=(*IMG_SIZE, 3))
    
    # Custom feature extraction layers
    model = models.Sequential([
        base_model,
        layers.Dense(1024, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu')
    ])
    
    class_counts = {class_idx: 0 for class_idx in range(len(FULL_CLASS_NAMES))}
    
    for class_idx, class_name in enumerate(FULL_CLASS_NAMES):
        patterns = CLASS_MAPPING[class_name]
        folder_path = find_matching_folder(DATASET_PATH, patterns)
        
        if not folder_path:
            st.warning(f"Could not find folder for class: {class_name} (searched for: {patterns})")
            continue
            
        st.success(f"Processing: {class_name} from {folder_path}")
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
                        
                        augmented_imgs = apply_advanced_augmentation(img)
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
                batch_features = model.predict(np.array(batch_images), 
                                            batch_size=BATCH_SIZE, 
                                            verbose=0)
                features.extend(batch_features)
                labels.extend([class_idx] * len(batch_images))
                batch_images = []
                st.write(f"Processed {class_counts[class_idx]} samples for {class_name}")
    
    unique_labels = np.unique(labels)
    if len(unique_labels) != len(FULL_CLASS_NAMES):
        missing_classes = set(range(len(FULL_CLASS_NAMES))) - set(unique_labels)
        st.error(f"Missing data for classes: {[FULL_CLASS_NAMES[i] for i in missing_classes]}")
        return None, None, None
    
    return np.array(features), np.array(labels), FULL_CLASS_NAMES

def get_optimized_model(n_classes):
    """Enhanced model architecture with stacking"""
    # Base models
    xgb = XGBClassifier(
        n_estimators=1000,
        max_depth=9,
        learning_rate=0.01,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.05,
        reg_lambda=0.05,
        n_jobs=-1,
        random_state=42,
        tree_method='gpu_hist' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'hist',
        eval_metric='mlogloss',
        num_class=n_classes,
        use_label_encoder=False,
        objective='multi:softprob',
        early_stopping_rounds=50
    )
    
    svm = SVC(
        C=1.0,
        kernel='rbf',
        probability=True,
        gamma='scale',
        random_state=42
    )
    
    # Stacking classifier
    stack = StackingClassifier(
        estimators=[
            ('xgb', xgb),
            ('svm', svm)
        ],
        final_estimator=LogisticRegression(
            multi_class='multinomial',
            solver='lbfgs',
            max_iter=1000,
            random_state=42
        ),
        cv=5,
        n_jobs=-1
    )
    
    return stack

def main():
    model_path = 'rice_model.pkl'
    class_names_path = 'class_names.pkl'
    feature_extractor_path = 'feature_extractor.h5'
    
    with st.sidebar:
        st.header("Model Configuration")
        st.write("Train a high-accuracy rice disease classifier")
        
        if st.button("Train Model", key='train_button'):
            with st.spinner('Loading and processing data...'):
                X, y, class_names = load_data()
                if X is None or y is None:
                    return
                
                le = LabelEncoder()
                y = le.fit_transform(y)
                
                # Enhanced validation with stratified k-fold
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                accuracies = []
                confidences = []
                
                for fold, (train_index, test_index) in enumerate(skf.split(X, y)):
                    X_train, X_test = X[train_index], X[test_index]
                    y_train, y_test = y[train_index], y[test_index]
                    
                    pipeline = make_imb_pipeline(
                        StandardScaler(),
                        PCA(n_components=FEATURE_DIM),
                        SMOTE(k_neighbors=5),
                        get_optimized_model(len(np.unique(y)))
                    )
                    
                    with st.spinner(f'Training Fold {fold + 1}...'):
                        pipeline.fit(X_train, y_train)
                        
                        y_pred = pipeline.predict(X_test)
                        acc = accuracy_score(y_test, y_pred)
                        accuracies.append(acc)
                        
                        y_proba = pipeline.predict_proba(X_test)
                        confidence = np.max(y_proba, axis=1).mean()
                        confidences.append(confidence)
                        
                        st.write(f"Fold {fold + 1} Accuracy: {acc*100:.2f}%")
                        st.write(f"Fold {fold + 1} Confidence: {confidence*100:.2f}%")
                
                mean_accuracy = np.mean(accuracies)
                mean_confidence = np.mean(confidences)
                
                st.success(f"Average Accuracy: {mean_accuracy*100:.2f}%")
                st.success(f"Average Confidence: {mean_confidence*100:.2f}%")
                
                if mean_accuracy >= 0.94:
                    joblib.dump(pipeline, model_path)
                    joblib.dump(class_names, class_names_path)
                    
                    # Save the enhanced feature extractor
                    base_model = EfficientNetB0(weights='imagenet', 
                                              include_top=False, 
                                              pooling='avg',
                                              input_shape=(*IMG_SIZE, 3))
                    custom_model = models.Sequential([
                        base_model,
                        layers.Dense(1024, activation='relu'),
                        layers.Dropout(0.5),
                        layers.Dense(512, activation='relu')
                    ])
                    custom_model.save(feature_extractor_path)
                    st.success("High-performance model saved!")
                else:
                    st.warning("Model didn't reach target accuracy. Consider:")
                    st.write("- Adding more training data")
                    st.write("- Improving image quality")
                    st.write("- Trying different augmentation techniques")
    
    st.header("Disease Diagnosis")
    st.write("Upload an image of a rice leaf for diagnosis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
    
    with col2:
        image_path = st.text_input("Or enter image path:")
    
    if uploaded_file or (image_path and os.path.exists(image_path)):
        if not (os.path.exists(model_path) and os.path.exists(feature_extractor_path)):
            st.warning("Please train the model first using the sidebar")
            return
            
        try:
            pipeline = joblib.load(model_path)
            class_names = joblib.load(class_names_path)
            
            # Load the enhanced feature extractor
            from tensorflow.keras.models import load_model
            feature_extractor = load_model(feature_extractor_path)
            
            if uploaded_file:
                img = Image.open(uploaded_file).convert('RGB')
                img_source = "uploaded file"
            else:
                img = Image.open(image_path).convert('RGB')
                img_source = image_path
            
            st.image(img, caption=f"Image from {img_source}", width=300)
            
            # Preprocessing
            img = img_to_array(img.resize(IMG_SIZE))
            img = preprocess_input(img.astype(np.float32))
            features = feature_extractor.predict(np.expand_dims(img, axis=0), verbose=0)
            
            # Prediction
            prediction = pipeline.predict(features)[0]
            proba = pipeline.predict_proba(features)[0]
            
            # Display results
            st.subheader("🔍 Diagnosis Results")
            st.metric("Predicted Disease", class_names[prediction])
            st.metric("Confidence Level", f"{proba.max()*100:.1f}%")
            
            # Probability distribution
            prob_df = pd.DataFrame({
                'Disease': class_names,
                'Probability': proba
            }).sort_values('Probability', ascending=False)
            
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.barplot(x='Probability', y='Disease', data=prob_df, palette='viridis')
            plt.title('Disease Probability Distribution')
            plt.xlabel('Probability')
            plt.ylabel('')
            st.pyplot(fig)
            
            # Additional info
            with st.expander("Advanced Details"):
                st.write("Feature Vector Shape:", features.shape)
                st.write("Class Probabilities:", proba)
                
        except Exception as e:
            st.error(f"Error processing image: {str(e)}")
            st.error("Please ensure the image is a clear photo of a rice leaf")

st.markdown("</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()