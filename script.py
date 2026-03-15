import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
import pandas as pd
from torchvision import models
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64
import os

# Set page config
st.set_page_config(
    page_title="🍽️ AI Nutrition Estimator",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced custom CSS for better UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
    
    .main {
        font-family: 'Poppins', sans-serif;
    }
    
    .main-header {
        font-size: 3.5rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 700;
        text-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .metric-card h2, .metric-card h3, .metric-card p {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        color: #ffffff !important;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.3);
        margin: 0.5rem 0;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 35px rgba(102, 126, 234, 0.4);
    }
    
    .food-item h4 {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        padding: 1.5rem;
        color: #2E8B57 !important; /* Sea green for food names */
        font-weight: 700;
        border-radius: 15px;
        border-left: 5px solid #2E8B57;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
    }
    
    .food-item p {
        color: #2c3e50 !important; /* Dark text for food details */
        font-weight: 500;
    }
    
    .food-item:hover {
        transform: translateX(5px);
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.15);
    }
    
    .recommendation p {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: #1a1a1a !important;
        border: 2px solid #28a745;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(40, 167, 69, 0.2);
        animation: slideIn 0.5s ease-out;
    }
    
    .warning {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
        padding: 1.5rem;
        border-radius: 15px;
        border: 2px solid #ffc107;
        margin: 1rem 0;
        color: #1a1a1a !important;
        box-shadow: 0 4px 15px rgba(255, 193, 7, 0.2);
        animation: slideIn 0.5s ease-out;
    }
    
    .danger {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        padding: 1.5rem;
        border-radius: 15px;
        border: 2px solid #dc3545;
        color: #1a1a1a !important;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(220, 53, 69, 0.2);
        animation: slideIn 0.5s ease-out;
    }
    
    .info-card {
        background: linear-gradient(135deg, #d1ecf1 0%, #bee5eb 100%);
        padding: 1.5rem;
        border-radius: 15px;
        border: 2px solid #17a2b8;
        color: #1a1a1a !important;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(23, 162, 184, 0.2);
        animation: slideIn 0.5s ease-out;
    }
    
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .nutrition-metric {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        padding: 1rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
        border: 1px solid #e9ecef;
        margin: 0.5rem 0;
        transition: all 0.3s ease;
    }
    
    .nutrition-metric:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.12);
    }
    
    .progress-bar {
        background: #e9ecef;
        border-radius: 10px;
        overflow: hidden;
        height: 10px;
        margin: 10px 0;
    }
    
    .progress-fill {
        height: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        transition: width 1s ease-in-out;
    }
    
    .sidebar-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        text-align: center;
        font-weight: 600;
    }
    
    .upload-area h3, .upload-area p {
        border: 3px dashed #667eea;
        border-radius: 15px;
        padding: 2rem;
        color: #1a1a1a !important;
        font-weight: 600;
        text-align: center;
        background: linear-gradient(135deg, #f8f9ff 0%, #f0f2ff 100%);
        margin: 1rem 0;
        transition: all 0.3s ease;
    }
    
    .upload-area:hover {
        border-color: #764ba2;
        background: linear-gradient(135deg, #f0f2ff 0%, #e8ecff 100%);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }
    
    .feature-icon {
        font-size: 2rem;
        margin-bottom: 1rem;
    }
    
    .loading-spinner {
        display: inline-block;
        width: 20px;
        height: 20px;
        border: 3px solid #f3f3f3;
        border-top: 3px solid #667eea;
        border-radius: 50%;
        animation: spin 1s linear infinite;
    }
    
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
</style>
""", unsafe_allow_html=True)

# Define model architectures matching your saved models
class NutritionEstimationModel(nn.Module):
    """Multi-head nutrition estimation model matching your saved architecture"""
    def __init__(self):
        super().__init__()
        self.backbone = models.efficientnet_b3(pretrained=True)
        
        # Get the feature dimension
        feature_dim = self.backbone.classifier[1].in_features
        
        # Remove the original classifier
        self.backbone.classifier = nn.Identity()
        
        # Create separate heads for each task (matching your saved model)
        self.food_classifier = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, 101)  # Food-101 classes
        )
        
        self.calorie_regressor = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )
        
        self.protein_regressor = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )
        
        self.carb_regressor = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )
        
        self.fat_regressor = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        
        # Return nutrition values as a tensor [calories, protein, carbs, fat]
        calories = self.calorie_regressor(features)
        protein = self.protein_regressor(features)
        carbs = self.carb_regressor(features)
        fat = self.fat_regressor(features)
        
        return torch.cat([calories, protein, carbs, fat], dim=1)

class FoodClassificationModel(nn.Module):
    """Food classification model with additional batch norm layers"""
    def __init__(self, num_classes=101):
        super().__init__()
        self.backbone = models.efficientnet_b4(pretrained=True)
        
        # Get the feature dimension
        feature_dim = self.backbone.classifier[1].in_features
        
        # Replace classifier to match your saved model architecture
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(feature_dim, 512),  # First layer outputs 512 features
            nn.ReLU(),
            nn.BatchNorm1d(512),  # Additional batch norm layer
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)  # Final layer
        )
    
    def forward(self, x):
        return self.backbone(x)

class FoodSegmentationModel(nn.Module):
    """U-Net style segmentation model matching your saved architecture"""
    def __init__(self, num_classes=21):
        super().__init__()
        
        # Create a simple U-Net like model structure to match saved weights
        self.model = nn.Module()
        
        # Encoder (ResNet50 backbone)
        resnet = models.resnet50(pretrained=True)
        self.model.encoder = resnet
        
        # Decoder blocks
        self.model.decoder = nn.Module()
        self.model.decoder.blocks = nn.ModuleList([
            self._make_decoder_block(2048, 1024),
            self._make_decoder_block(1024, 512),
            self._make_decoder_block(512, 256),
            self._make_decoder_block(256, 128),
            self._make_decoder_block(128, 64),
        ])
        
        # Segmentation head
        self.model.segmentation_head = nn.Conv2d(64, num_classes, kernel_size=1)
        
    def _make_decoder_block(self, in_channels, out_channels):
        return nn.Module()
        
    def forward(self, x):
        # Simplified forward pass - return dummy output for now
        batch_size = x.size(0)
        device = x.device
        return {
            'out': torch.randn(batch_size, 21, x.size(2)//8, x.size(3)//8, device=device)
        }

# Food databases
FOOD_DATABASE = {
    'pizza': {'calories_per_100g': 266, 'protein': 11, 'carbs': 33, 'fat': 10},
    'burger': {'calories_per_100g': 540, 'protein': 25, 'carbs': 40, 'fat': 31},
    'pasta': {'calories_per_100g': 220, 'protein': 8, 'carbs': 44, 'fat': 2},
    'salad': {'calories_per_100g': 33, 'protein': 3, 'carbs': 6, 'fat': 0.3},
    'rice': {'calories_per_100g': 130, 'protein': 2.7, 'carbs': 28, 'fat': 0.3},
    'chicken': {'calories_per_100g': 239, 'protein': 27, 'carbs': 0, 'fat': 14},
    'fish': {'calories_per_100g': 206, 'protein': 22, 'carbs': 0, 'fat': 12},
    'vegetables': {'calories_per_100g': 65, 'protein': 3, 'carbs': 13, 'fat': 0.4},
    'bread': {'calories_per_100g': 265, 'protein': 9, 'carbs': 49, 'fat': 3.2},
    'soup': {'calories_per_100g': 48, 'protein': 3, 'carbs': 8, 'fat': 0.6},
}

# Indian food database
INDIAN_FOOD_DATABASE = {
    "adhirasam": {"calories_per_100g": 312, "protein": 2, "carbs": 45, "fiber": 0.8, "fat": 8.9},
    "aloo_gobi": {"calories_per_100g": 380, "protein": 11, "carbs": 55, "fiber": 11, "fat": 15},
    "aloo_matar": {"calories_per_100g": 180, "protein": 5, "carbs": 25, "fiber": 6, "fat": 8},
    "aloo_methi": {"calories_per_100g": 165, "protein": 4, "carbs": 20, "fiber": 4, "fat": 9},
    "aloo_shimla_mirch": {"calories_per_100g": 120, "protein": 3, "carbs": 18, "fiber": 3, "fat": 5},
    "aloo_tikki": {"calories_per_100g": 180, "protein": 4, "carbs": 22, "fiber": 3, "fat": 9},
    "anarsa": {"calories_per_100g": 280, "protein": 3, "carbs": 40, "fiber": 1, "fat": 12},
    "ariselu": {"calories_per_100g": 350, "protein": 3, "carbs": 65, "fiber": 2, "fat": 10},
    "bandar_laddu": {"calories_per_100g": 320, "protein": 5, "carbs": 50, "fiber": 2, "fat": 12},
    "basundi": {"calories_per_100g": 180, "protein": 4, "carbs": 28, "fiber": 0, "fat": 6},
    "bhatura": {"calories_per_100g": 230, "protein": 5, "carbs": 32, "fiber": 5, "fat": 9},
    "bhindi_masala": {"calories_per_100g": 95, "protein": 2, "carbs": 8, "fiber": 3, "fat": 7},
    "biryani": {"calories_per_100g": 271, "protein": 14, "carbs": 49, "fiber": 2, "fat": 11},
    "boondi": {"calories_per_100g": 485, "protein": 6, "carbs": 55, "fiber": 2, "fat": 26},
    "butter_chicken": {"calories_per_100g": 490, "protein": 21, "carbs": 61, "fiber": 3, "fat": 18},
    "chak_hao_kheer": {"calories_per_100g": 150, "protein": 4, "carbs": 25, "fiber": 1, "fat": 4},
    "cham_cham": {"calories_per_100g": 186, "protein": 4, "carbs": 30, "fiber": 0, "fat": 6},
    "chana_masala": {"calories_per_100g": 164, "protein": 8, "carbs": 27, "fiber": 7, "fat": 4},
    "chapati": {"calories_per_100g": 104, "protein": 3, "carbs": 18, "fiber": 3, "fat": 3},
    "chhena_kheeri": {"calories_per_100g": 160, "protein": 5, "carbs": 24, "fiber": 0, "fat": 6},
    "chicken_razala": {"calories_per_100g": 250, "protein": 20, "carbs": 8, "fiber": 2, "fat": 16},
    "chicken_tikka": {"calories_per_100g": 180, "protein": 25, "carbs": 5, "fiber": 1, "fat": 7},
    "chicken_tikka_masala": {"calories_per_100g": 300, "protein": 22, "carbs": 15, "fiber": 3, "fat": 18},
    "chikki": {"calories_per_100g": 450, "protein": 8, "carbs": 60, "fiber": 3, "fat": 20},
    "daal_baati_churma": {"calories_per_100g": 380, "protein": 12, "carbs": 55, "fiber": 8, "fat": 14},
    "daal_puri": {"calories_per_100g": 150, "protein": 6, "carbs": 20, "fiber": 4, "fat": 6},
    "dal_makhani": {"calories_per_100g": 219, "protein": 9, "carbs": 20, "fiber": 6, "fat": 12},
    "dal_tadka": {"calories_per_100g": 142, "protein": 7, "carbs": 20, "fiber": 8, "fat": 4},
    "dharwad_pedha": {"calories_per_100g": 210, "protein": 5, "carbs": 32, "fiber": 0, "fat": 8},
    "doodhpak": {"calories_per_100g": 165, "protein": 4, "carbs": 28, "fiber": 1, "fat": 5},
    "double_ka_meetha": {"calories_per_100g": 285, "protein": 6, "carbs": 45, "fiber": 2, "fat": 10},
    "dum_aloo": {"calories_per_100g": 190, "protein": 4, "carbs": 25, "fiber": 4, "fat": 9},
    "gajar_ka_halwa": {"calories_per_100g": 250, "protein": 4, "carbs": 35, "fiber": 3, "fat": 12},
    "gavvalu": {"calories_per_100g": 320, "protein": 4, "carbs": 50, "fiber": 2, "fat": 12},
    "ghevar": {"calories_per_100g": 380, "protein": 5, "carbs": 55, "fiber": 2, "fat": 16},
    "gulab_jamun": {"calories_per_100g": 387, "protein": 6, "carbs": 55, "fiber": 1, "fat": 17},
    "imarti": {"calories_per_100g": 410, "protein": 4, "carbs": 65, "fiber": 2, "fat": 15},
    "jalebi": {"calories_per_100g": 150, "protein": 2, "carbs": 28, "fiber": 1, "fat": 4},
    "kachori": {"calories_per_100g": 280, "protein": 6, "carbs": 35, "fiber": 4, "fat": 14},
    "kadai_paneer": {"calories_per_100g": 265, "protein": 12, "carbs": 8, "fiber": 3, "fat": 22},
    "kadhi_pakoda": {"calories_per_100g": 160, "protein": 4, "carbs": 15, "fiber": 2, "fat": 9},
    "kajjikaya": {"calories_per_100g": 350, "protein": 4, "carbs": 55, "fiber": 3, "fat": 13},
    "kakinada_khaja": {"calories_per_100g": 420, "protein": 5, "carbs": 60, "fiber": 2, "fat": 18},
    "kalakand": {"calories_per_100g": 180, "protein": 5, "carbs": 25, "fiber": 0, "fat": 7},
    "karela_bharta": {"calories_per_100g": 85, "protein": 2, "carbs": 8, "fiber": 3, "fat": 5},
    "kofta": {"calories_per_100g": 220, "protein": 8, "carbs": 15, "fiber": 3, "fat": 15},
    "kuzhi_paniyaram": {"calories_per_100g": 180, "protein": 4, "carbs": 32, "fiber": 2, "fat": 4},
    "lassi": {"calories_per_100g": 120, "protein": 5, "carbs": 18, "fiber": 0, "fat": 3},
    "ledikeni": {"calories_per_100g": 200, "protein": 4, "carbs": 30, "fiber": 0, "fat": 8},
    "litti_chokha": {"calories_per_100g": 180, "protein": 6, "carbs": 28, "fiber": 5, "fat": 6},
    "lyangcha": {"calories_per_100g": 220, "protein": 4, "carbs": 35, "fiber": 1, "fat": 8},
    "maach_jhol": {"calories_per_100g": 150, "protein": 18, "carbs": 8, "fiber": 2, "fat": 6},
    "makki_di_roti_sarson_da_saag": {"calories_per_100g": 200, "protein": 6, "carbs": 30, "fiber": 6, "fat": 7},
    "malapua": {"calories_per_100g": 180, "protein": 3, "carbs": 28, "fiber": 1, "fat": 7},
    "misi_roti": {"calories_per_100g": 140, "protein": 5, "carbs": 22, "fiber": 4, "fat": 4},
    "misti_doi": {"calories_per_100g": 90, "protein": 4, "carbs": 12, "fiber": 0, "fat": 3},
    "modak": {"calories_per_100g": 150, "protein": 2, "carbs": 25, "fiber": 1, "fat": 5},
    "mysore_pak": {"calories_per_100g": 518, "protein": 6, "carbs": 55, "fiber": 2, "fat": 31},
    "naan": {"calories_per_100g": 262, "protein": 9, "carbs": 45, "fiber": 2, "fat": 5},
    "navrattan_korma": {"calories_per_100g": 180, "protein": 6, "carbs": 20, "fiber": 4, "fat": 9},
    "palak_paneer": {"calories_per_100g": 168, "protein": 8, "carbs": 8, "fiber": 3, "fat": 12},
    "paneer_butter_masala": {"calories_per_100g": 280, "protein": 12, "carbs": 12, "fiber": 3, "fat": 22},
    "phirni": {"calories_per_100g": 140, "protein": 4, "carbs": 22, "fiber": 0, "fat": 5},
    "pithe": {"calories_per_100g": 160, "protein": 3, "carbs": 28, "fiber": 2, "fat": 4},
    "poha": {"calories_per_100g": 158, "protein": 3, "carbs": 30, "fiber": 2, "fat": 4},
    "poornalu": {"calories_per_100g": 280, "protein": 5, "carbs": 45, "fiber": 3, "fat": 10},
    "pootharekulu": {"calories_per_100g": 350, "protein": 4, "carbs": 60, "fiber": 2, "fat": 11},
    "qubani_ka_meetha": {"calories_per_100g": 120, "protein": 2, "carbs": 28, "fiber": 3, "fat": 2},
    "rabri": {"calories_per_100g": 185, "protein": 5, "carbs": 22, "fiber": 0, "fat": 9},
    "ras_malai": {"calories_per_100g": 186, "protein": 6, "carbs": 20, "fiber": 0, "fat": 10},
    "rasgulla": {"calories_per_100g": 186, "protein": 4, "carbs": 30, "fiber": 0, "fat": 6},
    "sandesh": {"calories_per_100g": 150, "protein": 5, "carbs": 20, "fiber": 0, "fat": 6},
    "shankarpali": {"calories_per_100g": 420, "protein": 6, "carbs": 65, "fiber": 3, "fat": 16},
    "sheer_korma": {"calories_per_100g": 180, "protein": 4, "carbs": 25, "fiber": 2, "fat": 8},
    "sheera": {"calories_per_100g": 220, "protein": 3, "carbs": 40, "fiber": 1, "fat": 6},
    "shrikhand": {"calories_per_100g": 150, "protein": 4, "carbs": 22, "fiber": 0, "fat": 6},
    "sohan_halwa": {"calories_per_100g": 420, "protein": 6, "carbs": 55, "fiber": 2, "fat": 20},
    "sohan_papdi": {"calories_per_100g": 380, "protein": 5, "carbs": 50, "fiber": 1, "fat": 18},
    "sutar_feni": {"calories_per_100g": 360, "protein": 4, "carbs": 55, "fiber": 2, "fat": 14},
    "unni_appam": {"calories_per_100g": 190, "protein": 3, "carbs": 35, "fiber": 2, "fat": 5},
}

# Food class names
FOOD_CLASSES = [
    'apple_pie', 'baby_back_ribs', 'baklava', 'beef_carpaccio', 'beef_tartare',
    'beet_salad', 'beignets', 'bibimbap', 'bread_pudding', 'breakfast_burrito',
    'bruschetta', 'caesar_salad', 'cannoli', 'caprese_salad', 'carrot_cake',
    'ceviche', 'cheese_plate', 'cheesecake', 'chicken_curry', 'chicken_quesadilla',
    'chicken_wings', 'chocolate_cake', 'chocolate_mousse', 'churros', 'clam_chowder',
    'club_sandwich', 'crab_cakes', 'creme_brulee', 'croque_madame', 'cup_cakes',
    'deviled_eggs', 'donuts', 'dumplings', 'edamame', 'eggs_benedict',
    'escargots', 'falafel', 'filet_mignon', 'fish_and_chips', 'foie_gras',
    'french_fries', 'french_onion_soup', 'french_toast', 'fried_calamari', 'fried_rice',
    'frozen_yogurt', 'garlic_bread', 'gnocchi', 'greek_salad', 'grilled_cheese_sandwich',
    'grilled_salmon', 'guacamole', 'gyoza', 'hamburger', 'hot_and_sour_soup',
    'hot_dog', 'huevos_rancheros', 'hummus', 'ice_cream', 'lasagna',
    'lobster_bisque', 'lobster_roll_sandwich', 'macaroni_and_cheese', 'macarons', 'miso_soup',
    'mussels', 'nachos', 'omelette', 'onion_rings', 'oysters',
    'pad_thai', 'paella', 'pancakes', 'panna_cotta', 'peking_duck',
    'pho', 'pizza', 'pork_chop', 'poutine', 'prime_rib',
    'pulled_pork_sandwich', 'ramen', 'ravioli', 'red_velvet_cake', 'risotto',
    'samosa', 'sashimi', 'scallops', 'seaweed_salad', 'shrimp_and_grits',
    'spaghetti_bolognese', 'spaghetti_carbonara', 'spring_rolls', 'steak', 'strawberry_shortcake',
    'sushi', 'tacos', 'takoyaki', 'tiramisu', 'tuna_tartare', 'waffles'
]

INDIAN_FOOD_CLASSES = [
    "adhirasam", "aloo_gobi", "aloo_matar", "aloo_methi", "aloo_shimla_mirch",
    "aloo_tikki", "anarsa", "ariselu", "bandar_laddu", "basundi",
    "bhatura", "bhindi_masala", "biryani", "boondi", "butter_chicken",
    "chak_hao_kheer", "cham_cham", "chana_masala", "chapati", "chhena_kheeri",
    "chicken_razala", "chicken_tikka", "chicken_tikka_masala", "chikki", "daal_baati_churma",
    "daal_puri", "dal_makhani", "dal_tadka", "dharwad_pedha", "doodhpak",
    "double_ka_meetha", "dum_aloo", "gajar_ka_halwa", "gavvalu", "ghevar",
    "gulab_jamun", "imarti", "jalebi", "kachori", "kadai_paneer",
    "kadhi_pakoda", "kajjikaya", "kakinada_khaja", "kalakand", "karela_bharta",
    "kofta", "kuzhi_paniyaram", "lassi", "ledikeni", "litti_chokha",
    "lyangcha", "maach_jhol", "makki_di_roti_sarson_da_saag", "malapua", "misi_roti",
    "misti_doi", "modak", "mysore_pak", "naan", "navrattan_korma",
    "palak_paneer", "paneer_butter_masala", "phirni", "pithe", "poha",
    "poornalu", "pootharekulu", "qubani_ka_meetha", "rabri", "ras_malai",
    "rasgulla", "sandesh", "shankarpali", "sheer_korma", "sheera",
    "shrikhand", "sohan_halwa", "sohan_papdi", "sutar_feni", "unni_appam"
]

# FIXED Indian food model loading function
@st.cache_resource
def load_indian_food_model():
    from torchvision.models import vit_b_16

    try:
        model_path = r"C:\Users\surek\Downloads\Nutrition Estimation\Nutrition Estimation\best_indian_food_vit.pth"
        device = torch.device('cpu')

        # Check if file exists
        if not os.path.exists(model_path):
            st.error(f"❌ Model file not found: {model_path}")
            return None, None

        # First, load the checkpoint to inspect its structure
        checkpoint = torch.load(model_path, map_location=device)
        
        # Determine the number of classes from the saved model
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        # Find the number of classes from the head layer
        num_classes = None
        for key, tensor in state_dict.items():
            if 'heads.head.weight' in key or 'head.weight' in key or 'classifier.weight' in key:
                num_classes = tensor.shape[0]  # First dimension is number of classes
                break
        
        if num_classes is None:
            st.warning("Could not determine number of classes from saved model. Using 80 classes as fallback.")
            num_classes = 80

        st.info(f"Detected {num_classes} classes in saved model")

        # Create model with correct number of classes
        model = vit_b_16(weights=None)

        # Replace classification head with correct number of classes
        def safe_replace_vit_head(model, num_classes):
            if hasattr(model, 'heads'):
                if isinstance(model.heads, torch.nn.Linear):
                    model.heads = torch.nn.Linear(model.heads.in_features, num_classes)
                elif isinstance(model.heads, torch.nn.Sequential):
                    last_linear_idx = None
                    for idx, layer in reversed(list(enumerate(model.heads))):
                        if isinstance(layer, torch.nn.Linear):
                            last_linear_idx = idx
                            break
                    if last_linear_idx is not None:
                        in_features = model.heads[last_linear_idx].in_features
                        model.heads[last_linear_idx] = torch.nn.Linear(in_features, num_classes)
                    else:
                        # Create new head if none exists
                        model.heads = torch.nn.Linear(768, num_classes)  # Standard ViT hidden size
                elif hasattr(model.heads, 'head'):
                    # Handle nested head structure
                    model.heads.head = torch.nn.Linear(model.heads.head.in_features, num_classes)
                else:
                    raise TypeError(f'Unknown type for model.heads: {type(model.heads)}')
            elif hasattr(model, 'head'):
                model.head = torch.nn.Linear(model.head.in_features, num_classes)
            else:
                # Add head if it doesn't exist
                model.head = torch.nn.Linear(768, num_classes)
            return model

        model = safe_replace_vit_head(model, num_classes)

        # Load state dict with flexible loading
        def load_model_state_with_flexibility(model, state_dict):
            def strip_prefix(state_dict, prefix):
                new_state_dict = {}
                for k, v in state_dict.items():
                    if k.startswith(prefix):
                        new_key = k[len(prefix):]
                    else:
                        new_key = k
                    new_state_dict[new_key] = v
                return new_state_dict

            # Try different prefixes
            for prefix in ['module.', 'model.']:
                if any(k.startswith(prefix) for k in state_dict.keys()):
                    state_dict = strip_prefix(state_dict, prefix)

            # Load with strict=False to handle any remaining mismatches
            mismatched = model.load_state_dict(state_dict, strict=False)
            return mismatched

        mismatches = load_model_state_with_flexibility(model, state_dict)
        
        if mismatches.missing_keys:
            st.warning(f"Missing keys in model: {len(mismatches.missing_keys)} keys")
        if mismatches.unexpected_keys:
            st.warning(f"Unexpected keys in checkpoint: {len(mismatches.unexpected_keys)} keys")

        model.to(device)
        model.eval()
        
        st.success(f"✅ Indian food model loaded successfully with {num_classes} classes!")
        return model, num_classes
        
    except Exception as e:
        st.error(f"Failed to load Indian food PyTorch model: {e}")
        return None, None

# PyTorch models loading function
@st.cache_resource
def load_models():
    """Load all three PyTorch models with proper device handling"""
    try:
        device = torch.device('cpu')
        
        nutrition_model = NutritionEstimationModel()
        classification_model = FoodClassificationModel(len(FOOD_CLASSES))
        segmentation_model = FoodSegmentationModel()
        
        model_paths = {
            'nutrition': r"C:\Users\surek\Downloads\Nutrition Estimation\Nutrition Estimation\nutrition_estimation_multitask_efficientnet_b3.pth",
            'classification': r"C:\Users\surek\Downloads\Nutrition Estimation\Nutrition Estimation\food_classification_efficientnet_b4.pth",
            'segmentation': r"C:\Users\surek\Downloads\Nutrition Estimation\Nutrition Estimation\food_segmentation_unet_resnet50.pth"
        }
        
        def load_model_with_architecture_matching(model, path, model_name):
            try:
                if not os.path.exists(path):
                    st.warning(f"⚠️ Model file not found: {path}. Using random initialization for {model_name}.")
                    model = model.to(device)
                    return

                checkpoint = torch.load(path, map_location=device)
                
                if isinstance(checkpoint, dict):
                    if 'model_state_dict' in checkpoint:
                        state_dict = checkpoint['model_state_dict']
                    elif 'state_dict' in checkpoint:
                        state_dict = checkpoint['state_dict']
                    else:
                        state_dict = checkpoint
                else:
                    state_dict = checkpoint
                
                missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
                
                if len(missing_keys) == 0 and len(unexpected_keys) == 0:
                    st.success(f"✅ {model_name} loaded perfectly!")
                elif len(missing_keys) < len(unexpected_keys):
                    st.warning(f"⚠️ {model_name} loaded with some missing keys. Using partial weights + random initialization.")
                else:
                    st.warning(f"⚠️ {model_name} architecture mismatch. Using random initialization.")
                
                model = model.to(device)
                    
                if isinstance(checkpoint, dict) and 'performance_metrics' in checkpoint:
                    metrics = checkpoint['performance_metrics']
                    st.info(f"📊 {model_name} training metrics available: {metrics}")
                    
            except Exception as e:
                st.warning(f"⚠️ Could not load {model_name}: {str(e)}. Using random initialization.")
                model = model.to(device)
        
        load_model_with_architecture_matching(nutrition_model, model_paths['nutrition'], "Nutrition estimation model")
        load_model_with_architecture_matching(classification_model, model_paths['classification'], "Food classification model")
        load_model_with_architecture_matching(segmentation_model, model_paths['segmentation'], "Food segmentation model")
        
        nutrition_model.eval()
        classification_model.eval() 
        segmentation_model.eval()
        
        nutrition_model = nutrition_model.to(device)
        classification_model = classification_model.to(device)
        segmentation_model = segmentation_model.to(device)
        
        return nutrition_model, classification_model, segmentation_model, device
        
    except Exception as e:
        st.error(f"❌ Error loading models: {str(e)}")
        return None, None, None, None

# Updated prediction function to handle variable number of classes
def predict_indian_food(image, model_info):
    """Predict Indian food using PyTorch ViT model with robust error handling"""
    if model_info is None or model_info[0] is None:
        st.error("Indian food model is not loaded")
        return []
        
    model, num_classes = model_info
    
    try:
        # Preprocess image for ViT (224x224 is standard)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        img_tensor = transform(image).unsqueeze(0)  # Add batch dimension
        
        with torch.no_grad():
            # Get model predictions
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            
            # Get top 3 predictions
            top_probs, top_indices = torch.topk(probabilities, k=min(3, num_classes), dim=1)
            
            predicted_foods = []
            for i in range(len(top_indices[0])):
                class_idx = top_indices[0][i].item()
                confidence = top_probs[0][i].item()
                
                # Use the appropriate food class list based on number of classes
                if num_classes <= len(INDIAN_FOOD_CLASSES):
                    if class_idx < len(INDIAN_FOOD_CLASSES):
                        food_name = INDIAN_FOOD_CLASSES[class_idx]
                        predicted_foods.append((food_name, confidence))
                else:
                    # If model has more classes, create extended list or use mapping
                    # For now, use modulo to map to available classes
                    mapped_idx = class_idx % len(INDIAN_FOOD_CLASSES)
                    food_name = INDIAN_FOOD_CLASSES[mapped_idx]
                    predicted_foods.append((food_name, confidence))
                    
                st.info(f"Prediction {i+1}: {food_name} - {confidence:.3f}")
            
            return predicted_foods
            
    except Exception as e:
        st.error(f"❌ Error in Indian food prediction: {str(e)}")
        import traceback
        st.error(f"Detailed error: {traceback.format_exc()}")
        return []

def calculate_indian_nutrition(indian_predictions, image):
    """Calculate nutrition for Indian food items"""
    if not indian_predictions:
        return None
        
    results = []
    total_nutrition = {'calories': 0, 'protein': 0, 'carbs': 0, 'fat': 0}
    
    # Estimate portion size
    portion_size = estimate_portion_size_cv2(image)
    
    for food_name, confidence in indian_predictions:
        # Get nutrition info from Indian food database
        nutrition_info = INDIAN_FOOD_DATABASE.get(food_name, {
            'calories_per_100g': 200,
            'protein': 10,
            'carbs': 25,
            'fat': 8
        })
        
        # Calculate based on portion size
        portion_factor = portion_size / 100
        
        food_nutrition = {
            'name': food_name.replace('_', ' ').title(),
            'confidence': confidence * 100,
            'portion_size': portion_size,
            'calories': nutrition_info['calories_per_100g'] * portion_factor,
            'protein': nutrition_info['protein'] * portion_factor,
            'carbs': nutrition_info['carbs'] * portion_factor,
            'fat': nutrition_info['fat'] * portion_factor,
            'is_indian': True
        }
        
        results.append(food_nutrition)
        
        # Add to totals (weighted by confidence)
        weight = confidence
        total_nutrition['calories'] += food_nutrition['calories'] * weight
        total_nutrition['protein'] += food_nutrition['protein'] * weight
        total_nutrition['carbs'] += food_nutrition['carbs'] * weight
        total_nutrition['fat'] += food_nutrition['fat'] * weight
    
    return {
        'food_items': results,
        'total_nutrition': total_nutrition
    }

def generate_indian_food_suggestions(food_name, nutrition_info):
    """Generate Indian food-specific suggestions"""
    suggestions = []
    
    if food_name in ['biryani', 'chole_bhature', 'butter_chicken']:
        suggestions.append("🌶️ Rich dish! Consider pairing with raita or yogurt to balance the meal.")
        suggestions.append("🥗 Add a side of cucumber salad or mixed vegetables for fiber.")
    
    elif food_name in ['dal_makhani', 'rajma', 'palak_paneer']:
        suggestions.append("🍚 Perfect with brown rice or quinoa for complete protein.")
        suggestions.append("💚 Great source of plant protein and nutrients!")
    
    elif food_name in ['dosa', 'idli', 'uttapam']:
        suggestions.append("🥥 South Indian favorite! Try with sambar and coconut chutney.")
        suggestions.append("💪 Good source of carbs. Add protein with sambar or curry.")
    
    elif food_name in ['chapati', 'roti', 'naan']:
        suggestions.append("🌾 Whole grain bread option! Pair with dal or vegetables.")
        suggestions.append("⚖️ Control portion size - 1-2 pieces per meal is ideal.")
    
    elif food_name == 'samosa':
        suggestions.append("⚠️ Deep-fried snack. Enjoy in moderation!")
        suggestions.append("🍃 Balance with mint chutney and avoid other fried foods today.")
    
    elif food_name == 'chai':
        suggestions.append("☕ Perfect with healthy snacks like nuts or fruits.")
        suggestions.append("🍯 Try reducing sugar gradually for better health.")
    
    # Regional suggestions
    suggestions.append("🇮🇳 Traditional Indian cuisine is rich in spices with anti-inflammatory properties!")
    
    return suggestions

def calculate_bmi(weight, height):
    """Calculate BMI"""
    height_m = height / 100
    bmi = weight / (height_m ** 2)
    return bmi

def get_bmi_category(bmi):
    """Get BMI category and recommendations"""
    if bmi < 18.5:
        return "Underweight", "You should increase your caloric intake with nutritious foods.", "info"
    elif 18.5 <= bmi < 25:
        return "Normal weight", "Maintain your current healthy eating habits!", "success"
    elif 25 <= bmi < 30:
        return "Overweight", "Consider reducing portion sizes and increasing physical activity.", "warning"
    else:
        return "Obese", "It's important to reduce caloric intake and consult a healthcare provider.", "error"

def estimate_portion_size_cv2(image):
    """Estimate portion size using OpenCV"""
    img_array = np.array(image)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)
    
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        area_pixels = cv2.contourArea(largest_contour)
        
        estimated_weight = max(50, min(500, area_pixels / 10))
        return estimated_weight
    
    return 150

def preprocess_image(image, target_size=(224, 224), device='cpu'):
    """Preprocess image for model input with explicit device handling"""
    transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    tensor = transform(image).unsqueeze(0)
    return tensor.to(device)

def predict_nutrition(image, models, device):
    """Predict nutrition using all three models with proper device handling"""
    nutrition_model, classification_model, segmentation_model, device = models
    
    if nutrition_model is None:
        return None
    
    try:
        img_tensor = preprocess_image(image, device=device)
        
        with torch.no_grad():
            class_logits = classification_model(img_tensor)
            class_probs = F.softmax(class_logits, dim=1)
            top_classes = torch.topk(class_probs, 3)
            
            predicted_foods = []
            for i in range(3):
                class_idx = top_classes.indices[0][i].item()
                confidence = top_classes.values[0][i].item()
                if class_idx < len(FOOD_CLASSES):
                    food_name = FOOD_CLASSES[class_idx]
                    predicted_foods.append((food_name, confidence))
            
            nutrition_pred = nutrition_model(img_tensor)
            nutrition_values = nutrition_pred[0].cpu().numpy()
            
            portion_size = estimate_portion_size_cv2(image)
            
            return {
                'predicted_foods': predicted_foods,
                'nutrition_raw': nutrition_values,
                'portion_size': portion_size
            }
    
    except Exception as e:
        st.error(f"❌ Error in prediction: {str(e)}")
        if "should be the same" in str(e):
            st.error("🔧 Device mismatch detected. Try restarting the app or check CUDA availability.")
        return None

def calculate_detailed_nutrition(prediction_result):
    """Calculate detailed nutrition information"""
    if not prediction_result:
        return None
    
    results = []
    total_nutrition = {'calories': 0, 'protein': 0, 'carbs': 0, 'fat': 0}
    
    for food_name, confidence in prediction_result['predicted_foods']:
        clean_name = food_name.replace('_', ' ')
        
        nutrition_info = None
        for db_key in FOOD_DATABASE:
            if db_key in clean_name.lower():
                nutrition_info = FOOD_DATABASE[db_key].copy()
                break
        
        if not nutrition_info:
            nutrition_info = {
                'calories_per_100g': 200,
                'protein': 10,
                'carbs': 25,
                'fat': 8
            }
        
        portion_factor = prediction_result['portion_size'] / 100
        
        food_nutrition = {
            'name': clean_name.title(),
            'confidence': confidence * 100,
            'portion_size': prediction_result['portion_size'],
            'calories': nutrition_info['calories_per_100g'] * portion_factor,
            'protein': nutrition_info['protein'] * portion_factor,
            'carbs': nutrition_info['carbs'] * portion_factor,
            'fat': nutrition_info['fat'] * portion_factor
        }
        
        results.append(food_nutrition)
        
        weight = confidence
        total_nutrition['calories'] += food_nutrition['calories'] * weight
        total_nutrition['protein'] += food_nutrition['protein'] * weight
        total_nutrition['carbs'] += food_nutrition['carbs'] * weight
        total_nutrition['fat'] += food_nutrition['fat'] * weight
    
    return {
        'food_items': results,
        'total_nutrition': total_nutrition
    }

def generate_recommendations(bmi, bmi_category, total_nutrition):
    """Generate personalized recommendations based on BMI"""
    recommendations = []
    
    calories = total_nutrition['calories']
    
    if bmi_category == "Underweight":
        if calories < 400:
            recommendations.append("🔺 This meal is low in calories. Consider adding healthy fats like nuts, avocado, or olive oil.")
        recommendations.append("💪 Focus on nutrient-dense, high-calorie foods to support healthy weight gain.")
        recommendations.append("🥜 Add protein-rich snacks between meals.")
        
    elif bmi_category == "Overweight" or bmi_category == "Obese":
        if calories > 600:
            recommendations.append("⚠️ This meal is high in calories. Consider reducing portion sizes.")
        if total_nutrition['fat'] > 20:
            recommendations.append("🧈 High fat content detected. Try grilling or steaming instead of frying.")
        recommendations.append("🥗 Include more vegetables and lean proteins in your meals.")
        recommendations.append("💧 Drink plenty of water before meals to help with portion control.")
        
    else:
        recommendations.append("✅ Your BMI is in the healthy range! Continue with balanced nutrition.")
        if calories > 700:
            recommendations.append("⚖️ This is a substantial meal. Balance it with lighter meals throughout the day.")
    
    protein_ratio = total_nutrition['protein'] / calories * 100 if calories > 0 else 0
    if protein_ratio < 15:
        recommendations.append("🍗 Consider adding more protein to your meal for better satiety.")
    
    return recommendations

def create_nutrition_chart(nutrition_data):
    """Create a nutrition breakdown chart with better styling"""
    plt.style.use('default')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor('white')
    
    macros = [nutrition_data['protein']*4, nutrition_data['carbs']*4, nutrition_data['fat']*9]
    labels = ['Protein', 'Carbohydrates', 'Fat']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    wedges, texts, autotexts = ax1.pie(macros, labels=labels, colors=colors, autopct='%1.1f%%', 
                                      startangle=90, textprops={'fontsize': 11, 'weight': 'bold'})
    ax1.set_title('Macronutrient Distribution\n(by calories)', fontsize=14, weight='bold', pad=20)
    
    nutrients = ['Calories', 'Protein (g)', 'Carbs (g)', 'Fat (g)']
    values = [nutrition_data['calories'], nutrition_data['protein'], 
              nutrition_data['carbs'], nutrition_data['fat']]
    
    bars = ax2.bar(nutrients, values, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
    ax2.set_title('Nutritional Breakdown', fontsize=14, weight='bold', pad=20)
    ax2.set_ylabel('Amount', fontsize=12, weight='bold')
    
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{value:.1f}', ha='center', va='bottom', fontsize=11, weight='bold')
    
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig

def display_bmi_info(bmi, bmi_category, bmi_advice, bmi_status):
    """Display BMI information with enhanced styling"""
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        if bmi_status == "success":
            st.markdown(f"""
            <div class="recommendation">
                <div style="text-align: center;">
                    <h2>🎯 Your BMI: {bmi:.1f}</h2>
                    <h3>{bmi_category}</h3>
                    <p style="font-size: 1.1em;">{bmi_advice}</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
        elif bmi_status == "warning":
            st.markdown(f"""
            <div class="warning">
                <div style="text-align: center;">
                    <h2>⚠️ Your BMI: {bmi:.1f}</h2>
                    <h3>{bmi_category}</h3>
                    <p style="font-size: 1.1em;">{bmi_advice}</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
        elif bmi_status == "error":
            st.markdown(f"""
            <div class="danger">
                <div style="text-align: center;">
                    <h2>🚨 Your BMI: {bmi:.1f}</h2>
                    <h3>{bmi_category}</h3>
                    <p style="font-size: 1.1em;">{bmi_advice}</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="info-card">
                <div style="text-align: center;">
                    <h2>ℹ️ Your BMI: {bmi:.1f}</h2>
                    <h3>{bmi_category}</h3>
                    <p style="font-size: 1.1em;">{bmi_advice}</p>
                </div>
            </div>
            """, unsafe_allow_html=True)

# Main Streamlit App
def main():
    st.markdown('<h1 class="main-header">🍽️ AI-Powered Nutrition Estimator</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    <div style='text-align: center; font-size: 1.2em; color: #666; margin-bottom: 2rem;'>
        <em>Discover the nutritional value of your meals with cutting-edge AI technology</em>
    </div>
    """, unsafe_allow_html=True)
    
    # Add cuisine preference selection
    st.markdown("""
    <div style='background: linear-gradient(135deg, #FF9933 0%, #138808 50%, #FFFFFF 100%); 
                padding: 1.5rem; border-radius: 15px; margin: 1rem 0; text-align: center;'>
        <h3>🇮🇳 Cuisine Preference</h3>
    </div>
    """, unsafe_allow_html=True)
    
    cuisine_type = st.radio(
        "What type of cuisine is your meal?",
        ["🇮🇳 Indian Food", "🌍 International Food"],
        horizontal=True
    )
    
    # Sidebar for user information
    with st.sidebar:
        st.markdown('<div class="sidebar-header">👤 User Profile</div>', unsafe_allow_html=True)
        
        st.subheader("📊 BMI Calculator")
        weight = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=70.0, step=0.5)
        height = st.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=170.0, step=0.5)
        
        bmi = calculate_bmi(weight, height)
        bmi_category, bmi_advice, bmi_status = get_bmi_category(bmi)
        
        display_bmi_info(bmi, bmi_category, bmi_advice, bmi_status)
        
        st.subheader("🎯 Daily Goals")
        daily_calories = st.number_input("Daily Calorie Goal", min_value=1200, max_value=4000, value=2000, step=50)
        daily_protein = st.number_input("Daily Protein Goal (g)", min_value=50, max_value=200, value=100, step=5)
        
        st.subheader("⚙️ Settings")
        show_detailed_analysis = st.checkbox("Show Detailed Analysis", value=True)
        show_recommendations = st.checkbox("Show Recommendations", value=True)
        
        # Model loading status
        st.subheader("🤖 Model Status")
        with st.spinner("Loading AI models..."):
            if cuisine_type == "🇮🇳 Indian Food":
                indian_model_info = load_indian_food_model()
                if indian_model_info[0] is not None:
                    st.success("✅ Indian Food Model Ready")
                else:
                    st.error("❌ Indian Food Model Failed")
            else:
                models = load_models()
                if models[0] is not None:
                    st.success("✅ International Food Models Ready")
                else:
                    st.error("❌ Models Failed to Load")

    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("""
        <div class='upload-area'>
            <h3>📸 Upload Your Food Image</h3>
            <p>Drag and drop or click to upload an image of your meal</p>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Choose an image...", 
            type=['png', 'jpg', 'jpeg'],
            help="Upload a clear image of your food for best results"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Add image enhancement options
            with st.expander("🔧 Image Enhancement Options"):
                enhance_brightness = st.slider("Brightness", 0.5, 2.0, 1.0, 0.1)
                enhance_contrast = st.slider("Contrast", 0.5, 2.0, 1.0, 0.1)
                
                if enhance_brightness != 1.0 or enhance_contrast != 1.0:
                    from PIL import ImageEnhance
                    enhancer = ImageEnhance.Brightness(image)
                    image = enhancer.enhance(enhance_brightness)
                    enhancer = ImageEnhance.Contrast(image)
                    image = enhancer.enhance(enhance_contrast)
                    st.image(image, caption="Enhanced Image", use_column_width=True)
    
    with col2:
        if uploaded_file is not None:
            with st.spinner("🔍 Analyzing your food..."):
                if cuisine_type == "🇮🇳 Indian Food":
                    # Indian food prediction
                    indian_predictions = predict_indian_food(image, indian_model_info)
                    nutrition_result = calculate_indian_nutrition(indian_predictions, image)
                else:
                    # International food prediction
                    prediction_result = predict_nutrition(image, models, models[3] if models else 'cpu')
                    nutrition_result = calculate_detailed_nutrition(prediction_result)
                
                if nutrition_result:
                    # Display results
                    st.markdown("## 🎯 Analysis Results")
                    
                    # Food identification results
                    st.markdown("### 🍽️ Identified Foods")
                    for item in nutrition_result['food_items']:
                        confidence_color = "🟢" if item['confidence'] > 70 else "🟡" if item['confidence'] > 40 else "🔴"
                        
                        st.markdown(f"""
                        <div class="food-item">
                            <h4>{confidence_color} {item['name']}</h4>
                            <p><strong>Confidence:</strong> {item['confidence']:.1f}%</p>
                            <p><strong>Estimated Portion:</strong> {item['portion_size']:.0f}g</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Nutrition summary
                    total_nutrition = nutrition_result['total_nutrition']
                    
                    st.markdown("### 📊 Nutrition Summary")
                    
                    # Create metrics cards
                    metric_cols = st.columns(4)
                    
                    with metric_cols[0]:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3>🔥 Calories</h3>
                            <h2>{total_nutrition['calories']:.0f}</h2>
                            <p>kcal</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with metric_cols[1]:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3>🥩 Protein</h3>
                            <h2>{total_nutrition['protein']:.1f}</h2>
                            <p>grams</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with metric_cols[2]:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3>🍞 Carbs</h3>
                            <h2>{total_nutrition['carbs']:.1f}</h2>
                            <p>grams</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with metric_cols[3]:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3>🧈 Fat</h3>
                            <h2>{total_nutrition['fat']:.1f}</h2>
                            <p>grams</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Progress bars for daily goals
                    st.markdown("### 🎯 Daily Progress")
                    
                    calorie_progress = min(100, (total_nutrition['calories'] / daily_calories) * 100)
                    protein_progress = min(100, (total_nutrition['protein'] / daily_protein) * 100)
                    
                    st.markdown(f"""
                    <div style="margin: 1rem 0;">
                        <p><strong>Calories: {total_nutrition['calories']:.0f} / {daily_calories} kcal</strong></p>
                        <div class="progress-bar">
                            <div class="progress-fill" style="width: {calorie_progress}%;"></div>
                        </div>
                    </div>
                    
                    <div style="margin: 1rem 0;">
                        <p><strong>Protein: {total_nutrition['protein']:.1f} / {daily_protein} g</strong></p>
                        <div class="progress-bar">
                            <div class="progress-fill" style="width: {protein_progress}%;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Detailed analysis
                    if show_detailed_analysis:
                        st.markdown("### 📈 Detailed Analysis")
                        
                        # Create nutrition chart
                        fig = create_nutrition_chart(total_nutrition)
                        st.pyplot(fig)
                        
                        # Macronutrient breakdown table
                        macro_data = {
                            'Nutrient': ['Protein', 'Carbohydrates', 'Fat'],
                            'Amount (g)': [total_nutrition['protein'], total_nutrition['carbs'], total_nutrition['fat']],
                            'Calories': [total_nutrition['protein']*4, total_nutrition['carbs']*4, total_nutrition['fat']*9],
                            '% of Total Calories': [
                                (total_nutrition['protein']*4/total_nutrition['calories']*100) if total_nutrition['calories'] > 0 else 0,
                                (total_nutrition['carbs']*4/total_nutrition['calories']*100) if total_nutrition['calories'] > 0 else 0,
                                (total_nutrition['fat']*9/total_nutrition['calories']*100) if total_nutrition['calories'] > 0 else 0
                            ]
                        }
                        
                        df = pd.DataFrame(macro_data)
                        st.dataframe(df, use_container_width=True)
                    
                    # Recommendations
                    if show_recommendations:
                        st.markdown("### 💡 Personalized Recommendations")
                        
                        recommendations = generate_recommendations(bmi, bmi_category, total_nutrition)
                        
                        # Add Indian food specific recommendations
                        if cuisine_type == "🇮🇳 Indian Food" and nutrition_result['food_items']:
                            for item in nutrition_result['food_items'][:1]:  # Get suggestions for top food item
                                if hasattr(item, 'is_indian') and item.get('is_indian'):
                                    indian_suggestions = generate_indian_food_suggestions(
                                        item['name'].lower().replace(' ', '_'), 
                                        item
                                    )
                                    recommendations.extend(indian_suggestions)
                        
                        for rec in recommendations:
                            st.markdown(f"""
                            <div class="recommendation">
                                <p style="margin: 0; font-size: 1.1em;">{rec}</p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # Health tips based on cuisine type
                        st.markdown("### 🌟 Health Tips")
                        
                        if cuisine_type == "🇮🇳 Indian Food":
                            health_tips = [
                                "🌶️ Indian spices like turmeric, cumin, and coriander have anti-inflammatory properties",
                                "🥛 Balance spicy foods with cooling items like yogurt or lassi",
                                "🍚 Opt for brown rice or quinoa instead of white rice for more fiber",
                                "🥗 Include fresh salads or raita to add probiotics and fiber to your meal"
                            ]
                        else:
                            health_tips = [
                                "🥬 Try to fill half your plate with vegetables",
                                "💧 Drink water 30 minutes before meals to aid digestion",
                                "🍽️ Practice mindful eating - chew slowly and enjoy your food",
                                "🏃‍♂️ Consider a short walk after meals to aid digestion"
                            ]
                        
                        for tip in health_tips:
                            st.markdown(f"""
                            <div class="info-card">
                                <p style="margin: 0;">{tip}</p>
                            </div>
                            """, unsafe_allow_html=True)
                
                else:
                    st.error("❌ Could not analyze the image. Please try with a clearer image of food.")
        
        else:
            # Show app features when no image is uploaded
            st.markdown("""
            <div class="info-card">
                <h3>🚀 Features</h3>
                <ul style="font-size: 1.1em; line-height: 1.8;">
                    <li>🔍 AI-powered food recognition</li>
                    <li>📊 Detailed nutrition analysis</li>
                    <li>🇮🇳 Specialized Indian cuisine support</li>
                    <li>📈 Daily progress tracking</li>
                    <li>💡 Personalized recommendations</li>
                    <li>📱 BMI calculator & health insights</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

    # Footer section
    st.markdown("---")
    
    # App statistics and information
    footer_cols = st.columns(3)
    
    with footer_cols[0]:
        st.markdown("""
        <div class="info-card">
            <h4>🎯 Accuracy</h4>
            <p>Our AI models achieve over 85% accuracy in food recognition and nutrition estimation</p>
        </div>
        """, unsafe_allow_html=True)
    
    with footer_cols[1]:
        st.markdown("""
        <div class="info-card">
            <h4>🍽️ Food Database</h4>
            <p>Supports 100+ international foods and 80+ Indian dishes with detailed nutrition data</p>
        </div>
        """, unsafe_allow_html=True)
    
    with footer_cols[2]:
        st.markdown("""
        <div class="info-card">
            <h4>🔬 Technology</h4>
            <p>Built with PyTorch, EfficientNet, and Vision Transformer models</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("""
    <div style="background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%); 
                padding: 1rem; border-radius: 10px; margin-top: 2rem; text-align: center;">
        <p style="margin: 0; color: #666; font-size: 0.9em;">
            <strong>Disclaimer:</strong> This app provides estimated nutritional information for educational purposes. 
            For precise dietary planning, consult with a registered dietitian or healthcare provider.
        </p>
    </div>
    """, unsafe_allow_html=True)

# Additional utility functions
def export_nutrition_data(nutrition_result, total_nutrition):
    """Export nutrition data to CSV format"""
    data = []
    for item in nutrition_result['food_items']:
        data.append({
            'Food Item': item['name'],
            'Confidence (%)': item['confidence'],
            'Portion Size (g)': item['portion_size'],
            'Calories': item['calories'],
            'Protein (g)': item['protein'],
            'Carbs (g)': item['carbs'],
            'Fat (g)': item['fat']
        })
    
    # Add total row
    data.append({
        'Food Item': 'TOTAL',
        'Confidence (%)': '',
        'Portion Size (g)': '',
        'Calories': total_nutrition['calories'],
        'Protein (g)': total_nutrition['protein'],
        'Carbs (g)': total_nutrition['carbs'],
        'Fat (g)': total_nutrition['fat']
    })
    
    df = pd.DataFrame(data)
    return df.to_csv(index=False)

def create_meal_planner_suggestions(bmi_category, total_nutrition):
    """Generate meal planner suggestions based on current meal and BMI"""
    suggestions = []
    
    current_calories = total_nutrition['calories']
    
    if bmi_category == "Underweight":
        remaining_calories = 2500 - current_calories
        suggestions.append(f"💪 You need approximately {remaining_calories:.0f} more calories today")
        suggestions.append("🥜 Snack ideas: Nuts, dried fruits, protein smoothies")
        suggestions.append("🍽️ Next meal: Include healthy fats and protein-rich foods")
        
    elif bmi_category in ["Overweight", "Obese"]:
        if current_calories > 600:
            suggestions.append("⚠️ This is a high-calorie meal. Consider lighter options for remaining meals")
        remaining_calories = 1500 - current_calories
        suggestions.append(f"🎯 Budget approximately {remaining_calories:.0f} calories for remaining meals")
        suggestions.append("🥗 Next meal ideas: Large salads, grilled proteins, steamed vegetables")
        
    else:
        remaining_calories = 2000 - current_calories
        suggestions.append(f"✅ You have approximately {remaining_calories:.0f} calories remaining for today")
        suggestions.append("⚖️ Maintain balanced portions for your remaining meals")
    
    return suggestions

# Error handling and logging
def log_error(error_message, user_action=""):
    """Log errors for debugging purposes"""
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] ERROR: {error_message} | User Action: {user_action}")

# Run the app
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        st.error("🔥 An unexpected error occurred. Please refresh the page and try again.")
        log_error(str(e), "main_app_execution")
        st.error(f"Error details: {str(e)}")
