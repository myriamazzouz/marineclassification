import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import json
from datetime import datetime
import random

# Set page config
st.set_page_config(
    page_title="Marine Life Classifier",
    page_icon="🐠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .species-card {
        background-color: #f0f7ff;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 5px solid #1E88E5;
    }
    .confidence-bar {
        height: 20px;
        background: linear-gradient(90deg, #ff6b6b, #ffd93d, #6bcf7f);
        border-radius: 10px;
        margin: 5px 0;
    }
    .stButton>button {
        background-color: #1E88E5;
        color: white;
        font-weight: bold;
    }
    .chat-message {
        padding: 10px;
        border-radius: 10px;
        margin: 5px 0;
    }
    .user-message {
        background-color: #e3f2fd;
    }
    .bot-message {
        background-color: #f5f5f5;
    }
</style>
""", unsafe_allow_html=True)

# Load species database
@st.cache_data
def load_species_data():
    species_data = {
        'Great White Shark': {
            'scientific_name': 'Carcharodon carcharias',
            'description': 'Large predatory shark known for its size and power.',
            'habitat': 'Coastal and offshore waters',
            'conservation': 'Vulnerable',
            'size': '4-6 meters',
            'diet': 'Carnivore',
            'fun_fact': 'Can detect a drop of blood in 25 gallons of water.'
        },
        'Clownfish': {
            'scientific_name': 'Amphiprioninae',
            'description': 'Small, colorful fish with symbiotic relationship with sea anemones.',
            'habitat': 'Coral reefs',
            'conservation': 'Least Concern',
            'size': '10-18 cm',
            'diet': 'Omnivore',
            'fun_fact': 'All clownfish are born male!'
        },
        'Sea Turtle': {
            'scientific_name': 'Chelonioidea',
            'description': 'Marine reptiles with flippers and protective shells.',
            'habitat': 'Tropical and subtropical oceans',
            'conservation': 'Endangered',
            'size': '0.6-1.8 meters',
            'diet': 'Omnivore (species dependent)',
            'fun_fact': 'Can hold their breath for up to 5 hours!'
        },
        'Manta Ray': {
            'scientific_name': 'Mobula birostris',
            'description': 'Large ray with triangular pectoral fins.',
            'habitat': 'Tropical and subtropical waters',
            'conservation': 'Vulnerable',
            'size': '4-7 meters wingspan',
            'diet': 'Filter feeder (plankton)',
            'fun_fact': 'Have the largest brain of all fish!'
        },
        'Blue Whale': {
            'scientific_name': 'Balaenoptera musculus',
            'description': 'Largest animal ever known to have existed.',
            'habitat': 'All oceans',
            'conservation': 'Endangered',
            'size': '24-30 meters',
            'diet': 'Krill (filter feeder)',
            'fun_fact': 'Heart is the size of a small car!'
        }
    }
    return species_data

# Load your trained model
class MarineClassifier(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.model = models.resnet18(pretrained=True)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, num_classes)
    
    def forward(self, x):
        return self.model(x)

@st.cache_resource
def load_model():
    # Create model instance
    model = MarineClassifier(num_classes=5)
    
    # Load your trained weights
    # Replace with your actual model path
    try:
        # Try loading from local file
        model.load_state_dict(torch.load('model.pth', map_location=torch.device('cpu')))
    except:
        # Initialize with random weights (replace with your actual model loading)
        st.warning("⚠️ Using demo model. Load your trained model in the load_model() function.")
    
    model.eval()
    return model

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Initialize session state for chat
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'uploaded_images' not in st.session_state:
    st.session_state.uploaded_images = []

# Main app logic
def main():
    species_data = load_species_data()
    species_list = list(species_data.keys())
    
    # Sidebar
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/3095/3095113.png", width=100)
        st.title("🌊 Marine AI")
        
        selected_tab = st.radio(
            "Navigate",
            ["📷 Classifier", "📊 Species Info", "💬 AI Assistant", "📈 Analytics", "⚙️ Settings"]
        )
        
        st.divider()
        
        # Confidence threshold
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.5,
            max_value=0.99,
            value=0.75,
            help="Adjust model confidence requirement"
        )
        
        # Demo mode toggle
        demo_mode = st.checkbox("Demo Mode", value=True)
        
        st.divider()
        st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d')}")
    
    # Main content area
    if selected_tab == "📷 Classifier":
        st.header("Marine Animal Classifier")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            uploaded_file = st.file_uploader(
                "Upload Marine Animal Image",
                type=['jpg', 'jpeg', 'png', 'bmp'],
                help="Upload an image of a marine animal"
            )
            
            if uploaded_file is not None:
                # Display image
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", use_column_width=True)
                
                # Store in session
                if uploaded_file not in st.session_state.uploaded_images:
                    st.session_state.uploaded_images.append(uploaded_file)
                
                # Classify button
                if st.button("🔍 Classify Image", type="primary"):
                    with st.spinner("Analyzing image..."):
                        # Preprocess
                        processed_img = transform(image).unsqueeze(0)
                        
                        # Load model
                        model = load_model()
                        
                        # Prediction (demo - replace with actual prediction)
                        with torch.no_grad():
                            outputs = torch.randn(1, 5)  # Demo output
                            probabilities = torch.softmax(outputs, dim=1)[0]
                        
                        # Get predictions
                        pred_idx = torch.argmax(probabilities).item()
                        confidence = probabilities[pred_idx].item()
                        predicted_species = species_list[pred_idx]
                        
                        # Display results
                        st.success(f"**Prediction:** {predicted_species}")
                        st.info(f"**Confidence:** {confidence:.2%}")
                        
                        # Confidence visualization
                        fig = go.Figure(data=[
                            go.Bar(
                                x=[prob.item() for prob in probabilities],
                                y=species_list,
                                orientation='h',
                                marker=dict(color='lightblue')
                            )
                        ])
                        fig.update_layout(
                            title="Prediction Probabilities",
                            xaxis_title="Probability",
                            height=300
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Species information
                        if confidence >= confidence_threshold:
                            display_species_info(predicted_species, species_data)
                        else:
                            st.warning("Confidence below threshold. Try a clearer image.")
        
        with col2:
            st.subheader("📁 Recent Classifications")
            if st.session_state.uploaded_images:
                for img in st.session_state.uploaded_images[-3:]:
                    st.image(Image.open(img), width=150)
            else:
                st.info("No recent classifications")
            
            st.divider()
            
            # Sample images
            st.subheader("🖼️ Sample Images")
            sample_cols = st.columns(3)
            sample_images = ["shark", "turtle", "whale"]
            for idx, col in enumerate(sample_cols):
                if idx < len(sample_images):
                    col.image(f"https://via.placeholder.com/150x150/1E88E5/FFFFFF?text={sample_images[idx].upper()}")
                    col.caption(sample_images[idx].title())
    
    elif selected_tab == "📊 Species Info":
        st.header("Marine Species Database")
        
        # Search and filter
        col1, col2 = st.columns([3, 1])
        with col1:
            search_term = st.text_input("🔍 Search species...")
        with col2:
            filter_conservation = st.selectbox(
                "Conservation Status",
                ["All", "Endangered", "Vulnerable", "Least Concern"]
            )
        
        # Display species cards
        for species, info in species_data.items():
            if search_term.lower() in species.lower() or search_term == "":
                if filter_conservation == "All" or info['conservation'] == filter_conservation:
                    with st.expander(f"**{species}** ({info['scientific_name']}) - 🛡️ {info['conservation']}"):
                        cols = st.columns(2)
                        cols[0].markdown(f"""
                        **Habitat:** {info['habitat']}
                        
                        **Size:** {info['size']}
                        
                        **Diet:** {info['diet']}
                        """)
                        
                        cols[1].markdown(f"""
                        **Fun Fact:** {info['fun_fact']}
                        
                        **Description:** {info['description']}
                        """)
    
    elif selected_tab == "💬 AI Assistant":
        st.header("Marine Biology Assistant 🤖")
        
        # Chat container
        chat_container = st.container()
        
        # Display chat history
        with chat_container:
            for message in st.session_state.chat_history:
                role = message["role"]
                content = message["content"]
                
                if role == "user":
                    st.markdown(f"""
                    <div class="chat-message user-message">
                        <strong>You:</strong> {content}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="chat-message bot-message">
                        <strong>Marine AI:</strong> {content}
                    </div>
                    """, unsafe_allow_html=True)
        
        # Chat input
        st.divider()
        col1, col2 = st.columns([5, 1])
        
        with col1:
            user_input = st.text_input(
                "Ask about marine biology:",
                placeholder="e.g., Tell me about coral reefs..."
            )
        
        with col2:
            send_button = st.button("Send", type="primary")
        
        if send_button and user_input:
            # Add user message
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_input,
                "timestamp": datetime.now().isoformat()
            })
            
            # Generate bot response (demo - integrate with actual LLM)
            responses = [
                f"Marine animals are fascinating! Regarding your question about '{user_input}', here's what I know from marine biology...",
                f"That's an interesting question about {user_input}. In marine ecosystems, this is particularly important because...",
                f"Great question! Marine life has amazing adaptations. For {user_input}, consider these facts..."
            ]
            bot_response = random.choice(responses)
            
            # Add bot response
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": bot_response,
                "timestamp": datetime.now().isoformat()
            })
            
            # Rerun to update display
            st.rerun()
    
    elif selected_tab == "📈 Analytics":
        st.header("Classification Analytics")
        
        # Demo analytics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Classifications", "24", "+5 this week")
        with col2:
            st.metric("Accuracy Rate", "89%", "+2%")
        with col3:
            st.metric("Most Common", "Clownfish", "8 sightings")
        
        # Charts
        col1, col2 = st.columns(2)
        with col1:
            # Species distribution
            fig1 = px.pie(
                values=[8, 6, 5, 3, 2],
                names=species_list,
                title="Species Distribution"
            )
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            # Confidence trend
            fig2 = px.line(
                x=['Week 1', 'Week 2', 'Week 3', 'Week 4'],
                y=[0.75, 0.82, 0.85, 0.89],
                title="Model Accuracy Trend"
            )
            st.plotly_chart(fig2, use_container_width=True)
    
    elif selected_tab == "⚙️ Settings":
        st.header("Settings")
        
        with st.form("model_settings"):
            st.subheader("Model Configuration")
            
            model_type = st.selectbox(
                "Model Type",
                ["ResNet-18", "ResNet-50", "EfficientNet", "Custom Model"]
            )
            
            batch_size = st.slider("Batch Size", 1, 32, 8)
            learning_rate = st.number_input("Learning Rate", 0.0001, 0.1, 0.001)
            
            st.subheader("Data Management")
            export_data = st.checkbox("Export classification history")
            clear_data = st.checkbox("Clear all uploaded images")
            
            if st.form_submit_button("Save Settings"):
                st.success("Settings saved successfully!")

def display_species_info(species, species_data):
    """Display detailed species information"""
    if species in species_data:
        info = species_data[species]
        
        st.subheader(f"🐋 About {species}")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown(f"""
            **Scientific Name:** {info['scientific_name']}
            
            **Conservation Status:** 🛡️ {info['conservation']}
            
            **Average Size:** {info['size']}
            
            **Diet:** {info['diet']}
            """)
        
        with col2:
            st.markdown(f"""
            **Habitat:** {info['habitat']}
            
            **Description:** {info['description']}
            
            **Fun Fact:** ✨ {info['fun_fact']}
            """)
        
        # Conservation alert
        if info['conservation'] in ['Endangered', 'Vulnerable']:
            st.warning(f"⚠️ {species} is {info['conservation']}. Consider conservation efforts.")

if __name__ == "__main__":
    main()
