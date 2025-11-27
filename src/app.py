import streamlit as st
import joblib
import pandas as pd
import os
from deep_translator import GoogleTranslator

# Set page config
st.set_page_config(
    page_title="Spam Classifier",
    page_icon="🔮",
    layout="centered"
)

# Custom CSS for Purple/Blue Theme
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(to right, #1a1a2e, #16213e);
        color: #ffffff;
    }
    .stTextArea textarea {
        background-color: #0f3460;
        color: white;
        border: 1px solid #e94560;
    }
    .stButton>button {
        background-color: #e94560;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 10px 24px;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #ff2e63;
        color: white;
    }
    h1, h2, h3 {
        color: #a64ac9;
    }
    .stTab {
        background-color: transparent;
        color: white;
    }
    div[data-testid="stExpander"] {
        background-color: #16213e;
        border: 1px solid #a64ac9;
        border-radius: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_models():
    model_path = 'models/spam_classifier.pkl'
    vectorizer_path = 'models/tfidf_vectorizer.pkl'
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        return None, None
    
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer

model, vectorizer = load_models()

# UI
st.title("🔮 Universal Spam Classifier")
st.markdown("""
This intelligent system detects spam in **any language** by translating content to English before analysis.
Try it with Spanish, French, or any other language!
""")

if model is None or vectorizer is None:
    st.error("Models not found! Please run the training script first.")
    st.stop()

# Tabs for different input methods
tab1, tab2 = st.tabs(["💬 Text Analysis", "📂 File Upload"])

with tab1:
    st.subheader("Analyze Message")
    user_input = st.text_area("Enter your message here (any language):", height=150)
    
    if st.button("Classify Message"):
        if user_input.strip():
            with st.spinner("Translating and analyzing..."):
                try:
                    # Translate to English
                    translated_text = GoogleTranslator(source='auto', target='en').translate(user_input)
                    
                    # Transform and predict
                    input_tfidf = vectorizer.transform([translated_text])
                    prediction = model.predict(input_tfidf)[0]
                    proba = model.predict_proba(input_tfidf)[0]
                    
                    # Display result
                    if prediction == 'spam':
                        st.markdown(f"""
                        <div style="padding: 20px; background-color: rgba(255, 0, 0, 0.2); border-radius: 10px; border: 2px solid red; text-align: center;">
                            <h2 style="color: #ff4d4d; margin:0;">🚨 SPAM DETECTED 🚨</h2>
                            <p style="font-size: 18px; margin-top: 10px;">Confidence: <b>{proba[1]:.2%}</b></p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div style="padding: 20px; background-color: rgba(0, 255, 0, 0.2); border-radius: 10px; border: 2px solid #00ff00; text-align: center;">
                            <h2 style="color: #00ff00; margin:0;">✅ LEGITIMATE MESSAGE (HAM)</h2>
                            <p style="font-size: 18px; margin-top: 10px;">Confidence: <b>{proba[0]:.2%}</b></p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with st.expander("See Translation Logic"):
                        st.write("**Original:**", user_input)
                        st.write("**Translated (English):**", translated_text)
                        
                except Exception as e:
                    st.error(f"Translation/Analysis Error: {e}")
        else:
            st.warning("Please enter some text.")

with tab2:
    st.subheader("Batch Classification (CSV/TXT)")
    uploaded_file = st.file_uploader("Upload file", type=["csv", "txt"])
    
    if uploaded_file is not None:
        try:
            # Read file
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
                # Try to find a text column
                text_col = None
                for col in df.columns:
                    if df[col].dtype == object:
                        text_col = col
                        break
                if not text_col:
                    st.error("Could not find a text column in the CSV.")
                    texts = []
                else:
                    texts = df[text_col].astype(str).tolist()
            else:
                # Assume txt file with one message per line
                stringio = uploaded_file.getvalue().decode("utf-8")
                texts = stringio.splitlines()
            
            if texts:
                st.info(f"Processing {len(texts)} messages... This might take a while due to translation.")
                
                results = []
                progress_bar = st.progress(0)
                
                for i, text in enumerate(texts):
                    try:
                        # Translate first
                        trans = GoogleTranslator(source='auto', target='en').translate(text)
                        # Predict
                        vec = vectorizer.transform([trans])
                        pred = model.predict(vec)[0]
                        results.append({'Original': text, 'Translated': trans, 'Prediction': pred})
                    except:
                        results.append({'Original': text, 'Translated': "Error", 'Prediction': "Error"})
                    
                    progress_bar.progress((i + 1) / len(texts))
                
                results_df = pd.DataFrame(results)
                
                st.write("### Results")
                st.dataframe(results_df)
                
                # Download button
                csv = results_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Results as CSV",
                    data=csv,
                    file_name='spam_classification_results.csv',
                    mime='text/csv',
                )
        except Exception as e:
            st.error(f"Error processing file: {e}")

st.markdown("---")
st.caption("Built with Streamlit, Scikit-learn & Deep Translator")
