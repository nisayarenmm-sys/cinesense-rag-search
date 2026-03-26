import streamlit as st
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
import os

# --- 1. SAYFA VE TASARIM AYARLARI ---
st.set_page_config(page_title="CineSense", layout="wide")

st.markdown("""
    <style>
    .stApp {
        background-color: #1a3b3a; 
        color: white;
    }
    
    .main-title {
        text-align: center;
        font-family: 'Trebuchet MS', sans-serif;
        letter-spacing: 8px;
        font-size: 50px;
        font-weight: 300;
        margin-top: 20px;
        margin-bottom: 50px;
    }
    
    .sub-text {
        font-size: 20px;
        font-weight: bold;
        margin-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# --- 2. VERİ VE YAPAY ZEKA ---
@st.cache_data
def load_data():
    dosya_adi = "25k IMDb movie Dataset.csv"
    if not os.path.exists(dosya_adi):
        return None
    try:
        df = pd.read_csv(dosya_adi, encoding='utf-8')
    except:
        df = pd.read_csv(dosya_adi, encoding='latin-1')
    
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=['Overview', 'movie title'])
    return df.head(1000)

@st.cache_resource
def setup_chromadb(_df):
    client = chromadb.Client()
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    
    try:
        client.delete_collection(name="film_rehberi")
    except:
        pass
        
    collection = client.create_collection(name="film_rehberi", embedding_function=sentence_transformer_ef)
    
    documents = _df['Overview'].tolist()
    metadatas = [{"title": title} for title in _df['movie title'].tolist()]
    ids = [str(i) for i in range(len(_df))]
    
    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    return collection

# --- 3. ARAYÜZÜN OLUŞTURULMASI ---

st.markdown("<div class='main-title'>C İ N E S E N S E</div>", unsafe_allow_html=True)

df = load_data()
if df is None:
    st.error("HATA: CSV dosyası bulunamadı. Lütfen dosyanın klasörde olduğundan emin ol.")
    st.stop()

with st.spinner("CineSense film arşivini hazırlıyor (Bu işlem ilk açılışta 1-2 dakika sürebilir)..."):
    collection = setup_chromadb(df)


# --- TASARIM 1: ARAMA EKRANI ---
st.markdown("<div class='sub-text'>Hadi Film Bulalım!</div>", unsafe_allow_html=True)
user_query = st.text_input("", placeholder="Aklındaki film konusunu yaz (Örn: war movie, space travel...)")


# --- TASARIM 2: SONUÇ EKRANI ---
if user_query:
    st.write("---")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("<div class='sub-text'>Sana Uygun Filmlere<br>Bi Bak Bakalım</div>", unsafe_allow_html=True)
        
    with col2:
        results = collection.query(query_texts=[user_query], n_results=3)
        
        for i in range(len(results['documents'][0])):
            film_adi = results['metadatas'][0][i]['title']
            ozet = results['documents'][0][i]
            
            with st.expander(f"🎬 {film_adi}", expanded=True):
                st.write(ozet)