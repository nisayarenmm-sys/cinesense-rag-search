import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
import os

#  AYARLAR 
dosya_adi = "25k IMDb movie Dataset.csv"

print("--- BAŞLIYORUZ ---")
print("1. ADIM: Veri seti okunuyor...")

# Dosya kontrolü
if not os.path.exists(dosya_adi):
    print(f"HATA: '{dosya_adi}' dosyası bulunamadı!")
    exit()

# Veriyi okuma
try:
    df = pd.read_csv(dosya_adi, encoding='utf-8')
except:
    df = pd.read_csv(dosya_adi, encoding='latin-1')

# Sütun isimlerini temizle 
df.columns = df.columns.str.strip()
print("Bulunan Sütunlar:", df.columns.tolist())



title_col = 'movie title' 
plot_col = 'Overview'     


if title_col not in df.columns:
    print(f"HATA: '{title_col}' sütunu bulunamadı! Veri setini kontrol et.")
    exit()

# Veriyi temizle 
df = df.dropna(subset=[plot_col, title_col])
df_small = df.head(1000)

documents = df_small[plot_col].tolist()
metadatas = [{"title": title} for title in df_small[title_col].tolist()]
ids = [str(i) for i in range(len(df_small))]

print(f"\n2. ADIM: {len(documents)} film yapay zekaya öğretiliyor...")
print("(Bu işlem 1-2 dakika sürebilir, lütfen sabırla bekle...)")

# Yapay Zeka Kurulumu
client = chromadb.Client()
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

# Vektör veritabanını oluştur 
try:
    client.delete_collection(name="film_rehberi")
except:
    pass

collection = client.create_collection(name="film_rehberi", embedding_function=sentence_transformer_ef)

collection.add(
    documents=documents,
    metadatas=metadatas,
    ids=ids
)

print("\n Artık soru sorabilirsin.")

# SORU SORMA 
while True:
    print("\n------------------------------------------------")
    print("Örnek: 'war movie', 'romantic comedy', 'space travel'")
    user_query = input("Film konusu ara (Çıkmak için 'q'): ")
    
    if user_query.lower() == 'q':
        break
        
    results = collection.query(query_texts=[user_query], n_results=3)
    
    print("\n--- ÖNERİLEN FİLMLER ---")
    for i in range(len(results['documents'][0])):
        film_adi = results['metadatas'][0][i]['title']
        ozet = results['documents'][0][i]
        print(f" {film_adi}")
        print(f" {ozet[:150]}...\n")
      
