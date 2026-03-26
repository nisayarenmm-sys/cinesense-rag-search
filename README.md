# cinesense-rag-search
#  CineSense: Semantik (Anlamsal) Film Arama Motoru

CineSense, kullanıcıların filmleri sadece anahtar kelimelerle değil, **cümlelerin anlamına (semantik)** göre arayabildiği, Vektör Veritabanı ve Doğal Dil İşleme (NLP) teknolojileriyle geliştirilmiş bir arama motorudur.

Klasik veritabanı sorgularının (SQL veya Regex) ötesine geçerek, "uzayda geçen psikolojik gerilim" gibi konseptleri anlar ve arka plandaki IMDb film veri seti üzerinden matematiksel olarak en yakın sonuçları getirir. Bu proje, modern RAG (Retrieval-Augmented Generation) mimarilerinin temelini oluşturan **"Retrieval" (Bilgi Geri Getirme)** aşamasının uçtan uca uygulanmış halidir.

##  Projenin Amacı ve Özellikleri
* **Vektör Tabanlı Arama:** Filmlerin özetleri (plot) `Sentence-Transformers` kullanılarak yüksek boyutlu vektörlere dönüştürülmüş ve benzerlik araması yapılmıştır.
* **Hata Toleransı ve Veri Temizleme:** Veri setindeki eksik değerler (NaN) ve karakter kodlaması (encoding) hataları Pandas ile otomatik olarak temizlenmiştir.
* **Hızlı ve Lokal Çalışma:** Sistem, dışarıdan bir API'ye (örneğin OpenAI) bağımlı kalmadan, modeli lokalde çalıştırarak hızlı sonuç üretir.

##  Kullanılan Teknolojiler
* **Programlama Dili:** Python
* **Vektör Veritabanı:** ChromaDB
* **Embedding Modeli:** `all-MiniLM-L6-v2` (HuggingFace / Sentence Transformers)
* **Veri İşleme:** Pandas
* **Arayüz (UI):** Streamlit *(app.py üzerinden çalıştırıldığında)*

## Sistem Nasıl Çalışıyor?
1. **Veri Hazırlığı:** IMDb veri setinden filmlerin adları ve özetleri çekilir, boş olanlar temizlenir.
2. **Vektörizasyon (Embedding):** Her film özeti, yapay zeka modeli tarafından sayılardan oluşan bir diziye (vektöre) dönüştürülür ve ChromaDB'ye kaydedilir.
3. **Sorgu ve Eşleştirme:** Kullanıcının yazdığı arama metni de anlık olarak vektöre çevrilir. Sistem, vektör uzayında kullanıcının sorgusuna en yakın olan 3 filmi bularak ekrana getirir.

##  Kurulum ve Çalıştırma
Projeyi kendi bilgisayarınızda denemek için:

1. Depoyu klonlayın:
`git clone https://github.com/nisayarenmm-sys/cinesense-rag-search.git`

2. Gerekli kütüphaneleri yükleyin:
`pip install pandas chromadb sentence-transformers streamlit`

3. Terminal (Konsol) üzerinden çalıştırmak için:
`python main.py`

4. Web arayüzü üzerinden çalıştırmak için:
`streamlit run app.py`
