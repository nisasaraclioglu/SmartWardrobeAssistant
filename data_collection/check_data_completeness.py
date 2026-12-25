import pandas as pd
import os
import glob
    
# CSV dosyalarının bulunduğu klasör yolu
path = 'defacto_detayli' 
all_files = glob.glob(os.path.join(path, "*.csv"))

# Sonuçları toplamak için bir liste
summary_list = []

print(f"{'Kategori (Dosya Adı)':<40} | {'Satır Sayısı':<15} | {'Doluluk Oranı (%)'}")
print("-" * 80)

for filename in all_files:
    # Geçici/Kilitli dosyaları (.~lock...) atla
    if "~lock" in filename:
        continue
        
    try:
        # Veriyi oku
        df = pd.read_csv(filename)
        
        # Temel bilgiler
        row_count = len(df)
        # Genel doluluk oranı (boş olmayan hücrelerin toplam hücrelere oranı)
        fill_rate = (df.notna().sum().sum() / df.size) * 100 if df.size > 0 else 0
        
        category_name = os.path.basename(filename).replace("_DETAYLI.csv", "")
        
        print(f"{category_name:<40} | {row_count:<15} | %{fill_rate:.2f}")
        
        # Daha detaylı analiz için veriyi sakla
        summary_list.append({
            'Kategori': category_name,
            'Veri Sayısı': row_count,
            'Doluluk Oranı': fill_rate
        })
    except Exception as e:
        print(f"Hata: {filename} okunamadı. Mesaj: {e}")

# İsterseniz sonucu yeni bir Excel/CSV olarak kaydedebilirsiniz
# summary_df = pd.DataFrame(summary_list)
# summary_df.to_csv("kategori_ozeti.csv", index=False)