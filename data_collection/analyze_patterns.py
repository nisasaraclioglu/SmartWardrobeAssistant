import pandas as pd
import os
import glob
from collections import defaultdict

# --- AYARLAR ---
KLASORLER = ["detayli_veriler",] 

# Her sütun için benzersiz değerleri (alt başlıkları) tutacağımız sözlük
sutun_degerleri = defaultdict(set)

# İçinde binlerce farklı link veya fiyat olan sütunları analiz etmeye gerek yok, onları atlıyoruz.
ATLANACAK_SUTUNLAR = ["Ürün URL", "Resim URL", "Tüm Resim URLleri", "Resim Url", "Fiyat", "Para Birimi"]

print("Tüm veriler okunuyor ve alt başlıklar toplanıyor. Bu işlem dosya boyutuna göre birkaç saniye sürebilir...\n")

for klasor in KLASORLER:
    if not os.path.exists(klasor):
        continue
        
    dosyalar = glob.glob(os.path.join(klasor, "*.csv")) + glob.glob(os.path.join(klasor, "*.xlsx"))
    
    for dosya_yolu in dosyalar:
        try:
            # Önceki kodda olduğu gibi çift kodlama (encoding) kalkanıyla verileri okuyoruz
            if dosya_yolu.endswith('.csv'):
                try:
                    df = pd.read_csv(dosya_yolu, encoding='utf-8-sig', low_memory=False)
                except UnicodeDecodeError:
                    df = pd.read_csv(dosya_yolu, encoding='windows-1254', low_memory=False)
            else:
                df = pd.read_excel(dosya_yolu)
                
            # Veri çerçevesindeki her bir sütunu tek tek dolaş
            for sutun in df.columns:
                temiz_sutun = str(sutun).strip()
                
                # Eğer sütun atlanacaklar listesindeyse direkt geç
                if temiz_sutun in ATLANACAK_SUTUNLAR:
                    continue
                    
                # Sütundaki boş (NaN) olmayan tüm verileri al
                degerler = df[sutun].dropna().astype(str).tolist()
                
                # Verileri temizle ve kümeye (set) ekle. Küme yapısı aynı olanları otomatik teke düşürür.
                for deger in degerler:
                    temiz_deger = deger.strip()
                    # Anlamsız boşlukları ve "Yok" yazılarını yoksay
                    if temiz_deger and temiz_deger.lower() != "yok":
                        sutun_degerleri[temiz_sutun].add(temiz_deger)
                        
        except Exception as e:
            print(f"  ! Hata ({dosya_yolu}): {e}")

# Analiz sonuçlarını Excel'e aktarılacak tablo (DataFrame) formatına çevir
analiz_listesi = []
for sutun, degerler in sutun_degerleri.items():
    deger_sayisi = len(degerler)
    
    # Ürün isimleri gibi sütunlarda binlerce farklı değer olur.
    # Excel hücre sınırını patlatmamak ve okunaklı olmak için 200'den fazla çeşit varsa kırpıyoruz.
    if deger_sayisi > 200:
        ornek_degerler = ", ".join(sorted(list(degerler))[:50]) + f" ... (Toplam {deger_sayisi} farklı değer olduğu için kırpıldı)"
    else:
        ornek_degerler = ", ".join(sorted(list(degerler)))
        
    analiz_listesi.append({
        "Sütun Başlığı": sutun,
        "Benzersiz Alt Başlık Sayısı": deger_sayisi,
        "İçerdiği Değerler (Kategoriler)": ornek_degerler
    })

sonuc_df = pd.DataFrame(analiz_listesi)

if not sonuc_df.empty:
    # A'dan Z'ye alfabetik sırala
    sonuc_df = sonuc_df.sort_values(by="Sütun Başlığı", ascending=True)
    
    kayit_yolu = "sutun_alt_baslik_analizi.xlsx"
    
    # Pandas ile Excel dosyası oluşturma
    sonuc_df.to_excel(kayit_yolu, index=False)
    
    print(f"{'='*70}")
    print("TARAMA TAMAMLANDI!")
    print(f"-> Analiz '{kayit_yolu}' dosyasına başarıyla kaydedildi.")
    print("Oluşan Excel dosyasını açıp 'Kumaş', 'Desen', 'Tarz' gibi sütunların")
    print("içinde tam olarak nelerin (deri, denim, puantiyeli vb.) olduğunu inceleyebilirsiniz.")
    print(f"{'='*70}")
else:
    print("Hiçbir veri bulunamadı.")