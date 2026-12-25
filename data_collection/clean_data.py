import pandas as pd
import numpy as np
import os
import glob
import re

# --- AYARLAR ---
KLASORLER = ["detayli_veriler"] 
CIKTI_DOSYASI = "YAPAY_ZEKA_TEMIZ_VERISETI.csv"

ATILACAK_SUTUNLAR = [
    'Ana Kumas I?rigi', 'Ana Kumas', '24', 'Ana Kumas Içerigi', 'Ana Kumaş İçeriği', 'Model_Kumas', 
    'Astar Bilgisi', 'Teknik Özellik', 'Kalinlik', 'Kalınlık', 'Kumas Kalinlik Bilgisi', 'Triko Kalinligi', 
    'Marka', 'Markalar', 'Menşei', 'Numune Bedeni', 'Ürün Kodu', 'Kargo', 'ücretsizdir.', 
    'Cinsiyet', 'Kullanım Alanı', 'Yaşam Tarzı', 'Fonksiyonel Özellik', 'Ürün Ebat', 'Yıkama Detayı', 'Yirtik Detayi',
    'Ayakkabı Kapanma Şekli', 'Ayakkabı Taban Özelliği', 'Burun Şekli', 'Topuk Yüksekliği', 'Topuk Şekli',
    'Dis Giyim Ürün Grubu', 'Ürün Grubu', 'Ürün Tipi' 
]

BIRLESTIRME_HARITASI = {
    'Nihai_Ürün_İsmi': ['Ürün Adi', 'Ürün Adı'],
    'Nihai_Ürün_URL': ['Ürün Url', 'Ürün URL'],
    'Nihai_Resim_URL': ['Resim Url', 'Resim URL'],
    'Nihai_Kalıp': ['Kalip', 'Kalıp'],
    'Nihai_Kumaş_Dokusu': ['Kumas', 'Kumaş'],
    'Nihai_Yaka_Tipi': ['Model_Yaka', 'Yaka'],
    'Nihai_Ürün_Boyu': ['Uzunluk', 'Ürün Boyu'],
    'Nihai_Bel_Tipi': ['Bel Detayi', 'Bel Detayı', 'Model_Bel'],
    'Nihai_Paça_Tipi': ['Model_Paca', 'Paça Detay'],
    'Nihai_Kapanma_Şekli': ['Kapama Detayi', 'Kapama Detayı'],
    'Nihai_Cep_Detayı': ['Cep ve Fermuar Detayi', 'Cep ve Fermuar Detayı']
}

tum_veriler = []

for klasor in KLASORLER:
    if not os.path.exists(klasor): continue
    
    csv_dosyalari = glob.glob(os.path.join(klasor, "*.csv"))
    for dosya in csv_dosyalari:
        try:
            try:
                df_temp = pd.read_csv(dosya, encoding='utf-8-sig', low_memory=False)
            except UnicodeDecodeError:
                df_temp = pd.read_csv(dosya, encoding='windows-1254', low_memory=False)
                
            df_temp.columns = df_temp.columns.str.strip()
            
            dosya_adi = os.path.basename(dosya)
            kategori_ismi = dosya_adi.lower().replace("_detayli", "").replace(".csv", "").replace("lcw_", "").replace("defacto_", "").strip()
            df_temp['Nihai_Kategori'] = kategori_ismi.capitalize()
            
            tum_veriler.append(df_temp)
        except Exception as e:
            pass

df = pd.concat(tum_veriler, ignore_index=True)
baslangic_satir_sayisi = len(df)
print(f"\n📊 1. ADIM: Tüm dosyalardaki HAM satır sayısı: {baslangic_satir_sayisi}")

# --- BİRLEŞTİRME ---
for yeni_sutun, eski_sutunlar in BIRLESTIRME_HARITASI.items():
    mevcut_sutunlar = [s for s in eski_sutunlar if s in df.columns]
    if mevcut_sutunlar:
        df[yeni_sutun] = df[mevcut_sutunlar].bfill(axis=1).iloc[:, 0]

# --- KOL AYRIŞTIRMA ---
if 'Kol Boyu' in df.columns: df['Nihai_Kol_Boyu'] = df['Kol Boyu']
else: df['Nihai_Kol_Boyu'] = np.nan

df['Nihai_Kol_Detayi'] = np.nan
kol_detayi_sutunlari = [s for s in ['Kol Detayi', 'Kol Detayı'] if s in df.columns]
if kol_detayi_sutunlari: df['Nihai_Kol_Detayi'] = df[kol_detayi_sutunlari].bfill(axis=1).iloc[:, 0]

if 'Model_Kol' in df.columns:
    boy_filtresi = df['Model_Kol'].str.contains('kısa|kisa|uzun|kolsuz|yarım|yarim|truvakar|sıfır|askılı|askili', flags=re.IGNORECASE, na=False)
    df.loc[boy_filtresi & df['Nihai_Kol_Boyu'].isna(), 'Nihai_Kol_Boyu'] = df.loc[boy_filtresi, 'Model_Kol']
    
    detay_filtresi = df['Model_Kol'].str.contains('balon|yarasa|ispanyol|büzgülü|açık omuz|düşük|geniş|kelebek', flags=re.IGNORECASE, na=False)
    df.loc[detay_filtresi & df['Nihai_Kol_Detayi'].isna(), 'Nihai_Kol_Detayi'] = df.loc[detay_filtresi, 'Model_Kol']

# --- ÇÖPE ATMA ---
silinecek_sutunlar_mevcut = [s for s in ATILACAK_SUTUNLAR if s in df.columns]
for eski_liste in BIRLESTIRME_HARITASI.values():
    silinecek_sutunlar_mevcut.extend([s for s in eski_liste if s in df.columns])
silinecek_sutunlar_mevcut.extend([s for s in ['Kol Boyu', 'Kol Detayi', 'Kol Detayı', 'Model_Kol'] if s in df.columns])

df = df.drop(columns=silinecek_sutunlar_mevcut, errors='ignore')

# --- ŞEFFAF SİLME VE KORUMA RAPORU ---
# 1. SADECE İSMİ VEYA ÜRÜN LİNKİ OLMAYANLARI SİL (Resim URL şartı kaldırıldı!)
df_temiz_1 = df.dropna(subset=['Nihai_Ürün_İsmi', 'Nihai_Ürün_URL'])
bozuk_silinen = len(df) - len(df_temiz_1)
print(f"🗑️ 2. ADIM: Ürün İsmi veya Ürün Linki olmayan bozuk veriler silindi: -{bozuk_silinen} adet")

# 2. AYNI LİNKİ (URL) İKİ KERE ÇEKMİŞSEK TEMİZLE
df_temiz_2 = df_temiz_1.drop_duplicates(subset=['Nihai_Ürün_URL'])

# 3. KORUMA ALANI VE RESİM KOPYASI TEMİZLİĞİ
# Resim URL'si olanlar ile olmayanları (NaN) ayırıyoruz
resimli_kisim = df_temiz_2.dropna(subset=['Nihai_Resim_URL'])
resimsiz_kisim = df_temiz_2[df_temiz_2['Nihai_Resim_URL'].isna()]

# Sadece resimli olanların kendi içindeki beden/kopya kirliliğini siliyoruz
resimli_temiz = resimli_kisim.drop_duplicates(subset=['Nihai_Resim_URL'])

# Temizlenmiş resimliler ile resimsizleri (koruduklarımızı) tekrar birleştiriyoruz
df_son = pd.concat([resimli_temiz, resimsiz_kisim], ignore_index=True)

kopya_silinen = len(df_temiz_1) - len(df_son)
print(f"🗑️ 3. ADIM: Aynı resmi veya linki kullanan kopyalar (Bedenler vb.) silindi: -{kopya_silinen} adet")
print(f"🛡️ BİLGİ: Henüz resmi çekilmemiş ama Ürün Linki olan {len(resimsiz_kisim)} adet ürün korumaya alındı!")

df = df_son

# Sütunları düzenle
ana_sutunlar = ['Nihai_Ürün_İsmi', 'Nihai_Ürün_URL', 'Nihai_Resim_URL', 'Nihai_Kategori']
diger_sutunlar = sorted([c for c in df.columns if c not in ana_sutunlar])
df = df[ana_sutunlar + diger_sutunlar]

df.to_csv(CIKTI_DOSYASI, index=False, encoding='utf-8-sig')

print(f"\n{'='*50}")
print(f"MÜKEMMEL VERİ SETİ HAZIR: {CIKTI_DOSYASI}")
print(f"✅ GERÇEK MODEL EĞİTİM VERİSİ (Kalan Net Sayı): {len(df)}")
print(f"{'='*50}")