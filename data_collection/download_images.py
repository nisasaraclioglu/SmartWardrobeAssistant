import requests
import os
import csv
import glob

# --- AYARLAR ---
INPUT_DIR = "detayli_veriler"  # CSV dosyalarının olduğu klasör
BASE_DATASET_DIR = "dataset"    # Resimlerin kaydedileceği ana klasör

def tum_gorselleri_indir(girdi_klasoru):
    # Klasördeki tüm CSV dosyalarını bul
    csv_dosyalari = glob.glob(os.path.join(girdi_klasoru, "*.csv"))
    
    if not csv_dosyalari:
        print(f"Hata: '{girdi_klasoru}' klasöründe hiç CSV dosyası bulunamadı!")
        return

    print(f"Toplam {len(csv_dosyalari)} kategori bulundu. İndirme başlıyor...\n")
    
    for csv_yolu in csv_dosyalari:
        # Dosya adından kategoriyi çıkar (örn: "defacto_verileri\tisort.csv" -> "tisort")
        dosya_adi = os.path.basename(csv_yolu)
        kategori_adi = dosya_adi.replace(".csv", "").replace("_DETAYLI", "")
        
        # Bu kategori için dataset altında klasör oluştur
        hedef_klasor = os.path.join(BASE_DATASET_DIR, kategori_adi)
        os.makedirs(hedef_klasor, exist_ok=True)
        
        print(f"{'-'*50}")
        print(f"BAŞLADI: {kategori_adi.upper()} kategorisi indiriliyor...")
        
        # ... (Üst kısımlar aynı: print(f"BAŞLADI: {kategori_adi.upper()}...") vs.)
        
        basarili = 0
        hatali = 0
        zaten_var = 0
        
        # --- GÜNCELLENEN KISIM BAŞLANGICI ---
        satirlar = []
        dosya_okundu = False
        
        # Olası karakter kodlamalarını (encoding) sırayla dene
        denenecek_kodlamalar = ['utf-8-sig', 'cp1254', 'iso-8859-9', 'utf-16']
        
        for kodlama in denenecek_kodlamalar:
            try:
                with open(csv_yolu, mode='r', encoding=kodlama) as f:
                    reader = csv.DictReader(f)
                    # Tüm satırları okuyarak kodlama hatası olup olmadığını test et
                    satirlar = list(reader) 
                dosya_okundu = True
                break  # Hata vermediyse doğru kodlama bulunmuştur, döngüden çık
            except UnicodeDecodeError:
                continue  # Hata verdiyse bir sonraki kodlamayı dene
                
        if not dosya_okundu:
            print(f"  ! HATA: {dosya_adi} okunamadı (Bilinmeyen karakter kodlaması). Bu dosya atlanıyor.")
            continue
            
        # Artık hata almadan okuduğumuz veriler "satirlar" listesinde
        for i, row in enumerate(satirlar):
            # Sütun adı 1. aşamada 'Resim Url', 2. aşamada 'Resim URL' olabilir.
            img_url = row.get('Resim Url') or row.get('Resim URL')
            
            if img_url and img_url != "Yok":
                kayit_yolu = os.path.join(hedef_klasor, f"{kategori_adi}_{i}.jpg")
                
                # Eğer resim zaten indirilmişse atla
                if os.path.exists(kayit_yolu):
                    zaten_var += 1
                    continue
                    
                try:
                    img_data = requests.get(img_url, timeout=10).content
                    with open(kayit_yolu, 'wb') as img_file:
                        img_file.write(img_data)
                    basarili += 1
                    
                    if basarili % 100 == 0:
                        print(f"  -> {basarili} resim indirildi...")
                        
                except Exception as e:
                    print(f"  ! İndirilemedi ({i}. satır): {img_url}")
                    hatali += 1
                    
        # --- GÜNCELLENEN KISIM BİTİŞİ ---

        print(f"BİTTİ: {kategori_adi} -> Yeni İndirilen: {basarili} | Zaten Vardı: {zaten_var} | Hatalı: {hatali}")

print("\n--- RESİM İNDİRME İŞLEMİ BAŞLATILIYOR ---")
tum_gorselleri_indir(INPUT_DIR)
print("\n--- TÜM İŞLEMLER TAMAMLANDI! (Model eğitimine geçebilirsin) ---")