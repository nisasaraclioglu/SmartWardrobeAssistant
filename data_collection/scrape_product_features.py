from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from bs4 import BeautifulSoup
import time
import csv
import os
import glob

# --- AYARLAR ---
INPUT_DIR = "defacto_verileri"
OUTPUT_DIR = "detayli_veriler"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

options = Options()
options.add_argument("--start-maximized")
options.add_argument('--disable-blink-features=AutomationControlled')
options.add_experimental_option("excludeSwitches", ["enable-automation"])
options.add_experimental_option('useAutomationExtension', False)
options.add_argument("--log-level=3") 

print("Tarayıcı başlatılıyor...")
driver = webdriver.Chrome(options=options)

all_csv_files = glob.glob(os.path.join(INPUT_DIR, "*.csv"))

if not all_csv_files:
    print(f"Hata: '{INPUT_DIR}' klasöründe hiç CSV dosyası bulunamadı!")
else:
    print(f"Toplam {len(all_csv_files)} adet kategori dosyası bulundu. Çekim başlıyor...\n")
    
    for input_file in all_csv_files:
        filename = os.path.basename(input_file)
        output_file = os.path.join(OUTPUT_DIR, filename.replace(".csv", "_DETAYLI.csv"))
        
        print(f"\n{'='*60}")
        print(f"DOSYA BAŞLADI: {filename}")
        
        # --- HAFIZA (KALDIĞI YERDEN DEVAM ETME) KONTROLÜ ---
        data_to_save = []
        all_keys = set(["Ürün Adı", "Ürün URL", "Resim URL"])
        cekilmis_urller = set()
        
        if os.path.exists(output_file):
            try:
                with open(output_file, mode='r', encoding='utf-8-sig') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        data_to_save.append(row)
                        if row.get("Ürün URL"):
                            cekilmis_urller.add(row["Ürün URL"])
                        all_keys.update(row.keys())
                print(f"-> {len(cekilmis_urller)} adet veri zaten çekilmiş, atlanarak devam ediliyor...")
            except Exception as e:
                print(f"-> Önceki dosya okunamadı, baştan başlanıyor. ({e})")

        with open(input_file, mode='r', encoding='utf-8-sig') as f:
            links = list(csv.DictReader(f))
            
        for index, item in enumerate(links, 1):
            url = item.get('Ürün Url', 'Yok')
            eski_name = item.get('Ürün Adı', 'Bilinmiyor')
            resim_url = item.get('Resim Url', 'Yok')
            
            if url == "Yok" or not url: 
                continue
            
            if url in cekilmis_urller:
                print(f"[{index}/{len(links)}] ⏭️ Atlandı (Zaten var): {eski_name[:40]}...")
                continue
            
            try:
                driver.get(url)
                feature_dict = {"Ürün URL": url, "Resim URL": resim_url, "Ürün Adı": eski_name}
                
                # --- A PLANI: JSON (Insider Object) ARAMASI ---
                insider_data = None
                for _ in range(4):
                    js_kodu = "return typeof window.insider_object !== 'undefined' ? window.insider_object : null;"
                    insider_data = driver.execute_script(js_kodu)
                    if insider_data and 'product' in insider_data:
                        break
                    time.sleep(1)
                
                if insider_data and 'product' in insider_data:
                    p_data = insider_data['product']
                    feature_dict["Ürün Adı"] = p_data.get('name', eski_name)
                    
                    for i, cat in enumerate(p_data.get('taxonomy', [])):
                        sutun = f"Kategori_{i+1}"
                        feature_dict[sutun] = cat
                        all_keys.add(sutun)
                        
                    custom = p_data.get('custom', {})
                    if 'renk' in custom: feature_dict["Renk"] = custom['renk']; all_keys.add("Renk")
                    if 'beden' in custom: feature_dict["Beden"] = custom['beden']; all_keys.add("Beden")
                    
                    print(f"[{index}/{len(links)}] ⚡ JSON ile çekildi: {feature_dict['Ürün Adı'][:40]}...")

                # --- B PLANI: TIKLAMALI HTML (BeautifulSoup) YEDEK SİSTEMİ ---
                else:
                    # 1. ADIM: "Ürün Bilgileri" sekmesini bul ve anında tıkla
                    try:
                        olasi_sekmeler = driver.find_elements(By.XPATH, "//*[contains(text(), 'Ürün')]")
                        for sekme in olasi_sekmeler:
                            metin = sekme.text.lower()
                            if "bilgileri" in metin or "özellikleri" in metin:
                                driver.execute_script("arguments[0].click();", sekme)
                        # BEKLEME SÜRESİ TAMAMEN KALDIRILDI!
                    except Exception as e:
                        pass 
                        
                    # 2. ADIM: Beklemeden hemen HTML'i çek ve topla
                    soup = BeautifulSoup(driver.page_source, 'html.parser')
                    h1_tag = soup.find('h1')
                    
                    if not h1_tag:
                        print(f"[{index}/{len(links)}] ❌ Ürün bulunamadı (Stok bitmiş veya yönlendirilmiş)")
                        continue
                        
                    feature_dict["Ürün Adı"] = h1_tag.get_text(strip=True)
                    
                    for li in soup.find_all('li'):
                        metin = li.get_text(strip=True)
                        if len(metin) < 60 and (':' in metin or li.find('strong') or li.find('b')):
                            strong_tag = li.find('strong') or li.find('b')
                            if strong_tag:
                                key = strong_tag.get_text(strip=True).replace(':', '')
                                value = metin.replace(strong_tag.get_text(strip=True), "").replace(':', '').strip()
                                if key and value: 
                                    feature_dict[key] = value
                                    all_keys.add(key)
                            elif ':' in metin:
                                parcalar = metin.split(':', 1)
                                key = parcalar[0].strip()
                                value = parcalar[1].strip()
                                if key and value:
                                    feature_dict[key] = value
                                    all_keys.add(key)
                                    
                    print(f"[{index}/{len(links)}] 🛡️ HTML ile kurtarıldı: {feature_dict['Ürün Adı'][:40]}...")
                
                # --- KAYDETME AŞAMASI ---
                data_to_save.append(feature_dict)
                cekilmis_urller.add(url) 
                
                fieldnames = sorted(list(all_keys))
                for baslik in ["Ürün Adı", "Ürün URL", "Resim URL"]:
                    if baslik in fieldnames: fieldnames.remove(baslik)
                fieldnames = ["Ürün Adı", "Ürün URL", "Resim URL"] + fieldnames
                
                try:
                    with open(output_file, mode='w', encoding='utf-8-sig', newline='') as f:
                        writer = csv.DictWriter(f, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(data_to_save)
                except PermissionError:
                    pass 
                
            except Exception as e:
                print(f"  ! Hata: {url} ({e})")

        print(f"-> {filename} işlemleri bitti.")

print("\n--- İŞLEM BAŞARIYLA TAMAMLANDI ---")
driver.quit()