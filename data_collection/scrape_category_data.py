from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
import time
import csv
import os

# --- DEFACTO KATEGORİLERİ ---
CATEGORIES = [
    ("etek", "https://www.defacto.com.tr/kadin-etek"),
    ("ceket", "https://www.defacto.com.tr/kadin-ceket"),
    ("mont", "https://www.defacto.com.tr/kadin-mont"),
    ("hırka", "https://www.defacto.com.tr/kadin-hirka"),
    ("kaban", "https://www.defacto.com.tr/kadin-kaban"),
    ("jean", "https://www.defacto.com.tr/kadin-jean"),
    ("şort", "https://www.defacto.com.tr/kadin-sort"),
    ("tulum", "https://www.defacto.com.tr/kadin-tulum"),
    ("trençkot", "https://www.defacto.com.tr/kadin-trenckot"),
    ("eşofman", "https://www.defacto.com.tr/kadin-esofman"),
    ("kazak", "https://www.defacto.com.tr/kadin-kazak"),
]

HEDEF_VERI_SAYISI = 1500  # Her kategori için çekilecek maksimum ürün sayısı

# Selenium Tarayıcı Ayarları
options = Options()
options.add_argument("--start-maximized")
options.add_argument('--disable-blink-features=AutomationControlled')
options.add_experimental_option("excludeSwitches", ["enable-automation"])
options.add_experimental_option('useAutomationExtension', False)

print("Tarayıcı başlatılıyor...")
driver = webdriver.Chrome(options=options)

# Kayıt klasörü
if not os.path.exists('defacto_verileri'):
    os.makedirs('defacto_verileri')

for category_name, base_url in CATEGORIES:
    print(f"\n{'-'*40}")
    print(f"BAŞLATILIYOR: {category_name} (Hedef: {HEDEF_VERI_SAYISI})")
    csv_file = f"defacto_verileri/{category_name}.csv"
    
    page = 1
    item_count = 0  # Bu kategori için çekilen ürün sayacı
    
    with open(csv_file, mode='w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Ürün Adı', 'Resim Url', 'Ürün Url'])
        
        # item_count hedef sayıya ulaşana kadar sayfaları gezmeye devam et
        while item_count < HEDEF_VERI_SAYISI:
            next_url = f"{base_url}?page={page}"
            print(f"[{category_name}] Sayfa {page} taranıyor... (Şu ana kadar çekilen: {item_count})")
            
            driver.get(next_url)
            time.sleep(4) # Sitenin yüklenmesini bekle
            
            # Ürünleri bul
            products = driver.find_elements(By.CSS_SELECTOR, '.product-card')
            
            if not products:
                print(f"UYARI: {category_name} kategorisinde daha fazla ürün kalmadı! (Toplam çekilen: {item_count})")
                break # Ürün bittiyse 1500'i bulamadan döngüyü kırar
                
            for product in products:
                # İç döngüde de 1500'i bulup bulmadığımızı kontrol ediyoruz
                if item_count >= HEDEF_VERI_SAYISI:
                    break
                    
                try:
                    p_link_tag = product.find_element(By.TAG_NAME, 'a')
                    p_url = p_link_tag.get_attribute('href') if p_link_tag else "Yok"
                    
                    # 1. 'find_elements' ile ürün kartındaki TÜM img etiketlerini bul
                    img_tags = product.find_elements(By.TAG_NAME, 'img')
                    
                    p_name = "Bilinmeyen Ürün"
                    img_urls = [] # Resim linklerini tutacağımız liste
                    
                    if img_tags:
                        # Ürün adını ilk resmin 'alt' etiketinden alıyoruz
                        p_name = img_tags[0].get_attribute('alt') or "Bilinmeyen Ürün"
                        
                        # Bütün img etiketlerini döngüye sok
                        for img in img_tags:
                            url = img.get_attribute('data-src') or img.get_attribute('src')
                            
                            if url and url != "Yok":
                                if url.startswith("//"):
                                    url = "https:" + url
                                    
                                # Eğer url listemizde yoksa ekle (Tekrar eden resimleri engellemek için)
                                if url not in img_urls and "http" in url:
                                    img_urls.append(url)
                    
                    # CSV'de tek bir hücreye yazabilmek için linkleri virgülle birleştiriyoruz
                    # Örn: "link1.jpg, link2.jpg, link3.jpg"
                    all_images_str = ", ".join(img_urls)
                    
                    # CSV'ye yaz ve sayacı 1 artır
                    writer.writerow([p_name, all_images_str, p_url])
                    item_count += 1
                    
                except Exception as e:
                    continue
            
            page += 1 # Bir sonraki sayfaya geç

    print(f"BİTTİ: {category_name} klasörü için toplam {item_count} veri kaydedildi.")

print("\n--- TÜM İŞLEMLER BAŞARIYLA TAMAMLANDI! ---")
driver.quit()