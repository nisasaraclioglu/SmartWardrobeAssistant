# Smart Wardrobe Assistant

Kıyafet fotoğraflarını analiz edip dijital gardıroba ekleyen ve kombin öneren bitirme projesi.

## Klasörler

| Klasör | İçerik |
|---|---|
| `app/` | Flask sunucusu (`server.py`) ve web arayüzü (`wardrobe-ai.html`) |
| `convnext_resnet50/` | Kategori (ConvNeXt-Tiny) ve özellik (ResNet50) modellerinin eğitim kodları ve grafikleri |
| `yolo11_seg/` | YOLO11 segmentasyon modelinin eğitim kodu ve sonuçları |
| `data_collection/` | Ürün verisi toplama, temizleme ve analiz kodları |

## Kurulum

1. Bağımlılıkları kurun:

   ```
   pip install -r app/requirements.txt
   ```

2. Model dosyaları boyutları nedeniyle depoda yer almaz. Bu deponun **Releases** sayfasından indirip `app/models/` klasörüne koyun:

   | Dosya | Boyut | Görevi |
   |---|---|---|
   | `yolo_fashion.pt` | 20 MB | Kıyafet segmentasyonu |
   | `convnext_cat.pth` | 108 MB | Kategori sınıflandırma |
   | `resnet_feat.pth` | 135 MB | Özellik çıkarma |
   | `kombin_uyum_fusion_modeli.pt` | 10 MB | Kombin uyum skoru |
   | `kombin_fusion_veritabani.pkl` | 396 MB | Kombin veritabanı |

3. Sunucuyu `app` klasörünün içinden başlatın:

   ```
   cd app
   python server.py
   ```

4. `app/wardrobe-ai.html` dosyasını tarayıcıda açın. Arayüz `http://localhost:5000` adresindeki sunucuya bağlanır.

## Veri setleri

Eğitim görselleri ve ürün verileri depoda yer almaz.

- **Segmentasyon:** [Roboflow fashion v14](https://universe.roboflow.com/a-aiobm/fashion-3r211/dataset/14), 3040 görsel, CC BY 4.0. `yolo11_seg/train/fashion-14/` altına indirilir.
- **Kategori ve özellik:** 23 kategorilik ürün görselleri `convnext_resnet50/dataset_images/<Kategori>/` altında beklenir. Ürün bilgileri `convnext_resnet50/cat_attr_dataset.csv` dosyasından okunur. Mağazalardan toplanan bu veriler depoda paylaşılmaz; toplama ve temizleme kodları `data_collection/` klasöründedir.

## Ekip

- [Hayrunnisa Saraçlıoğlu](https://github.com/nisasaraclioglu)
- Aslı Yağmur Ozan
- Sema Nur Çat
