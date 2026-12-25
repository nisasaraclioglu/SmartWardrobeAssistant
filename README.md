# Smart Wardrobe Assistant

Kıyafet fotoğraflarını analiz edip dijital gardıroba ekleyen ve kombin öneren bitirme projesi.

## Sistem nasıl çalışıyor?

1. **Segmentasyon:** YOLO11s-seg fotoğraftaki kıyafeti bulur, GrabCut maskeyi iyileştirir ve arka plan temizlenir.
2. **Kategori:** ConvNeXt-Tiny tabanlı model kıyafeti 23 kategoriden birine atar (bluz, ceket, etek, bot vb.).
3. **Özellikler:** ResNet50 tabanlı çok görevli model yaka, kol, boy, desen ve materyal gibi özellikleri tahmin eder. Kategoriye uymayan özellikler elenir.
4. **Kombin skoru:** Parçalar ikişer ikişer uyumluluk modeline verilir. Kombinin puanı, model skoru (%60) ile desen, materyal ve kesim gibi uyum kurallarının skoru (%40) birleştirilerek hesaplanır.

Gardırop ve kaydedilen kombinler SQLite veritabanında tutulur.

## Modeller

| Görev | Model | Öne çıkanlar |
|---|---|---|
| Kıyafet segmentasyonu | YOLO11s-seg | Roboflow'da poligonla etiketlenen veri seti, 9 sınıf, 40 epoch, 640 piksel |
| Kategori sınıflandırma | ConvNeXt-Tiny | Genel şekil ve ince detay için iki ayrı başlık, Focal Loss, 384 piksel |
| Özellik çıkarma | ResNet50 | Tek omurga ve her özellik için ayrı başlık, eksik etiketleri maskeleyen Focal Loss |
| Kombin uyumu | Çok katmanlı sinir ağı (MLP) | DINOv2 görsel vektörü, YOLO sınıfı, kategori, özellik ve bağlam alanlarından oluşan 494 boyutlu temsil |

Kategori ve özellik modellerinde önceden eğitilmiş ağırlıklar kullanıldı. İlk 5 epoch'ta omurganın tamamı (ConvNeXt) ya da son bloğu dışındaki kısmı (ResNet50) donduruldu, ardından tüm ağ düşük öğrenme oranıyla eğitildi. Veri %70 eğitim, %15 doğrulama ve %15 test olarak bölündü.

## Sonuçlar

| Model | Ölçüm | Sonuç |
|---|---|---|
| YOLO11s-seg | Maske mAP50 / mAP50-95 (doğrulama) | 0,905 / 0,824 |
| YOLO11s-seg | Kutu mAP50 / mAP50-95 (doğrulama) | 0,908 / 0,856 |
| ConvNeXt-Tiny | 23 kategoride test doğruluğu | **%95,24** |
| Kombin uyum modeli | Parça çiftlerinde doğrulama doğruluğu | %79,3 |

ResNet50 özellik modelinin doğrulama doğruluğu özelliğe göre değişiyor: kol %87, boy %78, ayakkabı %78, desen %72, yaka %62, materyal %60. Bu sonuçlar `convnext_resnet50/` içindeki 10 özellikli eğitime aittir. Uygulamadaki `resnet_feat.pth`, kalıp bilgisini de içeren 11 özellikli ayrı bir sürümdür.

**Kategori modeli, test karmaşıklık matrisi**

![Kategori modelinin karmaşıklık matrisi](convnext_resnet50/training_plots_cat/confusion_matrix.png)

**YOLO11s-seg eğitim grafikleri**

![YOLO eğitim grafikleri](yolo11_seg/results/results.png)

**ResNet50 eğitim grafikleri**

![ResNet50 eğitim grafikleri](convnext_resnet50/training_plots_resnet/ep25.png)

## Bilinen sınırlamalar

- **Kombin modelinin girdisi:** Uygulama modele DINOv2 vektörünü ve kategori olasılıklarını verir. YOLO sınıfı (`upper_body`) ve bağlam (`casual`, `day`) sabittir, özellik alanları ise boş kalır. Yaka, kol ve boy gibi özellikler yalnızca kural skorunda kullanılır.
- **Görüntü boyutu:** Kategori ve özellik modelleri 384 pikselle eğitildi, uygulama görselleri 224 piksele küçültür. Gerçek kullanımdaki doğruluk test sonuçlarından düşük olabilir.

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

İlk çalıştırmada DINOv2 ve hazır omurga ağırlıkları internetten indirilir.

## Veri setleri

Eğitim görselleri ve ürün verileri depoda yer almaz.

- **Segmentasyon:** [Roboflow fashion v14](https://universe.roboflow.com/a-aiobm/fashion-3r211/dataset/14), 3040 görsel, CC BY 4.0. `yolo11_seg/train/fashion-14/` altına indirilir. `yolo11_seg/results/` içindeki sonuçlar aynı veri setinin önceki sürümüyle (v13) alınmıştır.
- **Kategori ve özellik:** 23 kategorilik ürün görselleri `convnext_resnet50/dataset_images/<Kategori>/` altında beklenir. Ürün bilgileri `convnext_resnet50/cat_attr_dataset.csv` dosyasından okunur. Mağazalardan toplanan bu veriler depoda paylaşılmaz; toplama ve temizleme kodları `data_collection/` klasöründedir.

## Ekip

- Hayrunnisa Saraçlıoğlu
- Aslı Yağmur Ozan
- Sema Nur Çat
