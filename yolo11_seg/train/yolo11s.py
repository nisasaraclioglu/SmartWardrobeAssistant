# pip install ultralytics opencv-python numpy matplotlib torch torchvision

import os
import glob
import cv2
import numpy as np
import hashlib
from ultralytics import YOLO
import torch

DATASET_PATH = "C:\\Users\\n1sa\\Desktop\\SmartWardrobeAssistant\\yolo11_seg\\egitim" 

# --- VERİ SETİ TEMİZLEYİCİ ---
def clean_segmentation_dataset(dataset_path):
    print("🔍 Veri seti hatalı etiketlere karşı taranıyor...")
    removed_count = 0
    for split in ['train', 'valid', 'test']:
        labels_dir = os.path.join(dataset_path, split, 'labels')
        images_dir = os.path.join(dataset_path, split, 'images')

        if not os.path.exists(labels_dir): continue

        for label_file in glob.glob(os.path.join(labels_dir, '*.txt')):
            with open(label_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            is_corrupt = False
            for line in lines:
                if len(line.strip().split()) == 5: 
                    is_corrupt = True
                    break

            if is_corrupt:
                removed_count += 1
                os.remove(label_file)
                base_name = os.path.splitext(os.path.basename(label_file))[0]
                for ext in ['.jpg', '.jpeg', '.png', '.webp']:
                    img_file = os.path.join(images_dir, base_name + ext)
                    if os.path.exists(img_file):
                        os.remove(img_file)
                        break
    return removed_count

# --- KOMBİNASYONLU VERİ ARTIRMA FONKSİYONU ---
def augment_image_and_label(img_path, label_path, save_img_path, save_label_path, aug_type):
    img_array = np.fromfile(img_path, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    
    if img is None: return

    with open(label_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    new_lines = []
    
    if "flip" in aug_type:
        img = cv2.flip(img, 1)
    if "bright_up" in aug_type:
        img = cv2.convertScaleAbs(img, alpha=1.1, beta=25)
    if "bright_down" in aug_type:
        img = cv2.convertScaleAbs(img, alpha=0.9, beta=-25)
    if "blur" in aug_type:
        img = cv2.GaussianBlur(img, (5, 5), 0)

    for line in lines:
        parts = line.strip().split()
        class_id = parts[0]
        coords = [float(x) for x in parts[1:]]
        
        if "flip" in aug_type:
            for i in range(0, len(coords), 2):
                coords[i] = 1.0 - coords[i]
                
        new_line = f"{class_id} " + " ".join([f"{c:.6f}" for c in coords]) + "\n"
        new_lines.append(new_line)

    is_success, im_buf_arr = cv2.imencode(".jpg", img)
    if is_success:
        im_buf_arr.tofile(save_img_path)
        
    with open(save_label_path, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)


# --- AGRESİF ÇOKLU TUR DENGELEME (ALT VE ÜST SINIRLI) ---
def balance_classes_aggressive(dataset_path, min_count=1200, max_count=1500):
    print(f"⚖️ Agresif Dengeleme Başlıyor... Alt Sınır: {min_count} | Üst Sınır: {max_count}")
    train_images_dir = os.path.join(dataset_path, 'train', 'images')
    train_labels_dir = os.path.join(dataset_path, 'train', 'labels')
    
    if not os.path.exists(train_labels_dir):
        print(f"❌ HATA: '{train_labels_dir}' bulunamadı! DATASET_PATH yolunu kontrol et.")
        return
        
    class_counts = {}
    original_images_info = [] 
    
    for label_file in glob.glob(os.path.join(train_labels_dir, '*.txt')):
        if "_aug_" in label_file: continue 
        
        with open(label_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        classes_in_img = set()
        for line in lines:
            cls_id = int(line.split()[0])
            classes_in_img.add(cls_id)
            class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
            
        base_name = os.path.splitext(os.path.basename(label_file))[0]
        original_images_info.append({
            'base_name': base_name,
            'label_file': label_file,
            'classes': classes_in_img
        })

    print(f"📊 İlk Dağılım: {class_counts}")
    if not class_counts:
        print("❌ HATA: Etiket bulunamadı. Veri setinin yolunu yanlış vermiş olabilirsin.")
        return

    aug_operations = [
        "flip", "bright_up", "blur", "bright_down", 
        "flip_bright_up", "flip_blur", "flip_bright_down", "blur_bright_up"
    ]

    for aug_type in aug_operations:
        # Bütün sınıflar hedeflenen alt sınıra ulaştıysa artırmayı durdur
        if all(count >= min_count for count in class_counts.values()):
            break
            
        for info in original_images_info:
            classes = info['classes']
            
            # KURAL 1: Resimdeki etiketlerden en az biri min_count'un altında olmalı (artırmaya ihtiyacı var)
            needs_aug = any(class_counts.get(cls_id, 0) < min_count for cls_id in classes)
            
            # KURAL 2: Resimdeki etiketlerin HİÇBİRİ max_count'a ulaşmamış olmalı (sınırı aşmayı engelle)
            can_aug = all(class_counts.get(cls_id, 0) < max_count for cls_id in classes)
            
            if needs_aug and can_aug:
                base_name = info['base_name']
                label_file = info['label_file']
                
                img_file = None
                for ext in ['.jpg', '.jpeg', '.png', '.webp']:
                    temp_img = os.path.join(train_images_dir, base_name + ext)
                    if os.path.exists(temp_img):
                        img_file = temp_img
                        break
                        
                if not img_file: continue

                if len(base_name) > 150:
                    short_hash = hashlib.md5(base_name.encode()).hexdigest()[:8]
                    safe_base_name = f"{base_name[:100]}_{short_hash}"
                else:
                    safe_base_name = base_name

                new_base = f"{safe_base_name}_aug_{aug_type}"
                new_img_path = os.path.join(train_images_dir, new_base + ".jpg")
                new_label_path = os.path.join(train_labels_dir, new_base + ".txt")
                
                augment_image_and_label(img_file, label_file, new_img_path, new_label_path, aug_type)
                
                # Sayacı güncelle
                for cls_id in classes:
                    class_counts[cls_id] = class_counts.get(cls_id, 0) + 1

    print(f"📈 Artırma Sonrası Dağılım: {class_counts}")
    print("✅ Eksik sınıflar çoğaltıldı, çoklu sınıfların üst sınırı (1500) aşması engellendi!")

# --- ANA İŞLEM AKIŞI VE EĞİTİM ---
if __name__ == '__main__':
    if torch.cuda.is_available():
        print(f"✅ GPU Bulundu! Eğitim hızla ekran kartında ({torch.cuda.get_device_name(0)}) yapılacak.")
    else:
        print("⚠️ DİKKAT: GPU bulunamadı! Eğitim CPU üzerinde çalışacak ve ÇOK YAVAŞ olacaktır.")
        print("Eğer NVIDIA kartın varsa CUDA Toolkit ve PyTorch'un GPU sürümünü kurmalısın.")

    model = YOLO('yolo11s-seg.pt')

    hatali_sayisi = clean_segmentation_dataset(DATASET_PATH)
    print("-" * 50)
    if hatali_sayisi > 0:
        print(f"🚨 DİKKAT: Hatalı toplam {hatali_sayisi} resim silindi.")
    print("-" * 50)

    # Parametreleri güncelledik
    balance_classes_aggressive(DATASET_PATH, min_count=1200, max_count=1500)
    print("-" * 50)

    yaml_path = os.path.join(os.path.abspath(DATASET_PATH), "data.yaml")

    if not os.path.exists(yaml_path):
        print(f"❌ HATA: '{yaml_path}' bulunamadı! Lütfen DATASET_PATH yolunu doğru verdiğinden emin ol.")
    else:
        print("🚀 HIZLANDIRILMIŞ YOLO11 Segmentasyon Eğitimi Başlıyor...")
        results = model.train(
            data = yaml_path,
            epochs = 30,
            imgsz = 640,
            batch = 16, 
            task = 'segment',
            name = 'yolo11_seg_hizli',
            cache = False, 
            workers = 4,   
            mosaic = 1.0,      
            copy_paste = 0.3,  
            mixup = 0.2,       
            degrees = 15.0,    
            fliplr = 0.5,      
            hsv_v = 0.2,       
        )