# -*- coding: utf-8 -*-
"""
╔═══════════════════════════════════════════════════════════════════════╗
║  FASHION RESNET50 — KATEGORİ + ÖZELLİK EĞİTİMİ                        ║
║                                                                       ║
║  Çalıştırmadan önce:                                                  ║
║    • best_model_cat.pth mevcut olmalı (kategori modeli)                    ║
║    • cat_attr_dataset.csv kullan                                      ║
║    • dataset_images dizini mevcut olmalı                                 ║
║                                                                       ║
║  Kullanım:                                                            ║
║    python train_resnet_features.py                                    ║
║                                                                       ║
║  Çıktı:                                                               ║
║    • best_model_resnet.pth                                            ║
╚═══════════════════════════════════════════════════════════════════════╝
"""

import os, random, platform, time
from collections import defaultdict, Counter
from multiprocessing import freeze_support

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report

from PIL import Image, ImageOps
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────
# 1. AYARLAR
# ─────────────────────────────────────────────────────────────────────
CSV_PATH       = 'cat_attr_dataset.csv'
IMG_DIR        = 'dataset_images'
CAT_CKPT_PATH  = 'best_model_cat.pth'        # kategori modeli
CKPT_PATH      = 'best_model_resnet.pth'
PLOT_DIR       = 'training_plots_resnet'
DEVICE         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE     = 8
EPOCHS         = 25
LEARNING_RATE  = 1e-4
ACCUM_STEPS    = 4        # efektif batch = 32
SEED           = 42
EARLY_STOP_PAT = 8
IMG_SIZE       = 384

torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
os.makedirs(PLOT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────
# 2. ÖZELLİK TANIMI
# ─────────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    'Bel', 'Boy', 'Kapama', 'Kol', 'Paca', 
    'Stil', 'Yaka', 'Desen', 'Materyal', 'Ayakkabi',
]

def clean_val(v):
    if v is None: return None
    s = str(v).split(',')[0].strip()
    return None if s in ('', '-1', 'nan', 'NaN', 'None') else s


# ─────────────────────────────────────────────────────────────────────
# 3. TRANSFORMLAR
# ─────────────────────────────────────────────────────────────────────
class SquarePad:
    def __init__(self, size=IMG_SIZE):
        self.size = size
    def __call__(self, img):
        w, h = img.size
        scale = self.size / max(w, h)
        nw, nh = int(w * scale), int(h * scale)
        img = img.resize((nw, nh), Image.BICUBIC)
        dw, dh = self.size - nw, self.size - nh
        return ImageOps.expand(img, (dw//2, dh//2, dw-dw//2, dh-dh//2), fill=(255,255,255))

_norm = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])

train_tf = transforms.Compose([
    SquarePad(),
    transforms.RandomHorizontalFlip(0.5),
    transforms.ColorJitter(0.2, 0.2, 0.1),
    transforms.ToTensor(), _norm,
])
heavy_tf = transforms.Compose([
    SquarePad(),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(0.3, 0.3, 0.2),
    transforms.ToTensor(), _norm,
])
eval_tf = transforms.Compose([SquarePad(), transforms.ToTensor(), _norm])


# ─────────────────────────────────────────────────────────────────────
# 4. CSV HAZIRLAMA
# ─────────────────────────────────────────────────────────────────────
def load_csv(path):
    df = None
    for enc in ['utf-8-sig', 'utf-8', 'latin1', 'ISO-8859-9']:
        try:
            df = pd.read_csv(path, encoding=enc)
            df.columns = [c.strip().lstrip('\ufeff') for c in df.columns]
            print(f"  CSV okundu ({enc}) — {len(df)} satır")
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise ValueError("CSV okunamadı.")

    cat_col = next((c for c in ['Nihai_Kategori','Nihai_Ürün_Kategorisi','kategori']
                    if c in df.columns), None)
    if cat_col is None:
        raise ValueError(f"Kategori sütunu bulunamadı: {list(df.columns)}")

    df['ana_kategori'] = df[cat_col].str.strip()
    df['product_id']   = df['Urun_ID'].astype(str)

    # Özellik sütunlarını temizle
    for col in FEATURE_COLS:
        if col in df.columns:
            df[col] = df[col].apply(clean_val)
        else:
            df[col] = None

    cats         = sorted(df['ana_kategori'].dropna().unique())
    class_to_idx = {c: i for i, c in enumerate(cats)}

    feat_classes = {}
    for col in FEATURE_COLS:
        vals = sorted(df[col].dropna().unique())
        feat_classes[col] = vals  # liste olarak tut (checkpoint için)

    feat_to_idx = {col: {v: i for i, v in enumerate(feat_classes[col])}
                   for col in FEATURE_COLS}

    print(f"  {len(cats)} kategori")
    print("  Özellik doluluk:")
    for col in FEATURE_COLS:
        n   = df[col].notna().sum()
        pct = 100 * n / len(df)
        nc  = len(feat_classes[col])
        print(f"    {col:<34}: {n:>5} örnek (%{pct:.1f}) — {nc} sınıf")

    return df, class_to_idx, feat_to_idx, feat_classes


# ─────────────────────────────────────────────────────────────────────
# 5. GÖRSEL BULMA
# ─────────────────────────────────────────────────────────────────────
def find_image(img_dir, pid, cat):
    pid = os.path.splitext(str(pid))[0]
    for suf in ['_1','_0','_2','_3','_4','_5']:
        for ext in ['.jpg','.jpeg','.png']:
            p = os.path.join(img_dir, cat, f"{pid}{suf}{ext}")
            if os.path.exists(p): return p
    return None


# ─────────────────────────────────────────────────────────────────────
# 6. DATASET
# ─────────────────────────────────────────────────────────────────────
class FashionDataset(Dataset):
    def __init__(self, df, img_dir, class_to_idx, feat_to_idx,
                 indices, transform, minority_cats=None):
        self.feat_to_idx    = feat_to_idx
        self.transform      = transform
        self.minority_cats  = minority_cats or set()
        self.paths, self.cats, self.rows = [], [], []
        skipped = 0
        for i in indices:
            row = df.iloc[i]
            cat = row.get('ana_kategori', '')
            if not cat or cat not in class_to_idx:
                skipped += 1; continue
            path = find_image(img_dir, row['product_id'], cat)
            if path is None:
                skipped += 1; continue
            self.paths.append(path)
            self.cats.append(cat)
            self.rows.append(row)
        self.class_to_idx = class_to_idx
        print(f"    {len(self.paths)} görsel | {skipped} atlandı")

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        if self.cats[idx] in self.minority_cats:
            img = heavy_tf(img)
        else:
            img = self.transform(img)

        cat_label = self.class_to_idx[self.cats[idx]]
        feat_labels = []
        for col in FEATURE_COLS:
            val = self.rows[idx].get(col)
            val = clean_val(val)
            if val and val in self.feat_to_idx.get(col, {}):
                feat_labels.append(self.feat_to_idx[col][val])
            else:
                feat_labels.append(-1)

        return img, cat_label, torch.tensor(feat_labels, dtype=torch.long)

    def get_cat_labels(self):
        return [self.class_to_idx[c] for c in self.cats]


def collate_fn(batch):
    imgs   = torch.stack([b[0] for b in batch])
    cats   = torch.tensor([b[1] for b in batch], dtype=torch.long)
    feats  = torch.stack([b[2] for b in batch])
    return imgs, cats, feats


# ─────────────────────────────────────────────────────────────────────
# 7. MODEL
# ─────────────────────────────────────────────────────────────────────
class CategoryResNet(nn.Module):
    def __init__(self, num_cat):
        super().__init__()
        bb = models.resnet50(weights=None)
        bb.fc = nn.Identity()
        self.backbone = bb
        self.head = nn.Linear(2048, num_cat)
    def forward(self, x):
        return self.head(self.backbone(x))


class FeatureResNet(nn.Module):
    def __init__(self, backbone, num_categories, feat_num_classes):
        super().__init__()
        self.backbone = backbone
        self.cat_head = nn.Linear(2048, num_categories)

        self.feat_heads = nn.ModuleList()
        for n in feat_num_classes:
            if n <= 5:
                # Az sınıflı özellikler için basit head
                self.feat_heads.append(nn.Sequential(
                    nn.Linear(2048, 256), nn.ReLU(), nn.Dropout(0.3),
                    nn.Linear(256, n)
                ))
            else:
                # Çok sınıflı özellikler için derin head
                self.feat_heads.append(nn.Sequential(
                    nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(0.4),
                    nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
                    nn.Linear(256, n)
                ))

    def forward(self, x):
        f = self.backbone(x)
        cat_logits  = self.cat_head(f)
        feat_logits = [h(f) for h in self.feat_heads]
        return cat_logits, feat_logits


# ─────────────────────────────────────────────────────────────────────
# 8. FOCAL LOSS
# ─────────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma; self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, inp, tgt):
        mask = tgt != -1
        if mask.sum() == 0:
            return torch.zeros(1, device=inp.device, requires_grad=True).squeeze()
        w  = self.weight.to(inp.dtype) if self.weight is not None else None
        ce = F.cross_entropy(inp[mask], tgt[mask], weight=w,
                             label_smoothing=self.label_smoothing, reduction='mean')
        pt = torch.exp(-ce).clamp(1e-8, 1.0)
        return ((1 - pt) ** self.gamma) * ce


# ─────────────────────────────────────────────────────────────────────
# 9. CHECKPOINT
# ─────────────────────────────────────────────────────────────────────
def save_checkpoint(model, class_to_idx, feat_to_idx, feat_classes,
                    feat_num_classes, path=CKPT_PATH):
    raw = model._orig_mod if hasattr(model, '_orig_mod') else model
    torch.save({
        'model_state':      raw.state_dict(),
        'class_to_idx':     class_to_idx,
        'idx_to_class':     {v: k for k, v in class_to_idx.items()},
        'feat_cols':        FEATURE_COLS,
        'feat_classes':     feat_classes,   # col -> list of class names
        'feat_to_idx':      feat_to_idx,
        'feat_num_classes': feat_num_classes,
        'num_categories':   len(class_to_idx),
    }, path)
    print(f"    💾 {path}")


def load_checkpoint(path=CKPT_PATH, device=None):
    device = device or torch.device('cpu')
    ck     = torch.load(path, map_location=device, weights_only=False)
    nc     = ck['num_categories']
    cat_m  = CategoryResNet(nc).to(device)
    model  = FeatureResNet(cat_m.backbone, nc, ck['feat_num_classes']).to(device)
    model.load_state_dict(ck['model_state'])
    return model, ck['class_to_idx'], ck['idx_to_class'], ck['feat_to_idx'], ck['feat_classes']


# ─────────────────────────────────────────────────────────────────────
# 10. GRAFİKLER
# ─────────────────────────────────────────────────────────────────────
def plot_epoch(history, cat_correct, cat_total, feat_correct, feat_total,
               idx_to_class, epoch):
    ep = history['epoch']
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    axes[0].plot(ep, history['train_loss'], 'o-', color='#4C72B0', label='Train')
    axes[0].plot(ep, history['val_loss'],   's-', color='#DD8452', label='Val')
    axes[0].set_title('Loss'); axes[0].legend(); axes[0].grid(True, alpha=0.4)

    axes[1].plot(ep, history['cat_acc'], '^-', color='#55A868')
    axes[1].set_ylim(0, 100); axes[1].set_title('Kategori Val Acc')
    axes[1].grid(True, alpha=0.4)

    cols  = sorted(feat_correct)
    accs  = [100*feat_correct[c]/feat_total[c] if feat_total.get(c,0) else 0 for c in cols]
    colors = ['#55A868' if a>=70 else '#DD8452' if a>=40 else '#C44E52' for a in accs]
    axes[2].bar(range(len(cols)), accs, color=colors)
    axes[2].set_xticks(range(len(cols)))
    short = [c[:8] for c in cols]
    axes[2].set_xticklabels(short, rotation=30, ha='right', fontsize=7)
    axes[2].set_ylim(0, 110); axes[2].set_title(f'Ep{epoch} Özellik Acc')
    axes[2].axhline(70, color='green', linestyle='--', alpha=0.5)
    axes[2].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f'ep{epoch:02d}.png'), dpi=100)
    plt.close(fig)


def plot_confusion(all_true, all_preds, idx_to_class, acc):
    names = [idx_to_class[i] for i in range(len(idx_to_class))]
    cm    = confusion_matrix(all_true, all_preds)
    n     = len(names)
    fig, ax = plt.subplots(figsize=(max(10, n*0.8), max(8, n*0.7)))
    im = ax.imshow(cm, cmap='Blues')
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(n)); ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel('Tahmin'); ax.set_ylabel('Gerçek')
    ax.set_title(f'Confusion Matrix — %{acc:.2f}')
    thresh = cm.max() / 2
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center',
                    color='white' if cm[i,j]>thresh else 'black', fontsize=7)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, 'confusion_matrix.png')
    plt.savefig(path, dpi=130); plt.close(fig)
    print(f"  Confusion matrix → {path}")


# ─────────────────────────────────────────────────────────────────────
# 11. ANA EĞİTİM
# ─────────────────────────────────────────────────────────────────────
def run_all():
    print("=" * 65)
    print("  FASHION RESNET50 — KATEGORİ + ÖZELLİK EĞİTİMİ")
    print("=" * 65)

    print("\n[1] CSV hazırlanıyor...")
    df, class_to_idx, feat_to_idx, feat_classes = load_csv(CSV_PATH)
    idx_to_class     = {v: k for k, v in class_to_idx.items()}
    nc               = len(class_to_idx)
    feat_num_classes = [len(feat_classes[col]) for col in FEATURE_COLS]

    print("\n[2] Dataset oluşturuluyor... (Katmanlı ve Karma Etiketli Bölme)")
    
    # Tüm özellik değerlerinin frekanslarını global olarak önbelleğe alalım
    val_freqs = {}
    for col in FEATURE_COLS:
        for val in df[col].dropna().unique():
            val_freqs[f"{col}_{val}"] = (df[col] == val).sum()

    valid_idx, valid_labels, composite_labels = [], [], []
    
    for i, row in df.iterrows():
        cat = row.get('ana_kategori', '')
        if cat and cat in class_to_idx:
            path = find_image(IMG_DIR, row['product_id'], cat)
            if path:
                valid_idx.append(i)
                valid_labels.append(class_to_idx[cat])
                
                # O satırdaki en nadir özelliği bul (Composite label için)
                min_freq = float('inf')
                rarest_feat = "None"
                for col in FEATURE_COLS:
                    v = clean_val(row.get(col))
                    if v:
                        key = f"{col}_{v}"
                        freq = val_freqs.get(key, float('inf'))
                        if freq < min_freq:
                            min_freq = freq
                            rarest_feat = key
                
                # Karma etiket: KategoriID_EnNadirÖzellik
                composite_labels.append(f"{class_to_idx[cat]}_{rarest_feat}")

    valid_idx = np.array(valid_idx)
    valid_labels = np.array(valid_labels)
    composite_labels = np.array(composite_labels)

    # Scikit-learn kullanmıyoruz, kendi güvenli gruplamamızı yapıyoruz
    comp_counts = Counter(composite_labels)
    safe_labels = np.array([
        l if comp_counts[l] >= 3 else str(valid_labels[idx]) 
        for idx, l in enumerate(composite_labels)
    ])

    # Kendi Hata Vermeyen (Robust) Split Fonksiyonumuz
    def robust_split(labels, train_ratio=0.70, val_ratio=0.15, seed=SEED):
        np.random.seed(seed)
        tr_pos, vl_pos, te_pos = [], [], []
        
        unique_labels = np.unique(labels)
        for label in unique_labels:
            # Bu etikete ait tüm öğelerin valid_idx içindeki pozisyonları
            pos_for_label = np.where(labels == label)[0]
            np.random.shuffle(pos_for_label)
            n = len(pos_for_label)
            
            if n == 1:
                tr_pos.append(pos_for_label[0])
            elif n == 2:
                tr_pos.append(pos_for_label[0])
                vl_pos.append(pos_for_label[1])
            elif n == 3:
                tr_pos.append(pos_for_label[0])
                vl_pos.append(pos_for_label[1])
                te_pos.append(pos_for_label[2])
            else:
                n_tr = int(n * train_ratio)
                n_vl = int(n * val_ratio)
                if n_vl == 0: n_vl = 1
                n_te = n - n_tr - n_vl
                if n_te <= 0:
                    n_te = 1
                    n_tr = n - n_vl - n_te
                
                tr_pos.extend(pos_for_label[:n_tr])
                vl_pos.extend(pos_for_label[n_tr:n_tr+n_vl])
                te_pos.extend(pos_for_label[n_tr+n_vl:])
                
        return np.array(tr_pos), np.array(vl_pos), np.array(te_pos)

    # Güvenli fonksiyonumuzla veriyi bölüyoruz
    tr_pos, vl_pos, te_pos = robust_split(safe_labels)
    
    tr_idx = valid_idx[tr_pos]
    vl_idx = valid_idx[vl_pos]
    te_idx = valid_idx[te_pos]

    print(f"  Train={len(tr_idx)} | Val={len(vl_idx)} | Test={len(te_idx)}")

    # Az örnekli kategoriler
    cat_counts      = defaultdict(int)
    for l in valid_labels[tr_pos]: cat_counts[idx_to_class[l]] += 1
    minority_cats   = {c for c, n in cat_counts.items() if n < 100}

    print("  Train:")
    train_ds = FashionDataset(df, IMG_DIR, class_to_idx, feat_to_idx, tr_idx, train_tf, minority_cats)
    print("  Val:")
    val_ds   = FashionDataset(df, IMG_DIR, class_to_idx, feat_to_idx, vl_idx, eval_tf)
    print("  Test:")
    test_ds  = FashionDataset(df, IMG_DIR, class_to_idx, feat_to_idx, te_idx, eval_tf)

    is_win = platform.system() == 'Windows'
    nw = 0 if is_win else 4
    kw = dict(num_workers=nw, pin_memory=not is_win, collate_fn=collate_fn)
    if not is_win:
        kw.update(persistent_workers=True, prefetch_factor=2)

    # Weighted sampler (kategori bazlı)
    train_labels = np.array(train_ds.get_cat_labels())
    uniq         = np.unique(train_labels)
    cw           = np.ones(nc, dtype=np.float32)
    for c, w in zip(uniq, compute_class_weight('balanced', classes=uniq, y=train_labels)):
        cw[c] = w
    sample_w = cw[train_labels]
    sample_w = sample_w / sample_w.sum()
    sampler  = WeightedRandomSampler(torch.FloatTensor(sample_w),
                                     num_samples=len(train_labels), replacement=True)

    train_loader = DataLoader(train_ds, BATCH_SIZE, sampler=sampler, **kw)
    val_loader   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False,   **kw)
    test_loader  = DataLoader(test_ds,  BATCH_SIZE, shuffle=False,   **kw)

    print("\n[3] Model kuruluyor...")
    if os.path.exists(CAT_CKPT_PATH):
        cat_ck    = torch.load(CAT_CKPT_PATH, map_location=DEVICE, weights_only=False)
        cat_model = CategoryResNet(cat_ck.get('num_categories', nc)).to(DEVICE)
        cat_model.load_state_dict(cat_ck['model_state'])
        backbone  = cat_model.backbone
        print(f"  Kategori backbone yüklendi: {CAT_CKPT_PATH}")
    else:
        print(f"  ⚠️  {CAT_CKPT_PATH} bulunamadı, ImageNet pretrained backbone kullanılıyor.")
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        backbone.fc = nn.Identity()

    model = FeatureResNet(backbone, nc, feat_num_classes).to(DEVICE)

    # Backbone başlangıçta dondur (layer4 hariç)
    for p in model.backbone.parameters(): p.requires_grad = False
    for p in model.backbone.layer4.parameters(): p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  Eğitilecek: {trainable:,} / {total:,} parametre")

    print("\n[4] Loss hazırlanıyor... (Doluluk oranlarına göre ağırlıklandırma)")
    
    # 1. Kategori Loss Tanımı
    cat_cw     = torch.FloatTensor(cw).to(DEVICE)
    cat_crit   = FocalLoss(2.0, cat_cw, 0.1)

    # 2. Özellik Doluluk Ağırlıklarının Hesaplanması (Fill Rate Weights)
    feat_loss_weights = []
    total_train_samples = len(tr_idx)
    
    for col in FEATURE_COLS:
        n_valid = sum(1 for idx in tr_idx if clean_val(df.iloc[idx].get(col)) is not None)
        if n_valid == 0:
            feat_loss_weights.append(0.0)
        else:
            # Doluluk düştükçe weight artar
            feat_loss_weights.append(total_train_samples / n_valid)
            
    # Ağırlıkları normalize et (ortalama 1.0 olsun ki total loss çok şişmesin)
    valid_weights = [w for w in feat_loss_weights if w > 0]
    mean_w = np.mean(valid_weights) if valid_weights else 1.0
    feat_loss_weights = [w / mean_w if w > 0 else 0.0 for w in feat_loss_weights]
    feat_loss_weights_tensor = torch.FloatTensor(feat_loss_weights).to(DEVICE)
    
    print("  Özellik Loss Çarpanları:")
    for col, w in zip(FEATURE_COLS, feat_loss_weights):
        print(f"    {col:<15}: x{w:.2f}")

    # 3. Her Özellik İçin Sınıf İçi Ağırlık (Class Weights) Hesabı
    feat_crits = []
    for i, col in enumerate(FEATURE_COLS):
        valid_labels_col = []
        for row in train_ds.rows:
            val = clean_val(row.get(col))
            if val and val in feat_to_idx.get(col, {}):
                valid_labels_col.append(feat_to_idx[col][val])

        n_cls = feat_num_classes[i]
        if len(valid_labels_col) < 2:
            feat_crits.append(FocalLoss(2.0))
            continue

        uniq_f = np.unique(valid_labels_col)
        fw     = np.ones(n_cls, dtype=np.float32)
        for c, w in zip(uniq_f, compute_class_weight('balanced', classes=uniq_f,
                                                       y=valid_labels_col)):
            fw[c] = w
        fw = np.clip(fw, 0.1, 10.0)

        # Yaka ve desen için daha yüksek gamma
        gamma = 3.0 if col in ('Yaka', 'Desen') else 2.0
        feat_crits.append(FocalLoss(gamma, torch.FloatTensor(fw).to(DEVICE), 0.05))

    optimizer = optim.AdamW([
        {'params': model.backbone.layer4.parameters(), 'lr': LEARNING_RATE * 0.1},
        {'params': model.cat_head.parameters(),        'lr': LEARNING_RATE},
        {'params': model.feat_heads.parameters(),      'lr': LEARNING_RATE},
    ], weight_decay=1e-4)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6)
    scaler    = GradScaler('cuda', enabled=(DEVICE.type == 'cuda'))

    print(f"\n  Cihaz:{DEVICE} | Batch:{BATCH_SIZE} | EffBatch:{BATCH_SIZE*ACCUM_STEPS}")
    print(f"  Backbone layer4 açık, epoch 6'da tümü açılacak\n")

    best_val  = float('inf')
    no_imp    = 0
    history   = {'epoch':[], 'train_loss':[], 'val_loss':[], 'cat_acc':[]}
    t_start   = time.perf_counter()

    for epoch in range(EPOCHS):
        ep_start = time.perf_counter()

        # Epoch 6'da tüm backbone aç
        if epoch == 5:
            print(f"\n  🔓 [Epoch 6] Tüm backbone açıldı")
            for p in model.backbone.parameters(): p.requires_grad = True
            optimizer = optim.AdamW([
                {'params': model.backbone.parameters(), 'lr': LEARNING_RATE * 0.01},
                {'params': model.cat_head.parameters(), 'lr': LEARNING_RATE},
                {'params': model.feat_heads.parameters(),'lr': LEARNING_RATE},
            ], weight_decay=1e-4)
            scaler = GradScaler('cuda', enabled=(DEVICE.type == 'cuda'))

        # TRAIN
        model.train()
        tr_loss = 0.0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1:>2}/{EPOCHS} [Train]", leave=False)

        for step, (imgs, cat_lbl, feat_lbl) in enumerate(pbar):
            imgs    = imgs.to(DEVICE, non_blocking=True)
            cat_lbl = cat_lbl.to(DEVICE)
            feat_lbl = feat_lbl.to(DEVICE)

            with autocast('cuda', enabled=(DEVICE.type == 'cuda')):
                cat_logits, feat_logits = model(imgs)

                # Kategori loss (ağırlık 2.0)
                loss = 2.0 * cat_crit(cat_logits, cat_lbl)

                # Özellik loss'ları (Doluluk Çarpanı Eklenmiş Halde)
                for j, (logits, crit) in enumerate(zip(feat_logits, feat_crits)):
                    mask = feat_lbl[:, j] != -1
                    if mask.sum() == 0: continue
                    feat_loss_val = crit(logits[mask], feat_lbl[mask, j])
                    loss = loss + (feat_loss_val * feat_loss_weights_tensor[j])

                loss = loss / ACCUM_STEPS

            if not loss.requires_grad:
                continue

            scaler.scale(loss).backward()
            if (step+1) % ACCUM_STEPS == 0 or (step+1) == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad()

            tr_loss += loss.item() * ACCUM_STEPS
            pbar.set_postfix({'loss': f"{loss.item()*ACCUM_STEPS:.4f}"})

        avg_tr = tr_loss / len(train_loader)

        # VALIDATION
        model.eval()
        vl_loss     = 0.0
        cat_correct = defaultdict(int); cat_total  = defaultdict(int)
        feat_correct = defaultdict(int); feat_total = defaultdict(int)

        with torch.inference_mode():
            for imgs, cat_lbl, feat_lbl in tqdm(val_loader, desc="Val", leave=False):
                imgs    = imgs.to(DEVICE, non_blocking=True)
                cat_lbl_dev = cat_lbl.to(DEVICE)
                feat_lbl_dev = feat_lbl.to(DEVICE)

                with autocast('cuda', enabled=(DEVICE.type == 'cuda')):
                    cat_logits, feat_logits = model(imgs)

                vl_loss += 2.0 * cat_crit(cat_logits, cat_lbl_dev).item()

                for j, (logits, crit) in enumerate(zip(feat_logits, feat_crits)):
                    mask = feat_lbl_dev[:, j] != -1
                    if mask.sum() == 0: continue
                    
                    # Validation loss hesabında da aynı çarpanı uyguluyoruz
                    f_loss = crit(logits[mask], feat_lbl_dev[mask, j])
                    vl_loss += (f_loss * feat_loss_weights_tensor[j]).item()
                    
                    preds = logits.argmax(1).cpu()
                    col   = FEATURE_COLS[j]
                    for p, t in zip(preds[mask.cpu()].tolist(),
                                    feat_lbl[mask.cpu(), j].tolist()):
                        feat_total[col]   += 1
                        feat_correct[col] += int(p == t)

                preds_cat = cat_logits.argmax(1).cpu()
                for p, t in zip(preds_cat.tolist(), cat_lbl.tolist()):
                    cat_total[t]   += 1
                    cat_correct[t] += int(p == t)

        avg_vl  = vl_loss / len(val_loader)
        total_c = sum(cat_total.values())
        cat_acc = 100 * sum(cat_correct.values()) / total_c if total_c else 0
        ep_time = time.perf_counter() - ep_start
        scheduler.step(avg_vl)

        history['epoch'].append(epoch+1)
        history['train_loss'].append(avg_tr)
        history['val_loss'].append(avg_vl)
        history['cat_acc'].append(cat_acc)

        lr_now = optimizer.param_groups[-1]['lr']
        print(f"\n  Epoch {epoch+1:>2}/{EPOCHS} | Train {avg_tr:.4f} | "
              f"Val {avg_vl:.4f} | CatAcc %{cat_acc:.2f} | {ep_time:.1f}s | LR {lr_now:.2e}")

        print("  Kategori:")
        for i in sorted(idx_to_class):
            tot = cat_total.get(i, 0); cor = cat_correct.get(i, 0)
            a   = 100*cor/tot if tot else 0
            bar = '█'*int(a//5) + '░'*(20-int(a//5))
            print(f"    {idx_to_class[i]:<22} {bar} {a:5.1f}%  (n={tot})")

        print("  Özellik:")
        for col in FEATURE_COLS:
            tot = feat_total.get(col, 0); cor = feat_correct.get(col, 0)
            a   = 100*cor/tot if tot else 0
            bar = '█'*int(a//5) + '░'*(20-int(a//5))
            print(f"    {col:<22} {bar} {a:5.1f}%  (n={tot})")

        save_checkpoint(model, class_to_idx, feat_to_idx, feat_classes,
                        feat_num_classes, path=f'resnet_epoch_{epoch+1:02d}.pth')

        if avg_vl < best_val:
            best_val = avg_vl; no_imp = 0
            save_checkpoint(model, class_to_idx, feat_to_idx, feat_classes,
                            feat_num_classes)
        else:
            no_imp += 1
            print(f"    (No improvement: {no_imp}/{EARLY_STOP_PAT})")

        plot_epoch(history, cat_correct, cat_total, feat_correct, feat_total,
                   idx_to_class, epoch+1)

        if no_imp >= EARLY_STOP_PAT:
            print(f"\n  ⛔ Early stopping — {epoch+1} epoch."); break

    tt = time.perf_counter() - t_start
    print(f"\n  Toplam süre: {tt//60:.0f}dk {tt%60:.1f}s")

    print("\n[5] Test değerlendirmesi...")
    model, class_to_idx, idx_to_class, feat_to_idx, feat_classes = load_checkpoint(device=DEVICE)
    model.eval()

    all_cat_preds, all_cat_true = [], []
    all_feat_preds = [[] for _ in FEATURE_COLS]
    all_feat_true  = [[] for _ in FEATURE_COLS]

    with torch.inference_mode():
        for imgs, cat_lbl, feat_lbl in tqdm(test_loader, desc="Test"):
            imgs = imgs.to(DEVICE, non_blocking=True)
            with autocast('cuda', enabled=(DEVICE.type == 'cuda')):
                cat_logits, feat_logits = model(imgs)

            all_cat_preds.extend(cat_logits.argmax(1).cpu().tolist())
            all_cat_true.extend(cat_lbl.tolist())

            for j, logits in enumerate(feat_logits):
                mask = feat_lbl[:, j] != -1
                if mask.sum() == 0: continue
                all_feat_preds[j].extend(logits.argmax(1).cpu()[mask].tolist())
                all_feat_true[j].extend(feat_lbl[mask, j].tolist())

    cat_acc = 100 * np.mean(np.array(all_cat_preds) == np.array(all_cat_true))
    print(f"\n  🎯 KATEGORİ TEST: %{cat_acc:.2f}")
    print(classification_report(all_cat_true, all_cat_preds,
          target_names=[idx_to_class[i] for i in range(len(idx_to_class))],
          zero_division=0))
    plot_confusion(all_cat_true, all_cat_preds, idx_to_class, cat_acc)

    print(f"\n  🎯 ÖZELLİK TEST SONUÇLARI:")
    print(f"  {'Özellik':<30} {'Acc':>8}  {'N':>6}")
    print("  " + "-" * 48)
    for j, col in enumerate(FEATURE_COLS):
        if len(all_feat_true[j]) == 0: continue
        labels = np.array(all_feat_true[j])
        preds  = np.array(all_feat_preds[j])
        acc    = 100 * (labels == preds).mean()
        flag   = "✅" if acc >= 70 else "⚠️ " if acc >= 50 else "❌"
        print(f"  {flag} {col:<28} %{acc:5.1f}   n={len(labels)}")

    print("\n✅ Tamamlandı.")


# ─────────────────────────────────────────────────────────────────────
# 12. TEK GÖRSEL TAHMİN
# ─────────────────────────────────────────────────────────────────────
def predict(image_path, ckpt_path=CKPT_PATH, device=None):
    device = device or DEVICE
    model, _, idx_to_class, _, feat_classes = load_checkpoint(ckpt_path, device)
    model.eval()
    img    = Image.open(image_path).convert('RGB')
    tensor = eval_tf(img).unsqueeze(0).to(device)
    with torch.inference_mode():
        cat_logits, feat_logits = model(tensor)
    cat_probs     = torch.softmax(cat_logits[0], dim=0)
    cat_conf, cat_idx = cat_probs.max(0)
    result = {
        'kategori':   idx_to_class[cat_idx.item()],
        'güven':      f"%{cat_conf.item()*100:.1f}",
        'özellikler': {}
    }
    for j, col in enumerate(FEATURE_COLS):
        probs     = torch.softmax(feat_logits[j][0], dim=0)
        conf, idx = probs.max(0)
        classes   = feat_classes.get(col, [])
        if idx.item() < len(classes):
            result['özellikler'][col] = {
                'değer': classes[idx.item()],
                'güven': f"%{conf.item()*100:.1f}"
            }
    return result


if __name__ == '__main__':
    freeze_support()
    run_all()