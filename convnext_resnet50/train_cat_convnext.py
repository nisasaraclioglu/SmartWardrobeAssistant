import os, random, platform, time, csv as _csv
from collections import Counter, defaultdict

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
from torchvision import transforms, models
from torchvision.models.convnext import ConvNeXt_Tiny_Weights
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report

from PIL import Image, ImageOps
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────
# 1. AYARLAR
# ─────────────────────────────────────────────────────────────────────
CSV_PATH           = 'cat_attr_dataset.csv'
IMG_DIR            = 'dataset_images'
DEVICE             = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE         = 12
EPOCHS             = 25
LEARNING_RATE      = 1e-4
SEED               = 42
MINORITY_THRESHOLD = 150
PAD_SIZE           = 384
EARLY_STOP_PAT     = 10
PLOT_DIR           = 'training_plots_cat'
CKPT_PATH          = 'best_model_cat.pth'
ACCUM_STEPS        = 4   # efektif batch = 48

torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
os.makedirs(PLOT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────
# 2. TRANSFORMLAR
# ─────────────────────────────────────────────────────────────────────
class SquarePad:
    def __init__(self, target_size=PAD_SIZE):
        self.target_size = target_size
    def __call__(self, img):
        w, h = img.size
        scale = self.target_size / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.BICUBIC)
        delta_w = self.target_size - new_w
        delta_h = self.target_size - new_h
        padding = (delta_w//2, delta_h//2, delta_w - delta_w//2, delta_h - delta_h//2)
        return ImageOps.expand(img, padding, fill=(255, 255, 255))

_norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

train_transform = transforms.Compose([
    SquarePad(),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    _norm,
])
heavy_transform = transforms.Compose([
    SquarePad(),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.ToTensor(),
    _norm,
])
eval_transform = transforms.Compose([
    SquarePad(),
    transforms.ToTensor(),
    _norm,
])


# ─────────────────────────────────────────────────────────────────────
# 3. CSV HAZIRLAMA
# ─────────────────────────────────────────────────────────────────────
def preprocess_csv(path):
    df = None
    for enc in ['utf-8-sig', 'utf-8', 'latin1', 'ISO-8859-9']:
        try:
            rows = []
            with open(path, encoding=enc, newline='') as f:
                reader = _csv.reader(f)
                header = next(reader)
                n = len(header)
                for r in reader:
                    if len(r) >= n:
                        rows.append(r[:n])
                    elif len(r) > 0:
                        rows.append(r + [''] * (n - len(r)))
            df = pd.DataFrame(rows, columns=header)
            print(f"  CSV okundu ({enc}) — {len(df)} satır, {n} sütun")
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise ValueError("CSV okunamadı.")

    # Sütun adı normalizasyonu (BOM ve boşluk temizleme)
    df.columns = [c.strip().lstrip('\ufeff') for c in df.columns]

    # Kategori sütununu bul
    cat_col = None
    for candidate in ['Nihai_Kategori', 'Nihai_Ürün_Kategorisi', 'kategori']:
        if candidate in df.columns:
            cat_col = candidate
            break
    if cat_col is None:
        raise ValueError(f"Kategori sütunu bulunamadı. Mevcut sütunlar: {list(df.columns)}")

    df['ana_kategori'] = df[cat_col].str.strip()
    df['product_id']   = df['Urun_ID'].astype(str)

    cats = sorted(df['ana_kategori'].dropna().unique())
    class_to_idx = {c: i for i, c in enumerate(cats)}

    print(f"\n  {len(cats)} kategori → {cats}\n")
    return df, class_to_idx


# ─────────────────────────────────────────────────────────────────────
# 4. GÖRSEL BULMA
# ─────────────────────────────────────────────────────────────────────
def find_image(img_dir, pid, cat):
    pid = os.path.splitext(str(pid))[0]
    for suf in ['_1', '_0', '_2', '_3', '_4', '_5', '_6', '_7', '_8', '_9']:
        for ext in ['.jpg', '.jpeg', '.png']:
            p = os.path.join(img_dir, cat, f"{pid}{suf}{ext}")
            if os.path.exists(p):
                return p
    return None


# ─────────────────────────────────────────────────────────────────────
# 5. DATASET
# ─────────────────────────────────────────────────────────────────────
class FashionDataset(Dataset):
    def __init__(self, df, img_dir, class_to_idx):
        self.img_dir      = img_dir
        self.class_to_idx = class_to_idx
        self.paths, self.cats = [], []
        self.minority_classes = set()
        skipped = 0
        for _, row in df.iterrows():
            cat = row.get('ana_kategori', '')
            if not cat or cat not in class_to_idx:
                skipped += 1; continue
            path = find_image(img_dir, row['product_id'], cat)
            if path is None:
                skipped += 1; continue
            self.paths.append(path)
            self.cats.append(cat)
        print(f"  {len(self.paths)} geçerli görsel | {skipped} atlandı")

    def __len__(self): return len(self.paths)

    def get_category_labels(self):
        return [self.class_to_idx[c] for c in self.cats]


class SubsetWithTransform(Dataset):
    def __init__(self, base, indices, transform, is_train=False):
        self.paths            = [base.paths[i] for i in indices]
        self.cats             = [base.cats[i]  for i in indices]
        self.class_to_idx     = base.class_to_idx
        self.minority_classes = base.minority_classes
        self.transform        = transform
        self.is_train         = is_train

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert('RGB')
        if self.is_train and self.cats[idx] in self.minority_classes:
            image = heavy_transform(image)
        elif self.transform:
            image = self.transform(image)
        label = self.class_to_idx[self.cats[idx]]
        return image, label

    def get_category_labels(self):
        return [self.class_to_idx[c] for c in self.cats]


def collate_fn(batch):
    images = torch.stack([b[0] for b in batch])
    labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    return images, labels


def stratified_split(labels, train_ratio=0.70, val_ratio=0.15, seed=SEED):
    idx = np.arange(len(labels)); lbl = np.array(labels)
    s1  = StratifiedShuffleSplit(1, test_size=1 - train_ratio, random_state=seed)
    tr, tmp = next(s1.split(idx, lbl))
    s2  = StratifiedShuffleSplit(1, test_size=1 - val_ratio / (1 - train_ratio), random_state=seed)
    vl, te = next(s2.split(tmp, lbl[tmp]))
    return tr, tmp[vl], tmp[te]


def get_weighted_sampler(dataset):
    labels    = np.array(dataset.get_category_labels())
    nc        = len(dataset.class_to_idx)
    cat_counts = np.bincount(labels, minlength=nc).astype(float)
    cat_w     = 1.0 / (cat_counts + 1e-6)
    sample_w  = cat_w[labels]
    sample_w  = np.clip(sample_w, a_min=1e-8, a_max=None)
    sample_w  = sample_w / sample_w.sum()
    print(f"  Sampler: kategori ağırlıklı | "
          f"min_w={sample_w.min():.4f} max_w={sample_w.max():.4f}")
    return WeightedRandomSampler(torch.FloatTensor(sample_w), num_samples=len(labels), replacement=True)


# ─────────────────────────────────────────────────────────────────────
# 6. FOCAL LOSS
# ─────────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma; self.weight = weight; self.label_smoothing = label_smoothing

    def forward(self, inp, tgt):
        w  = self.weight.to(inp.dtype) if self.weight is not None else None
        ce = F.cross_entropy(inp, tgt, weight=w,
                             label_smoothing=self.label_smoothing, reduction='mean')
        pt = torch.exp(-ce).clamp(1e-8, 1.0)
        return ((1 - pt) ** self.gamma) * ce


# ─────────────────────────────────────────────────────────────────────
# 7. MODEL (sadece kategori başlığı)
# ─────────────────────────────────────────────────────────────────────
class CategoryNet(nn.Module):
    def __init__(self, num_categories):
        super().__init__()
        backbone = models.convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        self.features = backbone.features
        self.avgpool  = backbone.avgpool

        # Paylaşımlı projeksiyon
        self.shared_conv = nn.Sequential(
            nn.Conv2d(768, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.shared_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # Global shape head (backbone'dan direkt)
        self.global_shape_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(768, num_categories)
        )

        # İnce kategori başlığı
        self.cat_head = nn.Sequential(
            nn.Linear(256, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, num_categories)
        )

    def forward(self, x):
        x_feat = self.features(x)              # (B, 768, H, W)
        x_proj = self.shared_conv(x_feat)      # (B, 256, H, W)
        x_shared = self.shared_fc(x_proj)      # (B, 256)

        global_logits = self.global_shape_head(x_feat)  # (B, num_categories)
        fine_logits   = self.cat_head(x_shared)          # (B, num_categories)

        return fine_logits + global_logits               # toplama


# ─────────────────────────────────────────────────────────────────────
# 8. CHECKPOINT
# ─────────────────────────────────────────────────────────────────────
def save_checkpoint(model, class_to_idx, path=CKPT_PATH):
    raw = model._orig_mod if hasattr(model, '_orig_mod') else model
    torch.save({
        'model_state_dict': raw.state_dict(),
        'class_to_idx':     class_to_idx,
        'idx_to_class':     {v: k for k, v in class_to_idx.items()},
    }, path)
    print(f"    💾 Checkpoint → {path}")


def load_checkpoint(path=CKPT_PATH, device=None):
    device = device or torch.device('cpu')
    ck     = torch.load(path, map_location=device)
    model  = CategoryNet(len(ck['class_to_idx'])).to(device)
    model.load_state_dict(ck['model_state_dict'])
    return model, ck['class_to_idx'], ck['idx_to_class']


# ─────────────────────────────────────────────────────────────────────
# 9. GRAFİKLER
# ─────────────────────────────────────────────────────────────────────
def plot_split(base_ds, tr_idx, vl_idx, te_idx):
    idx_to_class = {v: k for k, v in base_ds.class_to_idx.items()}
    nc   = len(base_ds.class_to_idx)
    cats = [idx_to_class[i] for i in range(nc)]
    all_lbl = np.array(base_ds.get_category_labels())
    tr_cnt  = np.bincount(all_lbl[tr_idx], minlength=nc)
    vl_cnt  = np.bincount(all_lbl[vl_idx], minlength=nc)
    te_cnt  = np.bincount(all_lbl[te_idx], minlength=nc)

    print("\n  ┌──────────────────────────────────────────────────────────┐")
    print("  │  KATEGORİ BAZLI SPLIT DAĞILIMI                          │")
    print("  ├─────────────────────┬───────┬───────┬───────┬───────────┤")
    print("  │ Kategori            │ Tümü  │ Train │  Val  │   Test    │")
    print("  ├─────────────────────┼───────┼───────┼───────┼───────────┤")
    for i, cat in enumerate(cats):
        tot = tr_cnt[i] + vl_cnt[i] + te_cnt[i]
        print(f"  │ {cat:<19} │ {tot:>5} │ {tr_cnt[i]:>5} │ {vl_cnt[i]:>5} │ {te_cnt[i]:>7}   │")
    print("  └─────────────────────┴───────┴───────┴───────┴───────────┘\n")

    fig, ax = plt.subplots(figsize=(max(12, nc * 0.7), 5))
    x = np.arange(nc)
    ax.bar(x, tr_cnt, 0.55, label='Train', color='#4C72B0')
    ax.bar(x, vl_cnt, 0.55, bottom=tr_cnt, label='Val', color='#DD8452')
    ax.bar(x, te_cnt, 0.55, bottom=tr_cnt + vl_cnt, label='Test', color='#55A868')
    for i in range(nc):
        tot = tr_cnt[i] + vl_cnt[i] + te_cnt[i]
        if tot > 0:
            ax.text(i, tot + 2, str(tot), ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(cats, rotation=40, ha='right', fontsize=8)
    ax.set_ylabel('Görsel Sayısı')
    ax.set_title('Kategori Bazlı Train / Val / Test Dağılımı')
    ax.legend(); ax.grid(axis='y', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'split_distribution.png'), dpi=120)
    plt.close(fig)
    print(f"  Split grafiği → {PLOT_DIR}/split_distribution.png")


def plot_epoch(history, cat_correct, cat_total, idx_to_class, epoch):
    os.makedirs(PLOT_DIR, exist_ok=True)
    ep = history['epoch']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(ep, history['train_loss'], 'o-', color='#4C72B0', label='Train Loss')
    ax1.plot(ep, history['val_loss'],   's-', color='#DD8452', label='Val Loss')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
    ax1.set_title('Loss Eğrisi'); ax1.legend(); ax1.grid(True, alpha=0.4)
    ax2.plot(ep, history['val_acc'], '^-', color='#55A868', label='Val Acc')
    ax2.set_ylim(0, 100); ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Validation Accuracy'); ax2.legend(); ax2.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f'loss_ep{epoch:02d}.png'), dpi=100)
    plt.close(fig)

    cats   = [idx_to_class[i] for i in sorted(idx_to_class)]
    accs   = [100 * cat_correct.get(i, 0) / cat_total.get(i, 1) if cat_total.get(i, 0) else 0
              for i in sorted(idx_to_class)]
    cnts   = [cat_total.get(i, 0) for i in sorted(idx_to_class)]
    colors = ['#55A868' if a >= 70 else '#DD8452' if a >= 40 else '#C44E52' for a in accs]
    fig, ax = plt.subplots(figsize=(max(12, len(cats) * 0.75), 5))
    bars = ax.bar(range(len(cats)), accs, color=colors, edgecolor='white')
    for bar, acc, cnt in zip(bars, accs, cnts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{acc:.0f}%\n(n={cnt})', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats, rotation=40, ha='right', fontsize=8)
    ax.set_ylim(0, 118); ax.set_ylabel('Doğruluk (%)')
    ax.set_title(f'Epoch {epoch} — Kategori Bazlı Val Accuracy')
    ax.axhline(70, color='green', linestyle='--', alpha=0.5)
    ax.axhline(40, color='orange', linestyle='--', alpha=0.5)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f'cat_acc_ep{epoch:02d}.png'), dpi=120)
    plt.close(fig)


def plot_confusion(all_true, all_preds, idx_to_class, acc):
    cat_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    cm  = confusion_matrix(all_true, all_preds)
    fig, ax = plt.subplots(figsize=(max(10, len(cat_names) * 0.8), max(8, len(cat_names) * 0.7)))
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(cat_names))); ax.set_xticklabels(cat_names, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(cat_names))); ax.set_yticklabels(cat_names, fontsize=8)
    ax.set_xlabel('Tahmin'); ax.set_ylabel('Gerçek')
    ax.set_title(f'Confusion Matrix — Test Acc: %{acc:.2f}')
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black', fontsize=7)
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, 'confusion_matrix.png')
    plt.savefig(out, dpi=130); plt.close(fig)
    print(f"  Confusion matrix → {out}")


# ─────────────────────────────────────────────────────────────────────
# 10. ANA EĞİTİM
# ─────────────────────────────────────────────────────────────────────
def run_all():
    print("=" * 65)
    print("  FASHION CATEGORY CLASSIFIER – ConvNeXt (Sadece Kategori)")
    print("=" * 65)

    print("\n[1] CSV hazırlanıyor...")
    df, class_to_idx = preprocess_csv(CSV_PATH)
    idx_to_class     = {v: k for k, v in class_to_idx.items()}
    nc               = len(class_to_idx)

    counts           = Counter(df['ana_kategori'])
    minority_classes = {c for c, n in counts.items() if n < MINORITY_THRESHOLD}
    if minority_classes:
        print(f"  Minority sınıflar (heavy aug): {minority_classes}")

    print("\n[2] Dataset oluşturuluyor...")
    base_ds = FashionDataset(df, IMG_DIR, class_to_idx)
    base_ds.minority_classes = minority_classes
    all_labels = base_ds.get_category_labels()

    tr_idx, vl_idx, te_idx = stratified_split(all_labels)
    print(f"  Train={len(tr_idx)} | Val={len(vl_idx)} | Test={len(te_idx)}")
    plot_split(base_ds, tr_idx, vl_idx, te_idx)

    train_ds = SubsetWithTransform(base_ds, tr_idx, train_transform, is_train=True)
    val_ds   = SubsetWithTransform(base_ds, vl_idx, eval_transform)
    test_ds  = SubsetWithTransform(base_ds, te_idx, eval_transform)
    sampler  = get_weighted_sampler(train_ds)

    is_win = platform.system() == 'Windows'
    nw = 0 if is_win else 4
    kw = dict(num_workers=nw, pin_memory=not is_win, collate_fn=collate_fn)
    if not is_win:
        kw.update(persistent_workers=True, prefetch_factor=2)

    train_loader = DataLoader(train_ds, BATCH_SIZE, sampler=sampler, **kw)
    val_loader   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False,   **kw)
    test_loader  = DataLoader(test_ds,  BATCH_SIZE, shuffle=False,   **kw)

    print("\n[3] Loss hazırlanıyor...")
    train_labels = np.array(all_labels)[tr_idx]
    uniq         = np.unique(train_labels)
    cw_full      = np.ones(nc, dtype=np.float32)
    for c, w in zip(uniq, compute_class_weight('balanced', classes=uniq, y=train_labels)):
        cw_full[c] = w
    cw_tensor = torch.FloatTensor(cw_full).to(DEVICE)
    criterion = FocalLoss(gamma=2.0, weight=cw_tensor, label_smoothing=0.1)

    print("\n[4] Model kuruluyor...")
    torch.backends.cudnn.benchmark = True
    model = CategoryNet(nc).to(DEVICE)

    # Backbone başlangıçta dondur
    for p in model.features.parameters():
        p.requires_grad = False

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=LEARNING_RATE, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6)
    scaler = GradScaler('cuda', enabled=(DEVICE.type == 'cuda'))

    print(f"\n  Cihaz:{DEVICE} | AMP:{DEVICE.type=='cuda'} | "
          f"EffBatch:{BATCH_SIZE * ACCUM_STEPS} | Workers:{nw}")
    print(f"  Backbone: ilk 5 epoch donduruldu\n")

    best_val_loss     = float('inf')
    epochs_no_improve = 0
    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'val_acc': []}
    start_total = time.perf_counter()

    for epoch in range(EPOCHS):
        ep_start = time.perf_counter()

        if epoch == 5:
            print(f"\n  🔓 [Epoch {epoch+1}] Backbone açıldı — differential LR")
            for p in model.features.parameters():
                p.requires_grad = True
            optimizer = optim.AdamW([
                {'params': model.features.parameters(),                                  'lr': LEARNING_RATE * 0.1},
                {'params': [p for n, p in model.named_parameters() if 'features' not in n], 'lr': LEARNING_RATE},
            ], weight_decay=1e-3)
            scaler = GradScaler('cuda', enabled=(DEVICE.type == 'cuda'))

        # TRAIN
        model.train()
        tr_loss = 0.0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1:>2}/{EPOCHS} [Train]", leave=False)
        for step, (images, labels) in enumerate(pbar):
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE)
            with autocast('cuda', enabled=(DEVICE.type == 'cuda')):
                logits     = model(images)
                total_loss = criterion(logits, labels) / ACCUM_STEPS
            scaler.scale(total_loss).backward()
            if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
            tr_loss += total_loss.item() * ACCUM_STEPS
            pbar.set_postfix({'loss': f"{total_loss.item() * ACCUM_STEPS:.4f}"})
        avg_tr = tr_loss / len(train_loader)

        # VALIDATION
        model.eval()
        vl_loss     = 0.0
        cat_correct = defaultdict(int)
        cat_total   = defaultdict(int)

        with torch.inference_mode():
            for images, labels in tqdm(val_loader, desc="Val", leave=False):
                images = images.to(DEVICE, non_blocking=True)
                labels_dev = labels.to(DEVICE)
                with autocast('cuda', enabled=(DEVICE.type == 'cuda')):
                    logits = model(images)
                vl_loss += criterion(logits, labels_dev).item()
                preds = logits.argmax(1).cpu()
                for p, t in zip(preds.tolist(), labels.tolist()):
                    cat_total[t]   += 1
                    cat_correct[t] += int(p == t)

        avg_vl  = vl_loss / len(val_loader)
        total_c = sum(cat_total.values())
        val_acc = 100 * sum(cat_correct.values()) / total_c if total_c else 0
        ep_time = time.perf_counter() - ep_start
        scheduler.step(avg_vl)

        history['epoch'].append(epoch + 1)
        history['train_loss'].append(avg_tr)
        history['val_loss'].append(avg_vl)
        history['val_acc'].append(val_acc)

        lr_now = optimizer.param_groups[-1]['lr']
        print(f"\n  Epoch {epoch+1:>2}/{EPOCHS} | Train {avg_tr:.4f} | Val {avg_vl:.4f} | "
              f"Acc %{val_acc:.2f} | {ep_time:.1f}s | LR {lr_now:.2e}")

        print("  Kategori:")
        for i in sorted(idx_to_class):
            tot   = cat_total.get(i, 0); cor = cat_correct.get(i, 0)
            acc_i = 100 * cor / tot if tot else 0
            bar   = '█' * int(acc_i // 5) + '░' * (20 - int(acc_i // 5))
            print(f"    {idx_to_class[i]:<20} {bar} {acc_i:5.1f}%  (n={tot})")

        epoch_ckpt = f'model_epoch_{epoch+1:02d}.pth'
        save_checkpoint(model, class_to_idx, path=epoch_ckpt)

        if avg_vl < best_val_loss:
            best_val_loss = avg_vl; epochs_no_improve = 0
            save_checkpoint(model, class_to_idx)
        else:
            epochs_no_improve += 1
            print(f"    (No improvement: {epochs_no_improve}/{EARLY_STOP_PAT})")

        plot_epoch(history, cat_correct, cat_total, idx_to_class, epoch + 1)

        if epochs_no_improve >= EARLY_STOP_PAT:
            print(f"\n  ⛔ Early stopping — {epoch+1} epoch."); break

    tt = time.perf_counter() - start_total
    print(f"\n  Toplam süre: {tt // 60:.0f}dk {tt % 60:.1f}s")

    print("\n[5] Test değerlendirmesi...")
    model, class_to_idx, idx_to_class = load_checkpoint(device=DEVICE)
    model.eval()
    all_preds, all_true = [], []
    with torch.inference_mode():
        for images, labels in tqdm(test_loader, desc="Test"):
            images = images.to(DEVICE, non_blocking=True)
            preds  = model(images).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_true.extend(labels.numpy())

    acc = 100 * np.mean(np.array(all_preds) == np.array(all_true))
    print(f"\n  🎯 TEST Doğruluğu: %{acc:.2f}")
    print(classification_report(all_true, all_preds,
          target_names=[idx_to_class[i] for i in range(len(idx_to_class))], zero_division=0))
    plot_confusion(all_true, all_preds, idx_to_class, acc)
    print("\n✅ Tamamlandı.")


# ─────────────────────────────────────────────────────────────────────
# 11. TEK GÖRSEL TAHMİN
# ─────────────────────────────────────────────────────────────────────
def predict(image_path, ckpt_path=CKPT_PATH, device=None):
    device = device or DEVICE
    model, _, idx_to_class = load_checkpoint(ckpt_path, device)
    model.eval()
    img    = Image.open(image_path).convert('RGB')
    tensor = eval_transform(img).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor)
    probs      = torch.softmax(logits[0], dim=0)
    conf, idx  = probs.max(0)
    return {
        'kategori': idx_to_class[idx.item()],
        'güven':    f"%{conf.item() * 100:.1f}",
    }


if __name__ == '__main__':
    run_all()
