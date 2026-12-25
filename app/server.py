"""
Wardrobe AI Backend
pip install flask flask-cors ultralytics torch torchvision timm Pillow numpy
"""

import os, uuid, sqlite3, json, pickle, random
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image
import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision import models
from torchvision.models import ConvNeXt_Tiny_Weights

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=False)

@app.after_request
def add_cors_headers(response):
    """file:// üzerinden açılan sayfalar 'null' origin gönderir;
    bazı tarayıcılar bunu varsayılan CORS ayarlarıyla reddeder."""
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response

CROPS_DIR = Path("crops")
CROPS_DIR.mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

STYLE_MAP  = ["Casual", "Formal", "Sport", "Chic", "Streetwear"]
SEASON_MAP = ["4 Mevsim", "Yaz", "Kış", "İlkbahar/Sonbahar"]

# Türkçe kategori grupları
UPPER_CATS  = {"bluz","gomlek","tisort","kazak","hoodie","hirka","esofman"}
DRESS_CATS  = {"elbise","tulum"}   # tek başına yeterli (alt + üst)
LOWER_CATS  = {"pantolon","etek","sort","tayt"}
SHOE_CATS   = {"bot","cizme","sandalet","sneakers","terlik","topuklu-ayakkabi"}
OUTER_CATS  = {"ceket","kaban","mont","trenckot"}

def cat_group(cat):
    c = cat.lower()
    if c in UPPER_CATS:  return "upper"
    if c in DRESS_CATS:  return "dress"
    if c in LOWER_CATS:  return "lower"
    if c in SHOE_CATS:   return "shoe"
    if c in OUTER_CATS:  return "outer"
    return "other" 


# ── Model sınıfları ───────────────────────────────────────────────────

class CategoryNet(nn.Module):
    def __init__(self, num_categories):
        super().__init__()
        backbone = models.convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        self.features = backbone.features
        self.avgpool  = backbone.avgpool
        self.shared_conv = nn.Sequential(
            nn.Conv2d(768, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True)
        )
        self.shared_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Dropout(0.5),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.3)
        )
        self.global_shape_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(768, num_categories)
        )
        self.cat_head = nn.Sequential(
            nn.Linear(256, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, num_categories)
        )

    def forward(self, x):
        x_feat   = self.features(x)
        x_proj   = self.shared_conv(x_feat)
        x_shared = self.shared_fc(x_proj)
        return self.cat_head(x_shared) + self.global_shape_head(x_feat)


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
                self.feat_heads.append(nn.Sequential(
                    nn.Linear(2048, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, n)
                ))
            else:
                self.feat_heads.append(nn.Sequential(
                    nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(0.4),
                    nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, n)
                ))

    def forward(self, x):
        f = self.backbone(x)
        return self.cat_head(f), [h(f) for h in self.feat_heads]

    def get_embedding(self, x):
        with torch.no_grad():
            return self.backbone(x)


# ── Model bulucu ─────────────────────────────────────────────────────
def find_model(name):
    for ext in (".pt", ".pth"):
        p = f"models/{name}{ext}"
        if os.path.exists(p):
            return p
    return None


# ── Model hub ────────────────────────────────────────────────────────
class ModelHub:
    def __init__(self):
        self.yolo      = self._load_yolo()
        self.cat_model, self.class_to_idx, self.idx_to_class = self._load_category()
        self.attr_model, self.attr_to_idx, self.idx_to_attr  = self._load_attributes()
        self.fusion_model, self.fusion_meta, self.fusion_db  = self._load_fusion()

    def _load_yolo(self):
        try:
            from ultralytics import YOLO
            path = find_model("yolo_fashion")
            if path:
                print(f"[YOLO] {path} yüklendi")
                return YOLO(path)
            print("[YOLO] Model bulunamadı, fallback aktif")
        except ImportError:
            print("[YOLO] ultralytics kurulu değil")
        return None

    def _load_category(self):
        path = find_model("convnext_cat")
        if not path:
            print("[CategoryNet] Checkpoint yok")
            m = CategoryNet(6).to(DEVICE).eval()
            idx = {c: i for i, c in enumerate(["top","bottom","dress","outerwear","shoes","accessory"])}
            return m, idx, {v: k for k, v in idx.items()}
        ck  = torch.load(path, map_location=DEVICE)
        sd  = ck.get("model_state_dict") or ck.get("model_state") or ck.get("state_dict") or ck
        nc  = len(ck["class_to_idx"])
        m   = CategoryNet(nc).to(DEVICE)
        m.load_state_dict(sd)
        print(f"[CategoryNet] {path} yüklendi — {nc} kategori")
        return m.eval(), ck["class_to_idx"], ck["idx_to_class"]

    def _load_attributes(self):
        path = find_model("resnet_feat")
        if not path:
            print("[FeatureResNet] Checkpoint yok")
            return None, [], {}
        ck  = torch.load(path, map_location=DEVICE)
        sd  = ck.get("model_state_dict") or ck.get("model_state") or ck.get("state_dict") or ck
        nc  = len(ck["class_to_idx"])
        feat_num_classes = ck["feat_num_classes"]
        feat_cols        = ck["feat_cols"]
        cat_m = CategoryResNet(nc).to(DEVICE)
        m     = FeatureResNet(cat_m.backbone, nc, feat_num_classes).to(DEVICE)
        m.load_state_dict(sd)
        print(f"[FeatureResNet] {path} yüklendi — {len(feat_cols)} özellik")
        feat_classes = ck.get("feat_classes", {})
        idx_to_attr  = {col: {i: lbl for i, lbl in enumerate(lbls)}
                        for col, lbls in feat_classes.items()}
        return m.eval(), feat_cols, idx_to_attr

    def _load_fusion(self):
        """Fusion MLP + veritabani yukle."""
        model_path = find_model("kombin_uyum_fusion_modeli")
        db_path    = None
        for ext in (".pkl",):
            p = f"models/kombin_fusion_veritabani{ext}"
            if os.path.exists(p):
                db_path = p
                break

        if not model_path or not db_path:
            print("[Fusion] Model veya DB bulunamadı, atlanıyor")
            return None, None, None

        ck   = torch.load(model_path, map_location=DEVICE)
        vdim = ck.get("vector_dim", 494)

        sd_tmp = ck.get("model_state") or ck.get("model_state_dict") or ck.get("state_dict") or ck
        in_dim = sd_tmp["net.0.weight"].shape[1]
        h1     = sd_tmp["net.0.weight"].shape[0]
        h2     = sd_tmp["net.4.weight"].shape[0]
        h3     = sd_tmp["net.7.weight"].shape[0]
        print(f"[Fusion] Mimari: {in_dim} → {h1} → {h2} → {h3} → 1")

        class FusionMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(in_dim, h1), nn.BatchNorm1d(h1), nn.ReLU(), nn.Dropout(0.3),
                    nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(0.2),
                    nn.Linear(h2, h3), nn.ReLU(),
                    nn.Linear(h3, 1), nn.Sigmoid()
                )
            def forward(self, x):
                return self.net(x)

        m  = FusionMLP().to(DEVICE)
        sd = ck.get("model_state")
        if sd is None:
            sd = ck.get("model_state_dict") or ck.get("state_dict") or ck
        m.load_state_dict(sd)
        m.eval()

        meta = ck.get("metadata", {})

        with open(db_path, "rb") as f:
            raw_db = pickle.load(f)
        records = raw_db.get("records", raw_db if isinstance(raw_db, list) else [])
        db_vecs = np.array([r["fusion_embedding"] for r in records], dtype=np.float32)
        db_meta = [{"category": r.get("trusted_category", r.get("predicted_category", "")),
                    "context":  r.get("context", ""),
                    "yolo_class": r.get("yolo_class", "")}
                   for r in records]

        print(f"[Fusion] {model_path} yüklendi | DB: {len(records)} kayıt | dim={vdim}")
        return m, {"meta": meta, "db_vecs": db_vecs, "db_meta": db_meta, "vdim": vdim}, meta


hub = ModelHub()

tfm = T.Compose([
    T.Resize((224, 224)), T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ── SQLite — kaydedilmiş kombinler için kalıcı saklama ────────────────
DB_PATH = Path("wardrobe.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS saved_kombins (
            id         TEXT PRIMARY KEY,
            score      REAL,
            style      TEXT,
            season     TEXT,
            items_json TEXT NOT NULL,
            created_at TEXT DEFAULT (datetime('now', 'localtime'))
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS wardrobe_items (
            id           TEXT PRIMARY KEY,
            category     TEXT,
            label        TEXT,
            attributes_json   TEXT,
            attrs_dict_json   TEXT,
            crop_file    TEXT,
            confidence   REAL,
            emb_file     TEXT,
            created_at   TEXT DEFAULT (datetime('now', 'localtime'))
        )
    """)
    conn.commit()
    conn.close()

init_db()

EMB_DIR = Path("embeddings")
EMB_DIR.mkdir(exist_ok=True)


def db_save_wardrobe_item(record, emb):
    """Kıyafet metadata'sını SQLite'a, embedding'i .npy dosyasına yaz."""
    emb_file = f"{record['id']}.npy"
    if emb is not None:
        np.save(EMB_DIR / emb_file, emb.cpu().numpy() if hasattr(emb, "cpu") else np.array(emb))
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """INSERT OR REPLACE INTO wardrobe_items
           (id, category, label, attributes_json, attrs_dict_json, crop_file, confidence, emb_file)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (record["id"], record["category"], record["label"],
         json.dumps(record.get("attributes", [])),
         json.dumps(record.get("attrs_dict", {})),
         record["crop_file"], record.get("confidence", 0), emb_file)
    )
    conn.commit()
    conn.close()


def db_load_wardrobe():
    """Server başlarken tüm gardırobu SQLite'tan + .npy dosyalarından geri yükle.
    Crop dosyası diskte yoksa (önceden silinmiş ama kayıt temizlenmemişse)
    o kayıt otomatik olarak veritabanından da temizlenir (orphan cleanup)."""
    if not DB_PATH.exists():
        return {}
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM wardrobe_items").fetchall()
    conn.close()

    loaded = {}
    orphan_count = 0
    for r in rows:
        crop_path = CROPS_DIR / r["crop_file"]
        if not crop_path.exists():
            # Crop dosyası yok — bu kayıt geçersiz (orphan), DB'den temizle
            db_delete_wardrobe_item(r["id"])
            orphan_count += 1
            continue

        emb = None
        emb_path = EMB_DIR / r["emb_file"]
        if emb_path.exists():
            try:
                emb_np = np.load(emb_path)
                emb = torch.tensor(emb_np, dtype=torch.float32).to(DEVICE)
            except Exception as e:
                print(f"[Wardrobe DB] embedding yüklenemedi {r['id']}: {e}")

        record = {
            "id": r["id"], "category": r["category"], "label": r["label"],
            "attributes": json.loads(r["attributes_json"] or "[]"),
            "attrs_dict": json.loads(r["attrs_dict_json"] or "{}"),
            "crop_file": r["crop_file"], "confidence": r["confidence"],
            "emb": emb, "fusion_vec": None,
        }
        loaded[r["id"]] = record

    if orphan_count:
        print(f"[Wardrobe DB] {orphan_count} geçersiz kayıt (crop dosyası eksik) temizlendi")
    return loaded


def db_delete_wardrobe_item(item_id):
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT emb_file FROM wardrobe_items WHERE id = ?", (item_id,)).fetchone()
    conn.execute("DELETE FROM wardrobe_items WHERE id = ?", (item_id,))
    conn.commit()
    conn.close()
    if row:
        emb_path = EMB_DIR / row[0]
        if emb_path.exists():
            try:
                emb_path.unlink()
            except Exception:
                pass


wardrobe_db = db_load_wardrobe()
print(f"[Wardrobe DB] {len(wardrobe_db)} kayıtlı parça yüklendi")


def db_save_kombin(kombin):
    """Kombin objesini SQLite'a kaydet."""
    conn = sqlite3.connect(DB_PATH)
    kombin_id = uuid.uuid4().hex[:12]
    conn.execute(
        "INSERT INTO saved_kombins (id, score, style, season, items_json) VALUES (?, ?, ?, ?, ?)",
        (kombin_id, kombin.get("score", 0), kombin.get("style", ""),
         kombin.get("season", ""), json.dumps(kombin.get("items", [])))
    )
    conn.commit()
    conn.close()
    return kombin_id


def db_get_saved_kombins():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM saved_kombins ORDER BY created_at DESC").fetchall()
    conn.close()
    result = []
    for r in rows:
        result.append({
            "id": r["id"], "score": r["score"], "style": r["style"],
            "season": r["season"], "items": json.loads(r["items_json"]),
            "created_at": r["created_at"]
        })
    return result


def db_delete_saved_kombin(kombin_id):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute("DELETE FROM saved_kombins WHERE id = ?", (kombin_id,))
    conn.commit()
    conn.close()
    return cur.rowcount > 0


# ── Pipeline ─────────────────────────────────────────────────────────
def refine_mask_grabcut(img_rgb, mask_bin, box):
    """YOLO maskesini GrabCut ile rafine et."""
    x1, y1, x2, y2 = map(int, box)
    h, w = img_rgb.shape[:2]
    x1, y1 = max(2, x1-4), max(2, y1-4)
    x2, y2 = min(w-2, x2+4), min(h-2, y2+4)

    # GrabCut init maskesi
    gc_mask = np.zeros(img_rgb.shape[:2], np.uint8)
    # Kesin arka plan
    gc_mask[:] = cv2.GC_BGD
    # Olası ön plan = bbox içi
    gc_mask[y1:y2, x1:x2] = cv2.GC_PR_FGD
    # YOLO maskesinden kesin ön plan
    gc_mask[mask_bin == 255] = cv2.GC_FGD
    # YOLO maskesi içinde ama bbox dışı = kesin arka plan (zaten BGD)

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        rect = (x1, y1, x2-x1, y2-y1)
        cv2.grabCut(img_rgb, gc_mask, rect, bgd_model, fgd_model,
                    5, cv2.GC_INIT_WITH_MASK)
        refined = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except Exception:
        refined = mask_bin

    return refined


def yolo_crop(pil_img):
    """YOLO seg + GrabCut refinement ile temiz kıyafet kesiyor."""
    if hub.yolo is None:
        return pil_img

    img_rgb = np.array(pil_img.convert("RGB"))
    h_orig, w_orig = img_rgb.shape[:2]

    # ── 1. YOLO inference
    results = hub.yolo(img_rgb, verbose=False, conf=0.3, iou=0.4)

    best_mask, best_box, best_conf = None, None, -1
    for r in results:
        if r.masks is None:
            for box, conf in zip(r.boxes.xyxy.cpu().numpy(),
                                 r.boxes.conf.cpu().numpy()):
                if conf > best_conf:
                    best_conf, best_box = conf, box
            continue
        for mask, box, conf in zip(r.masks.data.cpu().numpy(),
                                   r.boxes.xyxy.cpu().numpy(),
                                   r.boxes.conf.cpu().numpy()):
            # En büyük alanlı tespiti seç (conf yerine alan — giysi genellikle büyük)
            area = (box[2]-box[0]) * (box[3]-box[1])
            if conf > best_conf:
                best_conf = conf
                best_mask = mask
                best_box  = box

    if best_mask is not None and best_box is not None:
        # ── 2. Maskeyi orijinal boyuta resize
        mask_rsz = cv2.resize(best_mask, (w_orig, h_orig),
                              interpolation=cv2.INTER_LINEAR)
        mask_bin = (mask_rsz > 0.45).astype(np.uint8) * 255

        # ── 3. Morfoloji: doldur + gürültü temizle
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask_bin = cv2.morphologyEx(mask_bin, cv2.MORPH_CLOSE, k_close)
        mask_bin = cv2.morphologyEx(mask_bin, cv2.MORPH_OPEN,  k_open)

        # ── 4. Sadece en büyük bağlı bileşen
        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask_bin, connectivity=8)
        if n_lab > 1:
            largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask_bin = np.where(labels == largest, 255, 0).astype(np.uint8)

        # ── 5. GrabCut refinement
        mask_bin = refine_mask_grabcut(img_rgb, mask_bin, best_box)

        # ── 6. Yeniden en büyük bileşen (GrabCut sonrası)
        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask_bin, connectivity=8)
        if n_lab > 1:
            largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask_bin = np.where(labels == largest, 255, 0).astype(np.uint8)

        # ── 7. Kenar yumuşatma
        mask_blur = cv2.GaussianBlur(mask_bin, (5, 5), 0)
        _, mask_bin = cv2.threshold(mask_blur, 100, 255, cv2.THRESH_BINARY)

        # ── 8. Kırpma alanını maske sınırına göre belirle
        rows = np.where(mask_bin.any(axis=1))[0]
        cols = np.where(mask_bin.any(axis=0))[0]
        if len(rows) == 0 or len(cols) == 0:
            return pil_img  # maske boş kaldıysa orijinali döndür
        pad = 10
        cy1 = max(0, rows[0]  - pad)
        cy2 = min(h_orig, rows[-1] + pad)
        cx1 = max(0, cols[0]  - pad)
        cx2 = min(w_orig, cols[-1] + pad)

        # ── 9. Beyaz arka plan üzerine yapıştır
        from PIL import Image as PILImage
        rgba = pil_img.convert("RGBA")
        arr  = np.array(rgba)
        arr[:, :, 3] = mask_bin
        cropped = PILImage.fromarray(arr).crop((cx1, cy1, cx2, cy2))
        bg = PILImage.new("RGB", cropped.size, (255, 255, 255))
        bg.paste(cropped, mask=cropped.split()[3])
        return bg

    # ── Bbox fallback
    if best_box is not None:
        x1, y1, x2, y2 = map(int, best_box)
        if (x2-x1) > w_orig*0.1 and (y2-y1) > h_orig*0.1:
            return pil_img.crop((x1, y1, x2, y2))

    return pil_img


def classify(crop):
    with torch.no_grad():
        t = tfm(crop.convert("RGB")).unsqueeze(0).to(DEVICE)
        probs = torch.softmax(hub.cat_model(t), dim=1)[0]
        idx   = probs.argmax().item()
    return hub.idx_to_class.get(str(idx), hub.idx_to_class.get(idx, "top")), float(probs[idx])


def get_embedding(crop):
    with torch.no_grad():
        t = tfm(crop.convert("RGB")).unsqueeze(0).to(DEVICE)
        if hub.attr_model is not None:
            return hub.attr_model.get_embedding(t)[0]
        x_feat   = hub.cat_model.features(t)
        x_proj   = hub.cat_model.shared_conv(x_feat)
        x_shared = hub.cat_model.shared_fc(x_proj)
        return x_shared[0]


# ── Kategori bazlı geçerli özellik filtresi ───────────────────────────
# feat_cols isimleri: Bel, Boy, Kapama, Kol, Paca, Stil, Yaka, Desen, Materyal, Ayakkabi
CAT_FEAT_MAP = {
    "Bluz":             {"Birlesik_Kol_Bilgisi","Birlesik_Yaka_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Detay_Desen","Birlesik_Materyal_Kumas","Birlesik_Kapama_Baglama"},
    "Gomlek":           {"Birlesik_Kol_Bilgisi","Birlesik_Yaka_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Detay_Desen","Birlesik_Materyal_Kumas","Birlesik_Kapama_Baglama"},
    "Tisort":           {"Birlesik_Kol_Bilgisi","Birlesik_Yaka_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Detay_Desen","Birlesik_Materyal_Kumas"},
    "Kazak":            {"Birlesik_Kol_Bilgisi","Birlesik_Yaka_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Detay_Desen","Birlesik_Materyal_Kumas"},
    "Hoodie":           {"Birlesik_Kol_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Detay_Desen","Birlesik_Materyal_Kumas"},
    "Hirka":            {"Birlesik_Kol_Bilgisi","Birlesik_Yaka_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Kapama_Baglama","Birlesik_Materyal_Kumas"},
    "Esofman":          {"Birlesik_Kol_Bilgisi","Birlesik_Materyal_Kumas"},
    "Pantolon":         {"Birlesik_Bel_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Paca_Bilgisi","Birlesik_Kapama_Baglama","Birlesik_Materyal_Kumas","Birlesik_Detay_Desen"},
    "Etek":             {"Birlesik_Bel_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Kapama_Baglama","Birlesik_Materyal_Kumas","Birlesik_Detay_Desen"},
    "Sort":             {"Birlesik_Bel_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Materyal_Kumas"},
    "Tayt":             {"Birlesik_Bel_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Materyal_Kumas"},
    "Elbise":           {"Birlesik_Bel_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Kol_Bilgisi","Birlesik_Yaka_Bilgisi","Birlesik_Kapama_Baglama","Birlesik_Detay_Desen","Birlesik_Materyal_Kumas","Birlesik_Stil_Siluet"},
    "Tulum":            {"Birlesik_Bel_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Kol_Bilgisi","Birlesik_Yaka_Bilgisi","Birlesik_Kapama_Baglama","Birlesik_Materyal_Kumas"},
    "Ceket":            {"Birlesik_Kol_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Kapama_Baglama","Birlesik_Detay_Desen","Birlesik_Materyal_Kumas","Birlesik_Stil_Siluet"},
    "Kaban":            {"Birlesik_Kol_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Kapama_Baglama","Birlesik_Materyal_Kumas"},
    "Mont":             {"Birlesik_Kol_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Kapama_Baglama","Birlesik_Materyal_Kumas"},
    "Trenckot":         {"Birlesik_Kol_Bilgisi","Birlesik_Boy_Bilgisi","Birlesik_Kapama_Baglama","Birlesik_Materyal_Kumas","Birlesik_Stil_Siluet"},
    "Bot":              {"Birlesik_Ayakkabi_Ozellikleri","Birlesik_Materyal_Kumas"},
    "Cizme":            {"Birlesik_Ayakkabi_Ozellikleri","Birlesik_Materyal_Kumas"},
    "Sandalet":         {"Birlesik_Ayakkabi_Ozellikleri","Birlesik_Materyal_Kumas"},
    "Sneakers":         {"Birlesik_Ayakkabi_Ozellikleri","Birlesik_Materyal_Kumas"},
    "Terlik":           {"Birlesik_Ayakkabi_Ozellikleri"},
    "Topuklu-ayakkabi": {"Birlesik_Ayakkabi_Ozellikleri","Birlesik_Materyal_Kumas"},
}

# Frontend'de gösterim için kısa Türkçe etiketler
FEAT_LABELS = {
    "Birlesik_Bel_Bilgisi":          "Bel",
    "Birlesik_Boy_Bilgisi":          "Boy",
    "Birlesik_Kalip_Fit":            "Kalıp",
    "Birlesik_Kapama_Baglama":       "Kapama",
    "Birlesik_Kol_Bilgisi":          "Kol",
    "Birlesik_Paca_Bilgisi":         "Paça",
    "Birlesik_Stil_Siluet":          "Stil",
    "Birlesik_Yaka_Bilgisi":         "Yaka",
    "Birlesik_Detay_Desen":          "Desen",
    "Birlesik_Materyal_Kumas":       "Materyal",
    "Birlesik_Ayakkabi_Ozellikleri": "Ayakkabı",
}


def get_attributes(crop, category=None):
    """Her özellik kolonu için {col: label} dict döndür.
    category verilirse, o kategoriye uygun olmayan özellikler filtrelenir."""
    if hub.attr_model is None or not hub.idx_to_attr:
        return {}
    with torch.no_grad():
        t = tfm(crop.convert("RGB")).unsqueeze(0).to(DEVICE)
        _, feat_logits = hub.attr_model(t)
    allowed = CAT_FEAT_MAP.get(category) if category else None
    attrs = {}
    for col, logits in zip(hub.attr_to_idx, feat_logits):
        if allowed is not None and col not in allowed:
            continue
        idx   = logits.argmax(dim=1).item()
        label = hub.idx_to_attr.get(col, {}).get(idx)
        if label:
            attrs[col] = str(label)
    return attrs


# ── Kural tabanlı skor ───────────────────────────────────────────────
DESENLI  = {"Baskili","Cicek Desenli","Cizgili","Ekose Desenli","Leopar Desenli",
             "Puantiye Desenli","Hayvan Desenli"}
AGIR_MAT = {"Kadife","Kurk","Triko","Pelus","Deri","Rugan","Suet","Gabardin"}
HAFIF_MAT= {"Sifon","Saten","Keten","Viskon","Poplin","Krep","Modal","Dantel"}
ORTA_MAT = {"Pamuk","Denim","Kaskorse"}

def get_attr(item, col):
    """item'ın attributes listesinden belirli bir özelliği bul."""
    feat_idx = hub.attr_to_idx  # feat_cols listesi
    if hub.attr_model is None:
        return None
    idx_to_attr = hub.idx_to_attr
    # item.attributes = [tahmin_edilen_labellar]
    attrs = item.get("attributes", [])
    # col adına göre ilgili etiketi bul
    col_classes = set(idx_to_attr.get(col, {}).values())
    for a in attrs:
        if a in col_classes:
            return a
    return None

def mat_group(mat):
    if mat in AGIR_MAT:  return "agir"
    if mat in HAFIF_MAT: return "hafif"
    return "orta"

def rule_score(items):
    """
    Kural tabanlı kombin skoru [0.0 – 1.0].
    Başlangıç: 0.5, kurallar +/- ekler, sonunda [0,1] kenetlenir.
    """
    score = 0.5
    n = len(items)
    if n == 0:
        return 0.5

    def attr(item, col):
        return item.get("attrs_dict", {}).get(col)

    all_desens = [attr(it, "Birlesik_Detay_Desen") for it in items if attr(it, "Birlesik_Detay_Desen")]
    all_matlar = [attr(it, "Birlesik_Materyal_Kumas") for it in items if attr(it, "Birlesik_Materyal_Kumas")]
    all_boylар = [attr(it, "Birlesik_Boy_Bilgisi") for it in items if attr(it, "Birlesik_Boy_Bilgisi")]
    mats_set   = set(all_matlar)

    upper_cats = {"Bluz","Gomlek","Tisort","Kazak","Hoodie","Hirka","Esofman"}
    lower_cats = {"Pantolon","Etek","Sort","Tayt"}
    outer_cats = {"Ceket","Kaban","Mont","Trenckot"}

    upper_items = [it for it in items if it["category"] in upper_cats]
    lower_items = [it for it in items if it["category"] in lower_cats]
    shoe_items  = [it for it in items if it["category"] in {"Bot","Cizme","Sandalet","Sneakers","Terlik","Topuklu-ayakkabi"}]
    outer_items = [it for it in items if it["category"] in outer_cats]

    # ── Kural 1: Desen uyumu ─────────────────────────────────────────
    desenli = [d for d in all_desens if d in DESENLI]
    duz     = [d for d in all_desens if d == "Duz"]

    if len(desenli) == 0:
        score += 0.04   # hepsi düz — sade ama güvenli
    elif len(desenli) == 1 and len(duz) >= 1:
        score += 0.12   # 1 desenli + düzler — ideal
    elif len(desenli) == 2:
        score -= 0.14
    elif len(desenli) >= 3:
        score -= 0.25

    strong = {"Leopar Desenli","Ekose Desenli","Cizgili","Puantiye Desenli","Cicek Desenli"}
    if sum(1 for d in desenli if d in strong) >= 2:
        score -= 0.18

    # ── Kural 2: Materyal ağırlık grubu ─────────────────────────────
    mat_groups = [mat_group(m) for m in all_matlar]
    agir_c  = mat_groups.count("agir")
    hafif_c = mat_groups.count("hafif")
    orta_c  = mat_groups.count("orta")

    # Hepsi aynı grup → uyumlu
    if len(set(mat_groups)) == 1 and len(mat_groups) >= 2:
        score += 0.08
    elif agir_c >= 1 and hafif_c >= 1:
        score -= 0.12   # ağır + hafif karışımı
    elif agir_c >= 3:
        score -= 0.10

    # Özel materyal kuralları
    if all_matlar.count("Denim") >= 2:
        score -= 0.20   # Canadian tuxedo
    if all_matlar.count("Deri") >= 2:
        score -= 0.18
    if all_matlar.count("Kurk") >= 2:
        score -= 0.12
    if "Triko" in mats_set and "Denim" in mats_set:
        score += 0.10
    if "Kazak" in mats_set and "Keten" in mats_set:
        score -= 0.08   # kış + yaz
    if ("Saten" in mats_set or "Sifon" in mats_set) and "Denim" in mats_set:
        score -= 0.10
    if ("Saten" in mats_set or "Sifon" in mats_set) and ("Kadife" in mats_set or "Krep" in mats_set):
        score += 0.08   # şık materyal uyumu
    if "Pamuk" in mats_set and "Denim" in mats_set:
        score += 0.06   # klasik casual

    # ── Kural 3: Üst boy proporsiyon ────────────────────────────────
    for u in upper_items:
        u_boy = attr(u, "Birlesik_Boy_Bilgisi")
        u_bel = attr(u, "Birlesik_Bel_Bilgisi") # üstte nadiren ama olabilir
        for l in lower_items:
            l_bel = attr(l, "Birlesik_Bel_Bilgisi")
            l_boy = attr(l, "Birlesik_Boy_Bilgisi")
            # Crop + Yüksek Bel — ikonik
            if u_boy == "Crop" and l_bel == "Yuksek Bel":
                score += 0.14
            # Crop + Düşük/Normal Bel — kötü proporsiyon
            elif u_boy == "Crop" and l_bel in ("Dusuk Bel","Normal Bel"):
                score -= 0.10
            # Uzun üst + Maxi alt — hacim karmaşası
            if u_boy == "Uzun" and l_boy == "Maxi":
                score -= 0.12
            # Standart/Uzun üst + Midi/Maxi — dengeli
            if u_boy in ("Standart Boy","Uzun") and l_boy in ("Midi","Maxi"):
                score += 0.06
            # Crop + Mini — çok kısa, dikkat
            if u_boy == "Crop" and l_boy == "Mini":
                score -= 0.08

    # ── Kural 4: Paça + Ayakkabı ────────────────────────────────────
    paca = next((attr(it, "Birlesik_Paca_Bilgisi") for it in lower_items if attr(it, "Birlesik_Paca_Bilgisi")), None)
    ayak = next((attr(it, "Birlesik_Ayakkabi_Ozellikleri") for it in shoe_items if attr(it, "Birlesik_Ayakkabi_Ozellikleri")), None)

    if paca and ayak:
        puan_map = {
            ("Dar Paca",    "Yuksek Topuklu"): +0.12,
            ("Dar Paca",    "Ince Topuklu"):   +0.10,
            ("Dar Paca",    "Alcak Topuklu"):  +0.08,
            ("Dar Paca",    "Duz"):            +0.04,
            ("Normal Paca", "Duz"):            +0.06,
            ("Normal Paca", "Alcak Topuklu"):  +0.08,
            ("Genis Paca",  "Duz"):            +0.10,
            ("Genis Paca",  "Platform"):       +0.08,
            ("Genis Paca",  "Yuksek Topuklu"): -0.10,
            ("Ispanyol Paca","Duz"):           +0.10,
            ("Ispanyol Paca","Platform"):      +0.08,
            ("Ispanyol Paca","Yuksek Topuklu"):-0.12,
            ("Boru Paca",   "Duz"):            +0.08,
            ("Boru Paca",   "Alcak Topuklu"):  +0.06,
            ("Kesik Paca",  "Duz"):            +0.10,
            ("Kesik Paca",  "Alcak Topuklu"):  +0.08,
            ("Bilek Boy",   "Ince Topuklu"):   +0.08,
            ("Bilek Boy",   "Alcak Topuklu"):  +0.06,
        }
        score += puan_map.get((paca, ayak), 0)

    # ── Kural 5: Ayakkabı + kategori uyumu ──────────────────────────
    if shoe_items and lower_items:
        ayak_val = attr(shoe_items[0], "Birlesik_Ayakkabi_Ozellikleri")
        lower_cat = lower_items[0]["category"]
        lower_boy = attr(lower_items[0], "Birlesik_Boy_Bilgisi")

        if ayak_val in ("Yuksek Topuklu","Ince Topuklu"):
            if lower_cat in ("Sort","Tayt") or (lower_cat == "Pantolon" and attr(lower_items[0], "Birlesik_Stil_Siluet") == "Spor"):
                score -= 0.18
            if lower_cat == "Etek" and lower_boy in ("Mini","Kisa"):
                score += 0.10
            if lower_cat == "Pantolon" and attr(lower_items[0], "Birlesik_Paca_Bilgisi") == "Dar Paca":
                score += 0.08

        if ayak_val == "Duz":  # sneaker/loafer tipi
            if lower_cat == "Etek" and lower_boy in ("Midi","Mini"):
                score += 0.06
            if lower_cat == "Pantolon":
                score += 0.04

        if ayak_val in ("Dolgu Topuklu","Platform"):
            if lower_cat in ("Sort","Tayt"):
                score += 0.06

    # Spor ayakkabı + esofman/sort — casual uyumu
    for sh in shoe_items:
        if attr(sh, "Birlesik_Ayakkabi_Ozellikleri") == "Duz":
            for other in items:
                if other["category"] in ("Esofman","Sort"):
                    score += 0.08

    # Etek + Çizme/Bot — klasik kombinasyon
    for sh in shoe_items:
        if sh["category"] in ("Cizme","Bot"):
            for l in lower_items:
                if l["category"] == "Etek":
                    l_boy = attr(l, "Birlesik_Boy_Bilgisi")
                    if l_boy in ("Mini","Kisa","Diz Ustu"):
                        score += 0.16   # kısa etek + çizme ikonik
                    elif l_boy in ("Midi",):
                        score += 0.10   # midi etek + çizme güzel
                    elif l_boy in ("Maxi",):
                        score += 0.04   # uzun etek + çizme nötr

    # Yüksek topuklu + esofman — kötü
    for sh in shoe_items:
        if attr(sh, "Birlesik_Ayakkabi_Ozellikleri") in ("Yuksek Topuklu","Ince Topuklu"):
            for other in items:
                if other["category"] in ("Esofman","Sort"):
                    score -= 0.18

    # ── Kural 6: Dış giyim + iç uyumu ───────────────────────────────
    for o in outer_items:
        o_mat = attr(o, "Birlesik_Materyal_Kumas")
        o_boy = attr(o, "Birlesik_Boy_Bilgisi")
        for u in upper_items:
            u_yaka = attr(u, "Birlesik_Yaka_Bilgisi")
            u_mat  = attr(u, "Birlesik_Materyal_Kumas")
            # Balıkçı yaka + kapalı dış giyim → yaka çakışır
            if u_yaka == "Balikci Yaka" and o.get("category") in ("Kaban","Mont"):
                score -= 0.10
            # Triko üst + kaban → kışlık uyum
            if u_mat == "Triko" and o.get("category") in ("Kaban","Mont"):
                score += 0.08
            # İnce üst + mont → mantıklı katmanlama
            if u_mat in ("Sifon","Saten","Keten") and o.get("category") == "Mont":
                score += 0.06

    # ── Kural 7: Stil/siluet tutarlılığı ────────────────────────────
    stiller = [attr(it, "Birlesik_Stil_Siluet") for it in items if attr(it, "Birlesik_Stil_Siluet")]
    if stiller:
        stil_set = set(stiller)
        if len(stil_set) == 1:
            score += 0.08   # tutarlı stil
        if "Biker" in stil_set and "A Kesim" in stil_set:
            score -= 0.12
        if "Klasik" in stil_set and "Biker" in stil_set:
            score -= 0.10
        if stiller.count("Klasik") >= 2:
            score += 0.08
        if stiller.count("A Kesim") >= 2:
            score += 0.06

    # ── Kural 8: Yaka açıklığı + üst uyumu ──────────────────────────
    for u in upper_items:
        yaka = attr(u, "Birlesik_Yaka_Bilgisi")
        kol  = attr(u, "Birlesik_Kol_Bilgisi")
        if yaka in ("Acik Omuz","Halter Yaka","Straplez") and kol in ("Uzun Kol","3/4 Kol"):
            score -= 0.08   # açık omuz + uzun kol — çelişki
        if yaka in ("V Yaka","U Yaka") and kol == "Kolsuz":
            score += 0.06   # yaz kombinasyonu
        if yaka == "Kapusonlu" and kol == "Uzun Kol":
            score += 0.04   # rahat casual

    return round(max(0.0, min(1.0, score)), 3)


# ── DINOv2 + Fusion pipeline ──────────────────────────────────────────
_dino_model = None

def get_dino_model():
    global _dino_model
    if _dino_model is None:
        try:
            _dino_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                                          verbose=False).to(DEVICE).eval()
            print("[DINOv2] Yüklendi")
        except Exception as e:
            print(f"[DINOv2] Yüklenemedi: {e}")
    return _dino_model

_dino_tfm = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def compute_dino_embedding(crop_pil):
    """224x224 crop → 384-dim DINOv2 vektörü."""
    dino = get_dino_model()
    if dino is None:
        return np.zeros(384, dtype=np.float32)
    with torch.no_grad():
        t = _dino_tfm(crop_pil.convert("RGB")).unsqueeze(0).to(DEVICE)
        feat = dino(t)
    return feat[0].cpu().numpy().astype(np.float32)


def build_fusion_vector(crop_pil, category, yolo_class="upper_body"):
    """494-dim fusion vektörü — DB ile aynı format (scale uygulanmaz)."""
    if hub.fusion_model is None:
        return None

    meta   = hub.fusion_meta["meta"]
    slices = meta.get("feature_slices", {})
    vdim   = hub.fusion_meta["vdim"]
    vec    = np.zeros(vdim, dtype=np.float32)

    # 1. DINOv2 embedding — ham değerler, scale yok
    dino_emb = compute_dino_embedding(crop_pil)
    s = slices.get("dino", (0, 384))
    vec[s[0]:s[1]] = dino_emb

    # 2. YOLO class one-hot
    yolo_map = meta.get("yolo_class_to_idx", {})
    s = slices.get("yolo_class_onehot", (384, 395))
    if yolo_class in yolo_map:
        idx = yolo_map[yolo_class]
        if s[0] + idx < s[1]:
            vec[s[0] + idx] = 1.0

    # 3. Kategori softmax probabilities
    s = slices.get("category_probs", (395, 418))
    with torch.no_grad():
        t = tfm(crop_pil.convert("RGB")).unsqueeze(0).to(DEVICE)
        logits = hub.cat_model(t)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()
    slice_len = s[1] - s[0]
    vec[s[0]:s[1]] = probs[:slice_len]

    # 4. Attribute one-hot — ResNet tahminlerinden
    feat_idx_to_attr = meta.get("feature_idx_to_attr", {})
    attr_slice_map = {
        "yaka":     slices.get("attr_yaka",    (418, 438)),
        "kol":      slices.get("attr_kol",     (438, 444)),
        "kalip":    slices.get("attr_kalip",   (444, 453)),
        "boy":      slices.get("attr_boy",     (453, 459)),
        "paca":     slices.get("attr_paca",    (459, 467)),
        "bel":      slices.get("attr_bel",     (467, 471)),
        "ayakkabi": slices.get("attr_ayakkabi",(471, 480)),
    }
    resnet_to_fusion = {
        "Yaka": "yaka", "Kol": "kol", "Boy": "boy",
        "Paca": "paca", "Bel": "bel", "Ayakkabi": "ayakkabi"
    }
    attrs = get_attributes(crop_pil, category)
    for resnet_col, fusion_col in resnet_to_fusion.items():
        label = attrs.get(resnet_col)
        if not label:
            continue
        fidx_map = feat_idx_to_attr.get(fusion_col, {})
        label_to_idx = {v: k for k, v in fidx_map.items()}
        fidx = label_to_idx.get(label)
        if fidx is not None:
            s = attr_slice_map.get(fusion_col, (0, 0))
            if s[0] + fidx < s[1]:
                vec[s[0] + fidx] = 1.0

    # 5. Context multi-hot — bilinmiyor, casual+day varsay
    ctx_map = meta.get("context_to_idx", {})
    s = slices.get("context_multihot", (480, 494))
    for ctx in ("casual", "day"):
        if ctx in ctx_map:
            cidx = ctx_map[ctx]
            if s[0] + cidx < s[1]:
                vec[s[0] + cidx] = 1.0

    return vec


def fusion_score_pair(vec_a, vec_b):
    """İki fusion vektörünü fusion MLP'ye ver, skor döndür.
    Eğitim formatı: [a | b | a-b | a*b] = 494*4 = 1976
    """
    if hub.fusion_model is None or vec_a is None or vec_b is None:
        return None
    a   = np.array(vec_a, dtype=np.float32)
    b   = np.array(vec_b, dtype=np.float32)
    inp = np.concatenate([a, b, a - b, a * b])
    t   = torch.tensor(inp, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        s = hub.fusion_model(t)
    return float(s[0][0])


def combo_score(items):
    """
    Kombinin toplam skoru.
    Fusion modeli varsa: fusion_score * 0.6 + rule_score * 0.4
    Yoksa: sadece rule_score
    """
    rule_s = rule_score(items)
    if hub.fusion_model is None:
        return rule_s

    fusion_scores = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            va = items[i].get("fusion_vec")
            vb = items[j].get("fusion_vec")
            if va is not None and vb is not None:
                fs = fusion_score_pair(va, vb)
                if fs is not None:
                    fusion_scores.append(fs)

    if not fusion_scores:
        return rule_s

    fusion_s = sum(fusion_scores) / len(fusion_scores)
    combined = fusion_s * 0.6 + rule_s * 0.4
    return round(combined, 3)


# ── Routes ────────────────────────────────────────────────────────────
@app.route("/crops/<filename>")
def serve_crop(filename):
    return send_from_directory(CROPS_DIR, filename)


@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "image gerekli"}), 400

    pil  = Image.open(request.files["image"].stream).convert("RGB")
    crop = yolo_crop(pil)   # tek kırpma

    cat, conf = classify(crop)
    emb       = get_embedding(crop)
    attrs     = get_attributes(crop, cat)

    fname = f"{uuid.uuid4().hex}.jpg"
    crop.save(CROPS_DIR / fname, quality=85)

    item_id = uuid.uuid4().hex[:12]
    # Arayüz için kısa liste, kural motoru için tam dict
    attrs_list = list(attrs.values())[:4]
    record  = {
        "id": item_id, "category": cat, "label": cat,
        "attributes": attrs_list,   # frontend gösterimi
        "attrs_dict": attrs,        # kural motoru için
        "crop_file": fname, "confidence": round(conf, 3),
    }
    # Fusion vektörü hesapla (fusion model varsa)
    fusion_vec = build_fusion_vector(crop, cat) if hub.fusion_model is not None else None

    wardrobe_db[item_id] = {**record, "emb": emb, "fusion_vec": fusion_vec}
    db_save_wardrobe_item(record, emb)
    return jsonify({"items": [record]})


@app.route("/kombins", methods=["POST"])
def generate_kombins():
    data       = request.json or {}
    item_ids   = data.get("item_ids", list(wardrobe_db.keys()))
    anchor_ids = set(data.get("anchor_ids", []))   # seçili parçalar
    items      = [wardrobe_db[i] for i in item_ids if i in wardrobe_db]

    # Gruplara ayır
    uppers = [i for i in items if cat_group(i["category"]) == "upper"]
    lowers = [i for i in items if cat_group(i["category"]) == "lower"]
    shoes  = [i for i in items if cat_group(i["category"]) == "shoe"]
    outers = [i for i in items if cat_group(i["category"]) == "outer"]
    dresses= [i for i in items if cat_group(i["category"]) == "dress"]

    print(f"[Kombin] upper={len(uppers)} lower={len(lowers)} shoe={len(shoes)} outer={len(outers)} dress={len(dresses)} anchors={len(anchor_ids)}")

    def strip(item):
        """Skorlama için emb çıkar, fusion_vec ve attrs_dict koru."""
        return {k: v for k, v in item.items() if k not in ("emb",)}

    def strip_json(item):
        """Frontend'e gönderilecek — emb, fusion_vec, attrs_dict çıkar."""
        result = {}
        for k, v in item.items():
            if k in ("emb", "fusion_vec", "attrs_dict"):
                continue
            if hasattr(v, "tolist"):
                v = v.tolist()
            result[k] = v
        return result

    combos = []

    # Kışlık parçalar — bunlar varsa dış giyim mantıklı
    KISLIK_AYAKKABI = {"Bot", "Cizme"}
    KISLIK_MATERYAL = {"Kadife", "Kurk", "Triko", "Pelus", "Gabardin"}
    YAZLIK_KOL      = {"Kolsuz", "Askili", "Straplez", "Kisa Kol"}
    YAZLIK_MATERYAL = {"Sifon", "Saten", "Keten", "Viskon", "Poplin"}

    def kombine_outer_yakisir(u_item, l_item, sh_item):
        """Dış giyim bu kombine mantıklı mı?"""
        sh_cat  = sh_item["category"] if sh_item else None
        u_attrs = u_item.get("attrs_dict", {})
        l_attrs = l_item.get("attrs_dict", {}) if l_item else {}

        # Kışlık ayakkabı varsa dış giyim mantıklı
        if sh_cat in KISLIK_AYAKKABI:
            return True
        # Kışlık materyal varsa mantıklı
        u_mat = u_attrs.get("Birlesik_Materyal_Kumas","")
        l_mat = l_attrs.get("Birlesik_Materyal_Kumas","")
        if u_mat in KISLIK_MATERYAL or l_mat in KISLIK_MATERYAL:
            return True
        # Yazlık kol veya yazlık materyal varsa HAYIR
        u_kol = u_attrs.get("Birlesik_Kol_Bilgisi","")
        if u_kol in YAZLIK_KOL:
            return False
        if u_mat in YAZLIK_MATERYAL or l_mat in YAZLIK_MATERYAL:
            return False
        # Uzun kol → nötr, dış giyim olabilir
        if u_kol in ("Uzun Kol", "3/4 Kol"):
            return True
        return False  # belirsizse ekleme

    # ── Üst + Alt + Ayakkabı
    for u in uppers:
        for l in lowers:
            for sh in shoes:
                combo_items = [strip(u), strip(l), strip(sh)]
                if outers and kombine_outer_yakisir(u, l, sh):
                    best_outer = max(outers, key=lambda o: combo_score([strip(u), strip(l), strip(sh), strip(o)]))
                    combo_items.append(strip(best_outer))
                s = combo_score(combo_items)
                combos.append({
                    "score":  s,
                    "style":  random.choice(STYLE_MAP),
                    "season": random.choice(SEASON_MAP),
                    "items":  [strip_json(it) for it in combo_items]
                })

    # ── Elbise/Tulum + Ayakkabı
    for d in dresses:
        for sh in shoes:
            combo_items = [strip(d), strip(sh)]
            d_attrs = d.get("attrs_dict", {})
            d_kol   = d_attrs.get("Birlesik_Kol_Bilgisi","")
            d_mat   = d_attrs.get("Birlesik_Materyal_Kumas","")
            yakisir = (sh["category"] in KISLIK_AYAKKABI or
                       d_mat in KISLIK_MATERYAL or
                       (d_kol in ("Uzun Kol","3/4 Kol") and d_mat not in YAZLIK_MATERYAL))
            if outers and yakisir:
                best_outer = max(outers, key=lambda o: combo_score([strip(d), strip(sh), strip(o)]))
                combo_items.append(strip(best_outer))
            s = combo_score(combo_items)
            combos.append({
                "score":  s,
                "style":  random.choice(STYLE_MAP),
                "season": random.choice(SEASON_MAP),
                "items":  [strip_json(it) for it in combo_items]
            })

    if not combos:
        all_items = uppers + lowers + shoes + outers + dresses
        for i in range(len(all_items)):
            for j in range(i+1, len(all_items)):
                combo_items = [strip(all_items[i]), strip(all_items[j])]
                combos.append({
                    "score":  combo_score(combo_items),
                    "style":  random.choice(STYLE_MAP),
                    "season": random.choice(SEASON_MAP),
                    "items":  [strip_json(it) for it in combo_items]
                })

    combos.sort(key=lambda x: x["score"], reverse=True)

    # Tekrar eden parça kombinlerini filtrele
    seen, unique = set(), []
    for c in combos:
        key = frozenset(it["id"] for it in c["items"])
        if key not in seen:
            seen.add(key)
            unique.append(c)

    # Anchor varsa: sadece en az bir anchor içeren kombinleri döndür
    if anchor_ids:
        unique = [c for c in unique
                  if any(it["id"] in anchor_ids for it in c["items"])]

    return jsonify({"kombins": unique[:20]})


@app.route("/wardrobe", methods=["GET"])
def get_wardrobe():
    return jsonify({"items": [{k: v for k, v in it.items() if k != "emb"} for it in wardrobe_db.values()]})


@app.route("/wardrobe/<item_id>", methods=["DELETE"])
def delete_wardrobe_item(item_id):
    """Tek bir parçayı gardolaptan kalıcı olarak sil."""
    removed = wardrobe_db.pop(item_id, None)
    if removed is None:
        return jsonify({"error": "Parça bulunamadı"}), 404
    crop_path = CROPS_DIR / removed.get("crop_file", "")
    if crop_path.exists():
        try:
            crop_path.unlink()
        except Exception:
            pass
    db_delete_wardrobe_item(item_id)
    return jsonify({"deleted": item_id})


@app.route("/wardrobe/bulk-delete", methods=["POST"])
def bulk_delete_wardrobe():
    """Birden fazla parçayı tek istekte sil."""
    data     = request.json or {}
    item_ids = data.get("item_ids", [])
    deleted  = []
    for item_id in item_ids:
        removed = wardrobe_db.pop(item_id, None)
        if removed is not None:
            deleted.append(item_id)
            crop_path = CROPS_DIR / removed.get("crop_file", "")
            if crop_path.exists():
                try:
                    crop_path.unlink()
                except Exception:
                    pass
            db_delete_wardrobe_item(item_id)
    return jsonify({"deleted": deleted, "count": len(deleted)})


@app.route("/wardrobe/cleanup", methods=["POST"])
def cleanup_wardrobe():
    """Crop dosyası diskte olmayan (kırık/orphan) kayıtları bellekten ve DB'den temizle."""
    removed_ids = []
    for item_id in list(wardrobe_db.keys()):
        crop_file = wardrobe_db[item_id].get("crop_file", "")
        crop_path = CROPS_DIR / crop_file
        if not crop_path.exists():
            wardrobe_db.pop(item_id, None)
            db_delete_wardrobe_item(item_id)
            removed_ids.append(item_id)
    return jsonify({"cleaned": removed_ids, "count": len(removed_ids)})


# ── Kaydedilen kombinler (SQLite) ──────────────────────────────────────
@app.route("/saved-kombins", methods=["GET"])
def get_saved_kombins():
    return jsonify({"kombins": db_get_saved_kombins()})


@app.route("/saved-kombins", methods=["POST"])
def save_kombin():
    data = request.json or {}
    if not data.get("items"):
        return jsonify({"error": "items gerekli"}), 400
    kombin_id = db_save_kombin(data)
    return jsonify({"id": kombin_id, "saved": True})


@app.route("/saved-kombins/<kombin_id>", methods=["DELETE"])
def delete_saved_kombin(kombin_id):
    ok = db_delete_saved_kombin(kombin_id)
    if not ok:
        return jsonify({"error": "Bulunamadı"}), 404
    return jsonify({"deleted": kombin_id})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok", "device": DEVICE,
        "categories": list(hub.class_to_idx.keys()),
        "models": {
            "yolo":       hub.yolo is not None,
            "category":   hub.cat_model is not None,
            "attributes": hub.attr_model is not None,
            "fusion":     hub.fusion_model is not None,
        }
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)