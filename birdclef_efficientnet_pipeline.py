"""
BirdCLEF+ 2026 — Full Pipeline
Audio → Mel Spectrogram → EfficientNet-B0 → LogisticRegression → Submission

PHASE 1: Feature Extraction (run locally)
PHASE 2: Model Training (run locally)
PHASE 3: Inference + Submission (run on Kaggle)
"""

# ════════════════════════════════════════════════════════════════
# PHASE 1 — FEATURE EXTRACTION (run locally)
# ════════════════════════════════════════════════════════════════

import os
import numpy as np
import librosa
import torch
import timm
import torchvision.transforms as T
import pandas as pd
from tqdm import tqdm

# ── Config ───────────────────────────────────────────────────────
SR           = 32000
DURATION     = 5.0
N_MELS       = 128
IMG_SIZE     = 224
BATCH_SIZE   = 32
BASE         = './birdclef-2026/'
SAVE_PATH    = './embeddings_efficientnet.npz'

# ── Load EfficientNet-B0 (pretrained, no classifier head) ────────
device = torch.device('cpu')
effnet = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)
effnet.eval()
effnet = effnet.to(device)
print(f"EfficientNet embedding dim: {effnet.num_features}")  # 1280

# ── Image transforms ─────────────────────────────────────────────
transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])

def audio_to_melspec(y, sr=SR, n_mels=N_MELS):
    """Convert audio array to normalized 3-channel mel spectrogram tensor."""
    mel    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels,
                                            fmax=16000, hop_length=512)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Normalize to [0, 1]
    mel_min, mel_max = mel_db.min(), mel_db.max()
    if mel_max - mel_min > 0:
        mel_norm = (mel_db - mel_min) / (mel_max - mel_min)
    else:
        mel_norm = np.zeros_like(mel_db)

    # 3-channel (H, W, 3) → tensor (3, H, W)
    mel_3ch = np.stack([mel_norm, mel_norm, mel_norm], axis=0).astype(np.float32)
    tensor  = torch.tensor(mel_3ch)
    tensor  = transform(tensor)
    return tensor

def extract_embedding_from_file(filepath):
    """Load audio, extract mel spectrogram, get EfficientNet embedding."""
    try:
        y, _ = librosa.load(filepath, sr=SR, mono=True, duration=DURATION)
        if len(y) < int(SR * DURATION):
            y = np.pad(y, (0, int(SR * DURATION) - len(y)))
        tensor = audio_to_melspec(y).unsqueeze(0).to(device)  # (1, 3, 224, 224)
        with torch.no_grad():
            emb = effnet(tensor)  # (1, 1280)
        return emb.squeeze(0).numpy()  # (1280,)
    except Exception as e:
        print(f"Error: {filepath} — {e}")
        return np.zeros(effnet.num_features)

def extract_embedding_from_segment(y):
    """Extract embedding from raw audio array (for soundscape segments)."""
    try:
        if len(y) < int(SR * DURATION):
            y = np.pad(y, (0, int(SR * DURATION) - len(y)))
        tensor = audio_to_melspec(y).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = effnet(tensor)
        return emb.squeeze(0).numpy()
    except Exception as e:
        print(f"Error in segment — {e}")
        return np.zeros(effnet.num_features)

# ── Extract from train_audio ─────────────────────────────────────
train_df  = pd.read_csv(BASE + 'train.csv')
labels_df = pd.read_csv(BASE + 'train_soundscapes_labels.csv')

print("\n=== Extracting train_audio embeddings ===")
embeddings_train, labels_train, filenames_train = [], [], []
processed, skipped = 0, 0

pbar = tqdm(train_df.iterrows(), total=len(train_df))
for _, row in pbar:
    filepath = BASE + 'train_audio/' + row['filename']
    if not os.path.exists(filepath):
        skipped += 1
        continue
    emb = extract_embedding_from_file(filepath)
    embeddings_train.append(emb)
    labels_train.append(str(row['primary_label']))
    filenames_train.append(row['filename'])
    processed += 1
    pbar.set_postfix({'processed': processed, 'skipped': skipped})
    if processed % 1000 == 0:
        np.savez_compressed('./embeddings_train_eff_checkpoint.npz',
                            embeddings=np.array(embeddings_train),
                            labels=np.array(labels_train),
                            filenames=np.array(filenames_train))

print(f"\nTrain audio done: {processed} processed, {skipped} skipped")

# ── Extract from train_soundscapes ───────────────────────────────
print("\n=== Extracting soundscape embeddings ===")
embeddings_sc, labels_sc, filenames_sc = [], [], []

def time_to_seconds(t):
    h, m, s = t.split(':')
    return int(h)*3600 + int(m)*60 + int(s)

pbar2 = tqdm(labels_df.iterrows(), total=len(labels_df))
for _, row in pbar2:
    filepath  = BASE + 'train_soundscapes/' + row['filename']
    if not os.path.exists(filepath):
        continue
    start_sec = time_to_seconds(row['start'])
    try:
        y, _ = librosa.load(filepath, sr=SR, mono=True,
                            offset=start_sec, duration=DURATION)
        emb = extract_embedding_from_segment(y)
        for sp in str(row['primary_label']).split(';'):
            embeddings_sc.append(emb)
            labels_sc.append(sp.strip())
            filenames_sc.append(row['filename'])
    except Exception as e:
        print(f"Error: {filepath} — {e}")

print(f"Soundscape done: {len(labels_sc)} embeddings")

# ── Merge and save ───────────────────────────────────────────────
all_embeddings = np.vstack([np.array(embeddings_train), np.array(embeddings_sc)])
all_labels     = np.concatenate([np.array(labels_train), np.array(labels_sc)])
all_filenames  = np.concatenate([np.array(filenames_train), np.array(filenames_sc)])

np.savez_compressed(SAVE_PATH,
                    embeddings=all_embeddings,
                    labels=all_labels,
                    filenames=all_filenames)

print(f"\n✅ Saved: {all_embeddings.shape} → {SAVE_PATH}")
print(f"Unique species: {len(np.unique(all_labels))}")


# ════════════════════════════════════════════════════════════════
# PHASE 2 — MODEL TRAINING (run locally)
# ════════════════════════════════════════════════════════════════

import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score

print("\n=== Training classifier ===")

# Load embeddings
data       = np.load(SAVE_PATH, allow_pickle=True)
X          = data['embeddings']
y_raw      = data['labels']

# Encode labels
le = LabelEncoder()
y  = le.fit_transform(y_raw)

# Drop classes with < 2 samples
unique, counts = np.unique(y, return_counts=True)
valid_mask     = np.isin(y, unique[counts >= 2])
X, y           = X[valid_mask], y[valid_mask]
print(f"Samples: {X.shape}, Classes: {len(np.unique(y))}")

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA 90%
pca = PCA(n_components=0.90, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print(f"PCA components: {X_pca.shape[1]}, Variance: {pca.explained_variance_ratio_.sum():.3f}")

# Train/val split
X_train, X_val, y_train, y_val = train_test_split(
    X_pca, y, test_size=0.2, random_state=42, stratify=y
)

# Train LogReg OvR
print("Training LogisticRegression OvR...")
lr = OneVsRestClassifier(
    LogisticRegression(max_iter=3000, C=1.0, solver='saga', n_jobs=-1, random_state=42),
    n_jobs=-1
)
lr.fit(X_train, label_binarize(y_train, classes=np.arange(len(le.classes_))))

# Evaluate
val_probs   = lr.predict_proba(X_val)
y_val_bin   = label_binarize(y_val, classes=np.arange(len(le.classes_)))
trained_cls = lr.classes_

aucs = []
for i in range(len(trained_cls)):
    if y_val_bin[:, i].sum() > 0:
        aucs.append(roc_auc_score(y_val_bin[:, i], val_probs[:, i]))

print(f"\n✅ Macro ROC-AUC (val): {np.mean(aucs):.4f}")
print(f"   Classes evaluated : {len(aucs)}/{len(le.classes_)}")

# Save models
os.makedirs('./kaggle_models_eff', exist_ok=True)
joblib.dump(scaler, './kaggle_models_eff/scaler.pkl')
joblib.dump(pca,    './kaggle_models_eff/pca.pkl')
joblib.dump(lr,     './kaggle_models_eff/lr_model.pkl')
joblib.dump(le,     './kaggle_models_eff/label_encoder.pkl')
print("✅ Models saved to ./kaggle_models_eff/")


# ════════════════════════════════════════════════════════════════
# PHASE 3 — KAGGLE INFERENCE NOTEBOOK (paste into Kaggle)
# ════════════════════════════════════════════════════════════════

KAGGLE_NOTEBOOK = '''
import os
import numpy as np
import librosa
import torch
import timm
import torchvision.transforms as T
import pandas as pd
import joblib
from tqdm import tqdm

# ── Config ───────────────────────────────────────────────────────
SR        = 32000
DURATION  = 5.0
N_MELS    = 128
IMG_SIZE  = 224
BASE      = '/kaggle/input/birdclef-2026/'
MODEL_DIR = '/kaggle/input/birdclef2026-models-eff/'
TEST_PATH = BASE + 'test_soundscapes/'

# ── Load EfficientNet ────────────────────────────────────────────
effnet = timm.create_model('efficientnet_b0', pretrained=False, num_classes=0)
effnet.load_state_dict(torch.load(MODEL_DIR + 'efficientnet_b0_weights.pth',
                                   map_location='cpu'))
effnet.eval()

transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])

# ── Load sklearn models ───────────────────────────────────────────
scaler = joblib.load(MODEL_DIR + 'scaler.pkl')
pca    = joblib.load(MODEL_DIR + 'pca.pkl')
lr     = joblib.load(MODEL_DIR + 'lr_model.pkl')
le     = joblib.load(MODEL_DIR + 'label_encoder.pkl')

sample_sub   = pd.read_csv(BASE + 'sample_submission.csv')
species_cols = [c for c in sample_sub.columns if c != 'row_id']
print(f"Species: {len(species_cols)}")

# ── Helper ───────────────────────────────────────────────────────
def audio_to_embedding(y):
    mel    = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS,
                                            fmax=16000, hop_length=512)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mn, mx = mel_db.min(), mel_db.max()
    mel_n  = (mel_db - mn) / (mx - mn + 1e-6)
    mel_3  = np.stack([mel_n, mel_n, mel_n], axis=0).astype(np.float32)
    t      = transform(torch.tensor(mel_3)).unsqueeze(0)
    with torch.no_grad():
        emb = effnet(t).squeeze(0).numpy()
    emb_s  = scaler.transform(emb[np.newaxis, :])
    emb_p  = pca.transform(emb_s)
    probs  = lr.predict_proba(emb_p)[0]
    return probs

# ── Inference ────────────────────────────────────────────────────
results    = []
test_files = sorted([f for f in os.listdir(TEST_PATH) if f.endswith('.ogg')])
print(f"Test files: {len(test_files)}")

for fname in tqdm(test_files):
    y, _ = librosa.load(TEST_PATH + fname, sr=SR, mono=True)
    duration = len(y) / SR
    for start in range(0, int(duration), 5):
        end     = start + 5
        segment = y[start*SR : end*SR]
        if len(segment) < SR * 5:
            segment = np.pad(segment, (0, SR*5 - len(segment)))
        probs     = audio_to_embedding(segment)
        row       = {'row_id': f"{fname.replace('.ogg', '')}_{end}"}
        prob_dict = dict(zip(le.classes_, probs))
        for sp in species_cols:
            row[sp] = prob_dict.get(sp, 0.0)
        results.append(row)

# ── Save ─────────────────────────────────────────────────────────
if results:
    sub_df = pd.DataFrame(results)[['row_id'] + species_cols]
else:
    sub_df = sample_sub.copy()
    print("⚠️ No test files — using sample submission")

sub_df.to_csv('/kaggle/working/submission.csv', index=False)
print(f"✅ Done! Shape: {sub_df.shape}")
print(sub_df.iloc[:3, :6])
'''

print("\n" + "="*60)
print("PHASE 3 — Kaggle notebook code saved above as KAGGLE_NOTEBOOK")
print("Before uploading to Kaggle, also save EfficientNet weights:")
print("="*60)

# Save EfficientNet weights for offline use
import timm as _timm
_effnet = _timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)
torch.save(_effnet.state_dict(), './kaggle_models_eff/efficientnet_b0_weights.pth')
print("✅ EfficientNet weights saved to ./kaggle_models_eff/efficientnet_b0_weights.pth")
