import io
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

# ====================== KONFIGURASI ======================
MODEL_PATH = "best.pth"

# Urutan sama dengan train_ds.classes di notebook (urut abjad nama folder)
CLASS_NAMES = [
    "anthracnose_disease",   # 0
    "canker_disease",        # 1
    "mealybug_infestation",  # 2
    "pink_disease",          # 3
    "stem_blight",           # 4
    "yellow_leaf",           # 5
]
# =========================================================

INPUT_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ---------------- ARSITEKTUR (salinan dari notebook) ----------------
def channel_shuffle(x, groups):
    b, c, h, w = x.data.size()
    x = x.view(b, groups, c // groups, h, w)
    x = torch.transpose(x, 1, 2).contiguous()
    return x.view(b, -1, h, w)


class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction_ratio=4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1)
        return x * y.expand_as(x)


class FeatureRefinementBlock(nn.Module):
    def __init__(self, in_channels, out_channels, expansion_ratio, stride=1, dropout_rate=0.2):
        super().__init__()
        self.stride = stride
        self.use_res_connect = stride == 1 and in_channels == out_channels
        hidden_dim = in_channels * expansion_ratio
        self.expand = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
        )
        self.depthwise = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Dropout2d(p=dropout_rate),
        )
        self.se = SEBlock(hidden_dim)
        self.project = nn.Sequential(
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        out = self.project(self.se(self.depthwise(self.expand(x))))
        out = channel_shuffle(out, groups=2)
        return x + out if self.use_res_connect else out


class DurianLSNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.stage1 = FeatureRefinementBlock(64, 128, expansion_ratio=2, dropout_rate=0.2)
        self.transition = nn.Sequential(
            nn.Conv2d(128, 256, 3, 2, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.stage2 = FeatureRefinementBlock(256, 256, expansion_ratio=2, dropout_rate=0.2)
        self.last_conv = nn.Sequential(
            nn.Conv2d(256, 512, 1, 1, 0, bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=0.4)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.transition(x)
        x = self.stage2(x)
        x = self.last_conv(x)
        x = torch.flatten(self.pool(x), 1)
        return self.classifier(self.dropout(x))


# ---------------- LOAD MODEL (sekali saat server start) ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DurianLSNet(num_classes=len(CLASS_NAMES)).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.eval()  # WAJIB: matikan dropout, pakai statistik BatchNorm hasil training

# Sama dengan eval_tf di notebook (tanpa augmentasi)
eval_tf = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# ---------------- API ----------------
app = FastAPI(title="Durian LSNet API")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


@app.get("/")
def home():
    return {"status": "API jalan!", "device": str(device)}


@app.get("/classes")
def classes():
    return {"num_classes": len(CLASS_NAMES), "classes": CLASS_NAMES}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    top_k: int = Query(3, ge=1, description="Jumlah prediksi teratas"),
):
    # 1. Terima input + validasi
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="File bukan gambar yang valid")

    # 2. Preprocessing
    x = eval_tf(img).unsqueeze(0).to(device)

    # 3. Inference
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu()

    # 4. Susun output
    k = min(top_k, len(CLASS_NAMES))
    top_p, top_i = torch.topk(probs, k)
    top_list = [
        {"label": CLASS_NAMES[int(i)], "confidence": round(float(p), 4)}
        for p, i in zip(top_p, top_i)
    ]

    return {
        "prediction": top_list[0]["label"],
        "confidence": top_list[0]["confidence"],
        "top_k": top_list,
        "probabilities": {c: round(float(p), 4) for c, p in zip(CLASS_NAMES, probs)},
    }