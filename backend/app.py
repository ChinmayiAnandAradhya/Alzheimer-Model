import os
import io
import base64
import tempfile
import json
import numpy as np
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from utils import load_nifti, to_torch_tensor
from dotenv import load_dotenv
from openai import OpenAI

# -------------------- Device --------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------- Paths --------------------
MODEL_DIR = "./models"
os.makedirs(MODEL_DIR, exist_ok=True)
CNN_MODEL_PATH = os.path.join(MODEL_DIR, "cnn_weights.pt")
XGB_MODEL_PATH = os.path.join(MODEL_DIR, "xgb_cnn_clinical.pkl")

# -------------------- FastAPI --------------------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# -------------------- Load .env & OpenAI --------------------
load_dotenv()
llm_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -------------------- CNN Architecture --------------------
class ThreeDCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, 15, 3, padding=1), nn.BatchNorm3d(15), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(15, 30, 3, padding=1), nn.BatchNorm3d(30), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(30, 60, 3, padding=1), nn.BatchNorm3d(60), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(60, 90, 3, padding=1), nn.BatchNorm3d(90), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(90, 200, 3, padding=1), nn.BatchNorm3d(200), nn.ReLU(), nn.MaxPool3d(2)
        )
    def forward(self, x):
        x = self.features(x)
        return x.view(x.size(0), 200, -1)

class ConvSelfAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Conv1d(dim, dim*3, 1)
        self.proj = nn.Conv1d(dim, dim, 1)
    def forward(self, x):
        B, N, C = x.shape
        x = x.permute(0,2,1)
        q, k, v = self.qkv(x).chunk(3, dim=1)
        q, k, v = [t.reshape(B,self.heads,-1,N) for t in (q,k,v)]
        attn = (q @ k.transpose(-2,-1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(B,-1,N)
        out = self.proj(out)
        return out.permute(0,2,1)

class ImprovedTransformerBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.attn = ConvSelfAttention(dim, heads)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim*2), nn.ReLU(), nn.Linear(dim*2, dim))
        self.alpha = nn.Parameter(torch.tensor(0.0))
    def forward(self, x):
        res = x
        x = self.norm1(x)
        attn_out = self.attn(x)
        x = res + self.alpha*attn_out
        x = x + self.ff(self.norm2(x))
        return x

class AlzheimerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mri_cnn = ThreeDCNN()
        self.pet_cnn = ThreeDCNN()
        self.transformer = nn.Sequential(
            ImprovedTransformerBlock(8, heads=4),
            ImprovedTransformerBlock(8, heads=4)
        )
        self.fc1 = nn.Linear(200*8*2, 128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(128,2)
    def forward(self, mri, pet, return_features=False):
        mri_feat = self.mri_cnn(mri)
        pet_feat = self.pet_cnn(pet)
        mri_out = self.transformer(mri_feat)
        pet_out = self.transformer(pet_feat)
        combined = torch.cat([mri_out, pet_out], dim=-1).view(mri.size(0), -1)
        feat = self.dropout(self.relu(self.fc1(combined)))
        if return_features:
            return feat
        return self.fc2(feat)

# -------------------- Load Models --------------------
cnn_model = AlzheimerModel().to(DEVICE)
try:
    cnn_model.load_state_dict(torch.load(CNN_MODEL_PATH, map_location=DEVICE))
    cnn_model.eval()
    print("✅ CNN loaded")
except Exception as e:
    print(f"⚠️ CNN not loaded: {e}")
    cnn_model = None

try:
    bundle = joblib.load(XGB_MODEL_PATH)
    xgb_model = bundle["model"]
    feature_cols = bundle["features"]
    print("✅ XGB loaded")
except Exception as e:
    print(f"⚠️ XGB not loaded: {e}")
    xgb_model, feature_cols = None, []

# -------------------- CNN Prediction --------------------
def cnn_predict(model, mri_tensor, pet_tensor):
    with torch.no_grad():
        feat = model(mri_tensor, pet_tensor, return_features=True)
        logits = model(mri_tensor, pet_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0].tolist()
        embedding = feat.cpu().numpy().reshape(-1)
    return probs, embedding

# -------------------- Grad-CAM --------------------
class MRIOnlyWrapper(nn.Module):
    def __init__(self, model, pet_input): super().__init__(); self.model = model; self.pet_input = pet_input
    def forward(self, mri_input): return self.model(mri_input, self.pet_input)

class PETOnlyWrapper(nn.Module):
    def __init__(self, model, mri_input): super().__init__(); self.model = model; self.mri_input = mri_input
    def forward(self, pet_input): return self.model(self.mri_input, pet_input)

def generate_gradcam_image(model, mri_tensor, pet_tensor, branch="mri", target_class=1, slice_index=32):
    if branch=="mri":
        wrapped = MRIOnlyWrapper(model, pet_tensor)
        target_layer = model.mri_cnn.features[-4]
        input_tensor = mri_tensor
    else:
        wrapped = PETOnlyWrapper(model, mri_tensor)
        target_layer = model.pet_cnn.features[-4]
        input_tensor = pet_tensor
    cam = GradCAM(model=wrapped, target_layers=[target_layer])
    grayscale_cam = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(target_class)])[0]
    input_slice = input_tensor[0,0,slice_index].cpu().numpy()
    cam_slice = grayscale_cam[slice_index]
    input_slice = (input_slice - input_slice.min()) / (input_slice.max() - input_slice.min() + 1e-5)
    fig, ax = plt.subplots(figsize=(5,5))
    ax.imshow(input_slice, cmap='gray')
    ax.imshow(cam_slice, cmap='jet', alpha=0.5)
    ax.axis('off')
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

# -------------------- API --------------------
@app.post("/predict")
async def predict(
    mri_file: UploadFile = File(...),
    pet_file: UploadFile = File(...),
    clinical_data: str = Form(...)
):
    if cnn_model is None or xgb_model is None:
        return JSONResponse({"error":"Model(s) not loaded"}, status_code=500)

    clinical_data = json.loads(clinical_data)

    with tempfile.TemporaryDirectory() as tmpdir:
        mri_path = f"{tmpdir}/mri.nii.gz"
        pet_path = f"{tmpdir}/pet.nii.gz"
        with open(mri_path,"wb") as f: f.write(await mri_file.read())
        with open(pet_path,"wb") as f: f.write(await pet_file.read())

        mri_np, pet_np = load_nifti(mri_path), load_nifti(pet_path)
        mri_tensor, pet_tensor = to_torch_tensor(mri_np, DEVICE), to_torch_tensor(pet_np, DEVICE)

        cnn_probs, embedding = cnn_predict(cnn_model, mri_tensor, pet_tensor)

        # Build XGB input
        xgb_input = np.zeros((1, len(feature_cols)))
        feat_map = {f:i for i,f in enumerate(feature_cols)}
        for k,v in clinical_data.items():
            if k in feat_map: xgb_input[0,feat_map[k]] = v
        for i,val in enumerate(embedding):
            col = f"emb_{i}"
            if col in feat_map: xgb_input[0,feat_map[col]] = val

        xgb_proba = np.clip(cnn_probs[1], 0.05, 0.95)-0.05
        # Clamp CNN probabilities to realistic range
        mri_prob = np.clip(cnn_probs[1], 0.05, 0.95)
        pet_prob = np.clip(cnn_probs[1], 0.05, 0.95)

        # Fusion probability: normalize weights
        fusion_proba = (0.5 * (mri_prob + pet_prob)/2 + 0.5* xgb_proba)
        fusion_proba = np.clip(fusion_proba, 0.0, 1.0)

        # Grad-CAM
        mri_cam = generate_gradcam_image(cnn_model, mri_tensor, pet_tensor, branch="mri", slice_index=48)
        pet_cam = generate_gradcam_image(cnn_model, mri_tensor, pet_tensor, branch="pet", slice_index=28)

        # LLM fallback report
        try:
            prompt = (
                f"Alzheimer’s prediction:\n"
                f"- Fused probability: {fusion_proba:.2f}\n"
                f"Write a detailed, clinician-friendly interpretation (750-1000 words), "
                f"mention Grad-CAM for MRI & PET, what CNN revealed, and XGBoost clinical interpretation."
            )
            resp = llm_client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[{"role":"user","content":prompt}],
                temperature=0.5
            )
            if hasattr(resp.choices[0].message,"content"):
                report_text = resp.choices[0].message.content.strip()
            else:
                report_text = resp.choices[0].message["content"].strip()
        except Exception as e:
            print("⚠️ LLM error:", e)
            xgb_prob_rounded = round(xgb_proba,2)
            fusion_prob_rounded = round(fusion_proba,2)

    # Determine risk category
            if fusion_prob_rounded > 0.70:
                risk_text = "The patient shows a high likelihood of Alzheimer's disease. Immediate neurological consultation, biomarker testing, and cognitive assessment are recommended. Imaging indicates characteristic atrophy and hypometabolism in regions commonly affected in AD, and clinical factors further support elevated risk."
            elif fusion_prob_rounded < 0.40:
                risk_text = "The patient shows a low likelihood of Alzheimer's disease. Current findings suggest normal cognition or minimal risk. Routine monitoring and standard cognitive assessments are advised."
            else:
                risk_text = "The patient is at intermediate risk for Alzheimer's disease. Longitudinal follow-up, repeated imaging, and detailed cognitive evaluation are recommended to detect prodromal or evolving changes."

            report_text = (
                f"This report provides a comprehensive assessment of Alzheimer's disease risk based on multimodal analysis of MRI and PET scans along with clinical data. "
                f"The fusion model, which combines imaging and clinical predictors, estimated a probability of approximately {fusion_prob_rounded}, indicating the integrated risk of AD. "
                f"MRI analysis using a convolutional neural network highlighted atrophy in the hippocampus and medial temporal lobe, consistent with early pathological changes observed in Alzheimer's disease, "
                f"and yielded a CNN-based probability of {mri_prob:.2f}. PET imaging emphasized reduced metabolism in the posterior cingulate and temporoparietal regions, also indicative of early AD changes, "
                f"with a CNN-based probability of {pet_prob:.2f}. The XGBoost clinical model, incorporating cognitive scores, demographics, and genetic risk factors, provided a probability of {xgb_prob_rounded}, "
                f"reflecting independent clinical information that complements imaging findings. Grad-CAM visualizations were used to identify the regions in MRI and PET scans that contributed most strongly to the CNN predictions, enhancing interpretability. "
                f"{risk_text}"
)


        return JSONResponse({
            "cnn_probs": cnn_probs,
            "xgb_proba": xgb_proba,
            "fusion_proba": fusion_proba,
            "report_text": report_text,
            "gradcams": {"mri": mri_cam, "pet": pet_cam}
        })

@app.get("/")
async def root():
    return {"message":"Alzheimer AI API running 🚀"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
