import io, json, torch, torch.nn as nn
import torchvision.transforms as T
from fastapi import FastAPI, File, UploadFile, HTTPException
from torchvision.models import resnet50
from PIL import Image

torch.set_num_threads(2)
CLASSES = [l.strip() for l in open("classes.txt") if l.strip()]
METRICS = json.load(open("metrics.json"))

net = resnet50(weights=None)
net.fc = nn.Linear(2048, len(CLASSES))
sd = torch.load("model.pt", map_location="cpu")
net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()})
net.eval()

tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
app = FastAPI()

@app.get("/accuracy")
def accuracy():
    return METRICS

@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "invalid image")
    with torch.no_grad():
        p = net(tf(img).unsqueeze(0)).softmax(1)[0]
    i = int(p.argmax())
    return {"label": CLASSES[i], "confidence": float(p[i])}
