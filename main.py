from fastapi import FastAPI, UploadFile, File, HTTPException
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image

classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']


class Trash(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((16, 16)),

        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((8, 8)),

        nn.Conv2d(256, 512, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((4, 4))
    )

    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(512 * 4 * 4, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(512, 6)
    )

  def forward(self, image):
    image = self.first(image)
    image = self.second(image)
    return image

transforms_data = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

image_app = FastAPI()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Trash()
model.load_state_dict(torch.load('trash_model.pth', map_location=device))
model.to(device)
model.eval()

@image_app.post('/Trash')
async def check_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code=400, detail='Файл не добавлен')

        img = Image.open(io.BytesIO(image_data)).convert('RGB')
        img_tensor = transforms_data(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()

        return {'Answer': classes[pred]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == '__main__':
    uvicorn.run(image_app, host='127.0.0.1', port=8000)