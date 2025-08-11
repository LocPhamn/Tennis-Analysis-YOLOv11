from ultralytics import YOLO
import torch

model = YOLO("checkpoint/best.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
output = model.track("videos/input_video.mp4", show=True,
             save=True,
             save_txt=True,
             conf=0.3,
             tracker="bytetrack.yaml",
             device = device)
