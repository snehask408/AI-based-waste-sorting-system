from torchvision import transforms
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch import optim
from PIL import Image
from network import Net


def to_device(data, device):
    """Move tensor(s) to chosen device."""
    if isinstance(data, (list, tuple)):
        return [to_device(x, device) for x in data]
    return data.to(device, non_blocking=True)


class DeviceDataLoader:
    """Wrap a dataloader to move data to a device."""
    def __init__(self, dl, device):
        self.dl = dl
        self.device = device

    def __iter__(self):
        """Yield a batch of data after moving it to the device."""
        for b in self.dl:
            yield to_device(b, self.device)

    def __len__(self):
        """Return the number of batches."""
        return len(self.dl)


class MyModel:
    def __init__(self, trained_weights: str, device: str):
        self.net = Net()
        self.weights = trained_weights
        self.device = torch.device("cuda:0" if device == "cuda" else "cpu")
        self._initialize()

    def _initialize(self):
        """Load model weights and move to the selected device."""
        try:
            if not torch.cuda.is_available():
                self.net.load_state_dict(torch.load(self.weights, map_location=torch.device("cpu"))["state_dict"])
            else:
                self.net.load_state_dict(torch.load(self.weights)["state_dict"])
            print("Model weights loaded successfully.")
        except Exception as e:
            print(f"Error loading weights: {e}")
            return None

        self.net.eval()
        self.net.to(self.device)

    def infer(self, path):
        """Perform inference on a given image."""
        img = Image.open(path).convert("RGB")  # Ensure the image is in RGB format

        preprocess = transforms.Compose([
            transforms.Resize((300, 300)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        image_tensor = preprocess(img)

        # Create a mini-batch as expected by the model
        input_batch = to_device(image_tensor.unsqueeze(0), self.device)

        with torch.no_grad():
            output = self.net(input_batch)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)  # Convert to probabilities
            confidence, index = torch.max(probabilities, dim=0)

        return index.item(), confidence.item()