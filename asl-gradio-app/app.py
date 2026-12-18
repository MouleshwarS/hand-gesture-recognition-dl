from pathlib import Path
import string
from typing import cast

import gradio as gr
from gradio.themes import GoogleFont, Soft, colors, sizes
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best_sign_language_cnn.pth"
SAMPLE_DIR = APP_DIR / "sample_images"

sample_paths = [str(p) for p in sorted(SAMPLE_DIR.glob("*.png"))]


class SignLanguageCNN(nn.Module):
    def __init__(self, num_classes: int = 24):
        super().__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 512),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(
            self.conv_block3(self.conv_block2(self.conv_block1(x)))
        )


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ASL_LETTERS = [ch for ch in string.ascii_uppercase if ch not in ("J", "Z")]

model = SignLanguageCNN(num_classes=len(ASL_LETTERS)).to(device)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device, weights_only=True)
)
model.eval()

inference_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


def predict_sign(image: Image.Image):
    if image is None:
        return {}, None

    # Convert to grayscale and center-crop to square
    gray = image.convert("L")
    w, h = gray.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = gray.crop((left, top, left + side, top + side))

    # Resize to 28x28 to match Sign Language MNIST
    img_28 = cropped.resize((28, 28), Image.Resampling.BILINEAR)

    tensor = cast(torch.Tensor, inference_transform(img_28)).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    confidences = {
        ASL_LETTERS[i]: float(probs[i]) for i in range(len(ASL_LETTERS))
    }

    preview_28 = img_28.resize((224, 224), Image.Resampling.NEAREST)
    return confidences, preview_28

asl_theme = Soft(
    primary_hue=colors.teal,
    secondary_hue=colors.slate,
    neutral_hue=colors.slate,
    text_size=sizes.text_lg,  # <-- bumps the whole app up one size (sm, md, lg)
    font=[
        GoogleFont("Atkinson Hyperlegible"),
        "ui-sans-serif",
        "system-ui",
        "sans-serif",
    ],
    font_mono=[
        GoogleFont("IBM Plex Mono"),
        "ui-monospace",
        "monospace",
    ],
    radius_size=sizes.radius_md,
    spacing_size=sizes.spacing_md,
).set(
    body_background_fill="*neutral_50",
    body_background_fill_dark="*neutral_950",
    block_border_width="1px",
    block_border_color="*neutral_200",
    block_border_color_dark="*neutral_800",
    block_label_text_weight="600",
    button_primary_background_fill="*primary_600",
    button_primary_background_fill_hover="*primary_700",
    slider_color="*primary_500",
)

custom_css = """
.img-box {
    padding-top: 42px !important;
}
.img-box img {
    image-rendering: pixelated;
}
"""

demo = gr.Interface(
    fn=predict_sign,
    inputs=gr.Image(
        type="pil",
        sources=["upload", "webcam"],
        height=260,
        elem_classes=["img-box"],
        label="Upload Hand Image or Use Webcam",
    ),
    outputs=[
        gr.Label(num_top_classes=5, label="Predicted Gesture (Top 5)"),
        gr.Image(
            type="pil",
            height=260,
            interactive=False,
            elem_classes=["img-box"],
            label="Model Input Preview (28×28 Grayscale)",
        ),
    ],
    examples=sample_paths,
    examples_per_page=24,
    cache_examples=False,
    flagging_mode="never",
    title="Hand Gesture Classifier (American Sign Language MNIST)",
    description=(
        "Click any sample below to test immediately, or upload/capture your own"
        " hand gesture/sign."
    ),
)

if __name__ == "__main__":
    demo.launch(
        theme=asl_theme,
        css=custom_css,
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        pwa=True,
    )
