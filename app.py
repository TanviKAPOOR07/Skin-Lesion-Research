
import os
import numpy as np
import cv2
import joblib
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import ResNet18_Weights
from torchvision import transforms
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from torchvision.models.detection import retinanet_resnet50_fpn

# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Medical Imaging Triage Workstation",
    page_icon="🔬",
    layout="wide"
)

DEVICE = torch.device("cpu")

CLASS_NAMES = [
    "akiec", "bcc", "bkl", "df",
    "mel", "nv", "vasc"
]

CLASSIFIER_PATH = "checkpoints/best_resnet18.pth"
SEGMENTATION_PATH = "checkpoints/best_enhanced_resnet_unet.pth"
DETECTION_PATH = "checkpoints/detection/improved_retinanet.pth"

# ==========================================
# 2. MODEL ARCHITECTURES
# ==========================================

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.branch2 = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                3, padding=2, dilation=2, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.branch3 = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                3, padding=4, dilation=4, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.branch4 = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                3, padding=6, dilation=6, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 4, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x4 = self.branch4(x)

        combined = torch.cat(
            [x1, x2, x3, x4], dim=1
        )

        return self.project(combined)


class AttentionGate(nn.Module):
    def __init__(self, gate_channels, skip_channels, inter_channels):
        super().__init__()

        self.gate_conv = nn.Sequential(
            nn.Conv2d(
                gate_channels, inter_channels,
                kernel_size=1, bias=False
            ),
            nn.BatchNorm2d(inter_channels)
        )

        self.skip_conv = nn.Sequential(
            nn.Conv2d(
                skip_channels, inter_channels,
                kernel_size=1, bias=False
            ),
            nn.BatchNorm2d(inter_channels)
        )

        self.attention = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate, skip):
        gate_features = self.gate_conv(gate)
        skip_features = self.skip_conv(skip)

        combined = self.relu(gate_features + skip_features)
        attention_map = self.attention(combined)

        return skip * attention_map


class EnhancedResNetUNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)

        self.initial = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu
        )

        self.pool = backbone.maxpool
        self.encoder1 = backbone.layer1
        self.encoder2 = backbone.layer2
        self.encoder3 = backbone.layer3
        self.encoder4 = backbone.layer4

        self.aspp = ASPP(512, 256)

        self.up4 = nn.ConvTranspose2d(256, 256, 2, stride=2)
        self.att4 = AttentionGate(256, 256, 128)
        self.dec4 = ConvBlock(512, 128)

        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.att3 = AttentionGate(64, 128, 64)
        self.dec3 = ConvBlock(192, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.att2 = AttentionGate(32, 64, 32)
        self.dec2 = ConvBlock(96, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.att1 = AttentionGate(32, 64, 32)
        self.dec1 = ConvBlock(96, 32)

        self.up0 = nn.ConvTranspose2d(32, 32, 2, stride=2)
        self.final_conv = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        x0 = self.initial(x)
        x1 = self.encoder1(self.pool(x0))
        x2 = self.encoder2(x1)
        x3 = self.encoder3(x2)
        x4 = self.encoder4(x3)

        center = self.aspp(x4)

        d4 = self.up4(center)
        s3 = self.att4(d4, x3)
        d4 = self.dec4(torch.cat([d4, s3], dim=1))

        d3 = self.up3(d4)
        s2 = self.att3(d3, x2)
        d3 = self.dec3(torch.cat([d3, s2], dim=1))

        d2 = self.up2(d3)
        s1 = self.att2(d2, x1)
        d2 = self.dec2(torch.cat([d2, s1], dim=1))

        d1 = self.up1(d2)
        s0 = self.att1(d1, x0)
        d1 = self.dec1(torch.cat([d1, s0], dim=1))

        d0 = self.up0(d1)

        return self.final_conv(d0)


# ==========================================
# 3. LOAD TRAINED MODELS
# ==========================================



# ==========================================
# A3 ADDITIVE FUSION
# ==========================================

A3_CHECKPOINT_PATH = "checkpoints/fusion/ablation/A3_AdditiveFusion.pth"
A3_PREPROCESSING_PATH = "checkpoints/fusion/ablation/A3_preprocessing.joblib"


class A3AdditiveFusion(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()

        self.image_branch = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        self.mask_branch = nn.Sequential(
            nn.Linear(10, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 128),
            nn.ReLU()
        )

        self.adaptive_gate = nn.Sequential(
            nn.Linear(10, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        self.reliability_gate = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, image, mask, reliability):
        image_features = self.image_branch(image)
        mask_features = self.mask_branch(mask)
        fused = image_features + mask_features
        return self.classifier(fused)


def extract_morphology_features(probability):
    probability = np.clip(
        probability.astype(np.float32),
        1e-7,
        1 - 1e-7
    )

    mask = (probability >= 0.5).astype(np.uint8)
    total_pixels = mask.size
    area = int(mask.sum())
    area_ratio = area / total_pixels

    entropy_map = -(
        probability * np.log(probability)
        + (1 - probability) * np.log(1 - probability)
    )

    mean_entropy = float(entropy_map.mean())
    mean_probability = float(probability.mean())
    mean_confidence = float(
        np.mean(np.maximum(probability, 1 - probability))
    )

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    component_count = max(count - 1, 0)

    if component_count > 0:
        component_areas = stats[1:, cv2.CC_STAT_AREA]
        largest_component_ratio = (
            int(component_areas.max()) / max(area, 1)
        )
    else:
        largest_component_ratio = 0.0

    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    perimeter = max(
        [cv2.arcLength(c, True) for c in contours],
        default=0.0
    )

    compactness = (
        (4 * np.pi * area) / (perimeter ** 2)
        if perimeter > 0 else 0.0
    )

    boundary_irregularity = (
        (perimeter ** 2) / (4 * np.pi * area)
        if area > 0 else 0.0
    )

    return np.array([[
        area,
        area_ratio,
        perimeter,
        compactness,
        boundary_irregularity,
        component_count,
        largest_component_ratio,
        mean_probability,
        mean_confidence,
        mean_entropy
    ]], dtype=np.float32)


@st.cache_resource
def load_models():

    if not os.path.exists(CLASSIFIER_PATH):
        raise FileNotFoundError(CLASSIFIER_PATH)

    if not os.path.exists(SEGMENTATION_PATH):
        raise FileNotFoundError(SEGMENTATION_PATH)

    if not os.path.exists(DETECTION_PATH):
        raise FileNotFoundError(DETECTION_PATH)

    # 1. CLASSIFICATION MODEL
    classifier = models.resnet18(weights=None)
    classifier.fc = nn.Linear(512, 7)

    classifier.load_state_dict(
        torch.load(CLASSIFIER_PATH, map_location=DEVICE)
    )

    classifier.to(DEVICE)
    classifier.eval()

    # 2. SEGMENTATION MODEL
    segmenter = EnhancedResNetUNet(pretrained=False)

    segmenter.load_state_dict(
        torch.load(SEGMENTATION_PATH, map_location=DEVICE)
    )

    segmenter.to(DEVICE)
    segmenter.eval()

    # 3. RETINANET DETECTION MODEL
    detector = retinanet_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        min_size=320,
        max_size=320
    )

    old_conv = detector.head.classification_head.cls_logits
    anchors = detector.head.classification_head.num_anchors

    detector.head.classification_head.cls_logits = nn.Conv2d(
        in_channels=old_conv.in_channels,
        out_channels=anchors * 2,
        kernel_size=3,
        stride=1,
        padding=1
    )

    detector.head.classification_head.num_classes = 2

    checkpoint = torch.load(
        DETECTION_PATH,
        map_location=DEVICE
    )

    detector.load_state_dict(
        checkpoint["model_state_dict"]
    )

    detector.score_thresh = 0.05
    detector.detections_per_img = 100

    detector.to(DEVICE)
    detector.eval()

    # 4. A3 ADDITIVE FUSION MODEL
    if not os.path.exists(A3_CHECKPOINT_PATH):
        raise FileNotFoundError(A3_CHECKPOINT_PATH)

    if not os.path.exists(A3_PREPROCESSING_PATH):
        raise FileNotFoundError(A3_PREPROCESSING_PATH)

    a3_checkpoint = torch.load(
        A3_CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    a3_model = A3AdditiveFusion(num_classes=7)

    a3_model.load_state_dict(
        a3_checkpoint["model_state_dict"],
        strict=True
    )

    a3_model.to(DEVICE)
    a3_model.eval()

    a3_preprocessing = joblib.load(
        A3_PREPROCESSING_PATH
    )

    # Return all five research models and A3 preprocessing
    return (
        classifier,
        segmenter,
        detector,
        a3_model,
        a3_preprocessing
    )


# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

classification_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

segmentation_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# 5. GRAD-CAM
# ==========================================

def generate_gradcam(model, input_tensor, predicted_class):

    activations = []
    gradients = []

    def forward_hook(module, inputs, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    target_layer = model.layer4[-1]

    forward_handle = target_layer.register_forward_hook(
        forward_hook
    )

    backward_handle = target_layer.register_full_backward_hook(
        backward_hook
    )

    try:
        model.zero_grad()

        output = model(input_tensor)
        output[0, predicted_class].backward()

        weights = gradients[0].mean(
            dim=(2, 3), keepdim=True
        )

        cam = (
            weights * activations[0]
        ).sum(dim=1, keepdim=True)

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        cam -= cam.min()

        if cam.max() > 0:
            cam /= cam.max()

        return cam

    finally:
        forward_handle.remove()
        backward_handle.remove()


# ==========================================
# 6. APPLICATION INTERFACE
# ==========================================

st.title("🔬 Medical Imaging Triage & Lesion Analysis Workstation")

st.caption(
    "AI-powered Dermoscopic Image Segmentation, "
    "Classification and Explainability"
)

st.warning(
    "Research prototype only. This application is not "
    "a medical diagnostic tool and must not be used "
    "to make healthcare decisions."
)

with st.sidebar:

    st.header("Project Information")

    st.write("**Classification:** ResNet-18")
    st.write("**Segmentation:** Enhanced ResNet-18 U-Net")
    st.write("**Detection:** RetinaNet ResNet50-FPN")
    st.write("**Explainability:** Grad-CAM")

    st.write("**Datasets:** HAM10000 and ISIC 2017")

    st.divider()

    st.write("Upload a dermoscopic image to begin.")

# ==========================================
# 7. IMAGE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload Dermoscopic Skin Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    original_image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.subheader("Uploaded Image")

    st.image(
        original_image,
        width=400
    )

    if st.button("Analyze Image", type="primary"):

        try:

            (
                classifier,
                segmenter,
                detector,
                a3_model,
                a3_preprocessing
            ) = load_models()

            with st.spinner("Analyzing image..."):

                # CLASSIFICATION
                cls_input = classification_transform(
                    original_image
                ).unsqueeze(0).to(DEVICE)

                with torch.no_grad():

                    logits = classifier(cls_input)

                    probabilities = torch.softmax(
                        logits, dim=1
                    )

                    predicted_class = probabilities.argmax(
                        dim=1
                    ).item()

                confidence = probabilities[
                    0, predicted_class
                ].item()

                # SEGMENTATION
                seg_input = segmentation_transform(
                    original_image
                ).unsqueeze(0).to(DEVICE)

                with torch.no_grad():

                    mask_logits = segmenter(seg_input)

                    mask_probability = (
                        torch.sigmoid(mask_logits)[0, 0]
                        .cpu().numpy()
                    )

                    predicted_mask = (
                        torch.sigmoid(mask_logits) > 0.5
                    ).float()

                mask = predicted_mask[
                    0, 0
                ].cpu().numpy()

                # A3 ADDITIVE FUSION INFERENCE

                # Extract 512 image features using the same
                # ResNet18 feature extractor used during training.
                feature_extractor = nn.Sequential(
                    *list(classifier.children())[:-1]
                ).to(DEVICE)

                feature_extractor.eval()

                with torch.no_grad():
                    image_features = feature_extractor(
                        cls_input
                    ).flatten(1).cpu().numpy()

                # Extract 10 morphology features from the
                # original U-Net probability map.
                morphology_features = extract_morphology_features(
                    mask_probability
                )

                # Apply the saved training scalers.
                scaled_image_features = (
                    a3_preprocessing["image_scaler"].transform(
                        image_features
                    )
                )

                scaled_morphology_features = (
                    a3_preprocessing["mask_scaler"].transform(
                        morphology_features
                    )
                )

                image_tensor = torch.tensor(
                    scaled_image_features,
                    dtype=torch.float32,
                    device=DEVICE
                )

                morphology_tensor = torch.tensor(
                    scaled_morphology_features,
                    dtype=torch.float32,
                    device=DEVICE
                )

                # Reliability input is unused by A3 additive
                # fusion, but required by the model interface.
                reliability_tensor = torch.zeros(
                    (1, 6),
                    dtype=torch.float32,
                    device=DEVICE
                )

                with torch.no_grad():
                    a3_logits = a3_model(
                        image_tensor,
                        morphology_tensor,
                        reliability_tensor
                    )

                    a3_probabilities = torch.softmax(
                        a3_logits,
                        dim=1
                    )

                    a3_predicted_class = (
                        a3_probabilities.argmax(dim=1).item()
                    )

                a3_classes = a3_preprocessing["classes"]

                if list(a3_classes) != CLASS_NAMES:
                    raise ValueError(
                        "A3 class order does not match CLASS_NAMES."
                    )

                a3_confidence = a3_probabilities[
                    0, a3_predicted_class
                ].item()

                # RETINANET DETECTION
                detection_image = original_image.resize(
                    (320, 320)
                )

                detector_input = transforms.ToTensor()(
                    detection_image
                ).to(DEVICE)

                with torch.no_grad():
                    detection_output = detector(
                        [detector_input]
                    )[0]

                detection_boxes = (
                    detection_output["boxes"].cpu()
                )
                detection_scores = (
                    detection_output["scores"].cpu()
                )

                # GRAD-CAM
                cam = generate_gradcam(
                    classifier,
                    cls_input,
                    predicted_class
                )

                st.success("Analysis completed!")

            # ==================================
            # 8. CLASSIFICATION RESULTS
            # ==================================

            st.header("Classification Results")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Class",
                    CLASS_NAMES[predicted_class].upper()
                )

            with col2:
                st.metric(
                    "Model Confidence",
                    f"{confidence * 100:.2f}%"
                )

            st.subheader("Class Probabilities")

            for index, class_name in enumerate(CLASS_NAMES):

                score = probabilities[
                    0, index
                ].item()

                st.progress(
                    float(score),
                    text=f"{class_name.upper()}: {score*100:.2f}%"
                )

            # ==================================
            # A3 ADDITIVE FUSION RESULTS
            # ==================================

            st.header("A3 Additive Fusion Results")

            st.caption(
                "Experimental multimodal research model "
                "combining ResNet18 image features and "
                "U-Net-derived morphology features."
            )

            a3_col1, a3_col2 = st.columns(2)

            with a3_col1:
                st.metric(
                    "A3 Research Prediction",
                    a3_classes[a3_predicted_class].upper()
                )

            with a3_col2:
                st.metric(
                    "A3 Model Confidence",
                    f"{a3_confidence * 100:.2f}%"
                )

            st.subheader("A3 Class Probabilities")

            for index, class_name in enumerate(a3_classes):
                score = a3_probabilities[0, index].item()

                st.progress(
                    float(score),
                    text=f"{class_name.upper()}: {score * 100:.2f}%"
                )

            st.info(
                "A3 Additive Fusion is an experimental research "
                "model. Its predictions and confidence scores "
                "are not medical diagnoses."
            )

            # ==================================
            # 9. SEGMENTATION RESULTS
            # ==================================

            st.header("Lesion Segmentation")

            resized_original = original_image.resize(
                (256, 256)
            )

            original_array = (
                np.array(resized_original) / 255.0
            )

            overlay = original_array.copy()

            overlay[mask > 0] = (
                0.5 * overlay[mask > 0] +
                0.5 * np.array([1.0, 0.0, 0.0])
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.image(
                    resized_original,
                    caption="Original Image",
                    use_container_width=True
                )

            with col2:
                st.image(
                    mask,
                    caption="Predicted Mask",
                    clamp=True,
                    use_container_width=True
                )

            with col3:
                st.image(
                    overlay,
                    caption="Segmentation Overlay",
                    use_container_width=True
                )

            # ==================================
            # 10. RETINANET DETECTION RESULTS
            # ==================================

            st.header("RetinaNet Lesion Detection")

            detection_visual = original_image.resize(
                (320, 320)
            ).copy()

            draw = ImageDraw.Draw(detection_visual)

            visible_detections = 0

            for box, score in zip(
                detection_boxes,
                detection_scores
            ):
                score_value = float(score.item())

                if score_value < 0.05:
                    continue

                x1, y1, x2, y2 = [
                    int(value) for value in box.tolist()
                ]

                draw.rectangle(
                    (x1, y1, x2, y2),
                    outline="red",
                    width=3
                )

                draw.text(
                    (x1, max(0, y1 - 15)),
                    f"Lesion: {score_value:.2f}",
                    fill="red"
                )

                visible_detections += 1

            st.metric(
                "Detected Lesion Regions",
                visible_detections
            )

            st.image(
                detection_visual,
                caption="RetinaNet Detection — Red bounding boxes",
                use_container_width=True
            )

            st.caption(
                "Detection results are experimental. "
                "Bounding boxes were trained using boxes derived "
                "from segmentation masks (pseudo-annotations). "
                "They are not expert-confirmed diagnostic labels."
            )

            # ==================================
            # 11. GRAD-CAM RESULTS
            # ==================================

            st.header("Grad-CAM Explainability")

            fig, axes = plt.subplots(
                1, 2, figsize=(10, 4)
            )

            display_image = original_image.resize(
                (224, 224)
            )

            axes[0].imshow(display_image)
            axes[0].set_title("Original Image")
            axes[0].axis("off")

            axes[1].imshow(display_image)
            axes[1].imshow(
                cam,
                cmap="jet",
                alpha=0.45
            )

            axes[1].set_title("Grad-CAM Heatmap")
            axes[1].axis("off")

            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            st.info(
                "Model predictions and confidence scores are "
                "experimental outputs, not medical diagnoses. "
                "Grad-CAM is an approximate visualization of "
                "regions influencing the classifier."
            )

        except Exception as error:

            st.error(f"Analysis failed: {error}")
            st.exception(error)
