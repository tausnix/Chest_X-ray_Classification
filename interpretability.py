import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import cv2

class CXRClassifier(nn.Module):
    def __init__(self, num_classes=4):
        super(CXRClassifier, self).__init__()
        self.backbone = models.efficientnet_b0(pretrained=False)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor, target_class):
        # Forward pass
        output = self.model(input_tensor)
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass
        class_loss = output[:, target_class]
        class_loss.backward()
        
        # Get gradients and activations
        gradients = self.gradients[0].cpu().numpy()
        activations = self.activations[0].cpu().numpy()
        
        # Calculate weights
        weights = np.mean(gradients, axis=(1, 2))
        
        # Generate CAM
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # Apply ReLU
        cam = np.maximum(cam, 0)
        
        # Normalize
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam

def get_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

def overlay_heatmap(image, cam, alpha=0.5):
    """Overlay CAM heatmap on original image"""
    # Resize CAM to image size
    cam_resized = cv2.resize(cam, (image.shape[1], image.shape[0]))
    
    # Create heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Overlay
    overlayed = image * (1 - alpha) + heatmap * alpha
    overlayed = np.clip(overlayed, 0, 255).astype(np.uint8)
    
    return overlayed, heatmap

def analyze_examples(model, device, images_dir, labels_df, num_examples=5):
    """Generate GradCAM visualizations for example images"""
    
    # Get target layer (last conv layer in EfficientNet)
    target_layer = model.backbone.features[-1]
    gradcam = GradCAM(model, target_layer)
    
    transform = get_transforms()
    class_names = ['Routine', 'Non-urgent abnormal', 'Urgent', 'Critical']
    
    os.makedirs('outputs/gradcam', exist_ok=True)
    
    # Sample images from each class
    for cls in range(4):
        class_samples = labels_df[labels_df['class'] == cls].sample(
            min(num_examples, (labels_df['class'] == cls).sum()), 
            random_state=42
        )
        
        for idx, row in class_samples.iterrows():
            image_id = row['image_id']
            true_class = row['class']
            
            # Load image - image_id already includes extension
            img_path = os.path.join(images_dir, image_id)
            
            if not os.path.exists(img_path):
                continue
            
            # Original image
            img_original = Image.open(img_path).convert('RGB')
            img_array = np.array(img_original.resize((224, 224)))
            
            # Transform for model
            img_tensor = transform(img_original).unsqueeze(0).to(device)
            
            # Get prediction
            with torch.no_grad():
                output = model(img_tensor)
                probs = torch.softmax(output, dim=1)[0].cpu().numpy()
                pred_class = np.argmax(probs)
            
            # Generate GradCAM
            model.eval()
            cam = gradcam.generate_cam(img_tensor, pred_class)
            
            # Create visualization
            overlayed, heatmap = overlay_heatmap(img_array, cam, alpha=0.4)
            
            # Plot
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            axes[0].imshow(img_array)
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            axes[1].imshow(heatmap)
            axes[1].set_title('GradCAM Heatmap')
            axes[1].axis('off')
            
            axes[2].imshow(overlayed)
            axes[2].set_title('Overlay')
            axes[2].axis('off')
            
            # Add prediction info
            pred_text = f"True: {class_names[true_class]}\n"
            pred_text += f"Pred: {class_names[pred_class]}\n"
            pred_text += f"Probs: [{probs[0]:.3f}, {probs[1]:.3f}, {probs[2]:.3f}, {probs[3]:.3f}]"
            
            fig.suptitle(pred_text, fontsize=12)
            
            plt.tight_layout()
            output_path = f'outputs/gradcam/class{cls}_{image_id}.png'
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"Saved GradCAM for {image_id} (Class {cls})")

def main(args):
    device = torch.device('cpu')
    
    # Load model
    print("Loading model...")
    model = CXRClassifier(num_classes=4)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Load labels
    labels_df = pd.read_csv(args.labels_csv)
    
    print(f"Generating GradCAM visualizations for {args.num_examples} examples per class...")
    analyze_examples(model, device, args.images_dir, labels_df, args.num_examples)
    
    print("\nGradCAM analysis complete. Check outputs/gradcam/ folder.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='models/best_model.pth')
    parser.add_argument('--images_dir', default='data/images/val')
    parser.add_argument('--labels_csv', default='data/labels_val.csv')
    parser.add_argument('--num_examples', type=int, default=3)
    
    args = parser.parse_args()
    main(args)