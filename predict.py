import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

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

def get_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

def load_model(checkpoint_path, device):
    """Load trained model from checkpoint"""
    model = CXRClassifier(num_classes=4)
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model

def predict_batch(model, images, device):
    """Generate predictions for a batch of images"""
    with torch.no_grad():
        images = images.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
    return probs

def main(args):
    # Force CPU inference
    device = torch.device('cpu')
    print(f"Running inference on: {device}")
    
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = load_model(args.checkpoint, device)
    
    # Get list of images
    image_files = [f for f in os.listdir(args.images_dir) 
                   if f.endswith(('.png', '.jpg', '.jpeg'))]
    image_ids = [os.path.splitext(f)[0] for f in image_files]
    
    print(f"Found {len(image_files)} images to process")
    
    # Load metadata if provided (optional, for potential use)
    metadata = None
    if args.metadata_csv and os.path.exists(args.metadata_csv):
        metadata = pd.read_csv(args.metadata_csv)
        print(f"Loaded metadata with {len(metadata)} entries")
    
    # Prepare transforms
    transform = get_transforms()
    
    # Process images
    predictions = []
    batch_size = 32
    
    for i in tqdm(range(0, len(image_files), batch_size), desc='Processing'):
        batch_files = image_files[i:i+batch_size]
        batch_ids = image_ids[i:i+batch_size]
        
        # Load and transform images
        batch_images = []
        for img_file in batch_files:
            img_path = os.path.join(args.images_dir, img_file)
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img)
            batch_images.append(img_tensor)
        
        batch_tensor = torch.stack(batch_images)
        
        # Get predictions
        batch_probs = predict_batch(model, batch_tensor, device)
        
        # Store results
        for img_id, probs in zip(batch_ids, batch_probs):
            predictions.append({
                'image_id': img_id,
                'p0': probs[0],
                'p1': probs[1],
                'p2': probs[2],
                'p3': probs[3]
            })
    
    # Create output dataframe
    df_predictions = pd.DataFrame(predictions)
    
    # Verify probabilities sum to 1 (within numerical precision)
    prob_sums = df_predictions[['p0', 'p1', 'p2', 'p3']].sum(axis=1)
    assert all(abs(prob_sums - 1.0) < 1e-5), "Probabilities do not sum to 1"
    
    # Save predictions
    os.makedirs(os.path.dirname(args.out_csv) if os.path.dirname(args.out_csv) else '.', exist_ok=True)
    df_predictions.to_csv(args.out_csv, index=False)
    print(f"\nPredictions saved to {args.out_csv}")
    print(f"Total predictions: {len(df_predictions)}")
    
    # Display sample predictions
    print("\nSample predictions:")
    print(df_predictions.head())

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate predictions for chest X-ray triage classification')
    parser.add_argument('--images_dir', type=str, required=True,
                       help='Directory containing test images')
    parser.add_argument('--metadata_csv', type=str, default=None,
                       help='Path to metadata CSV file (optional)')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint file')
    parser.add_argument('--out_csv', type=str, required=True,
                       help='Output CSV file path for predictions')
    
    args = parser.parse_args()
    main(args)