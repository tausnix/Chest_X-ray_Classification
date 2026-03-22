import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, f1_score
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

class CXRDataset(Dataset):
    def __init__(self, image_dir, labels_df, metadata_df, transform=None):
        self.image_dir = image_dir
        self.labels_df = labels_df
        self.metadata_df = metadata_df
        self.transform = transform
        
    def __len__(self):
        return len(self.labels_df)
    
    def __getitem__(self, idx):
        row = self.labels_df.iloc[idx]
        image_id = row['image_id']
        label = int(row['class'])
        
        # image_id already includes extension
        img_path = os.path.join(self.image_dir, image_id)
        
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label, image_id

class CXRClassifier(nn.Module):
    def __init__(self, num_classes=4, pretrained=True):
        super(CXRClassifier, self).__init__()
        # Using EfficientNet-B0 for good performance with reasonable computational cost
        self.backbone = models.efficientnet_b0(pretrained=pretrained)
        
        # Replace classifier
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

def get_transforms(mode='train'):
    if mode == 'train':
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])

def compute_metrics(y_true, y_pred_probs):
    """Compute evaluation metrics"""
    y_pred_class = np.argmax(y_pred_probs, axis=1)
    
    # Binary: urgent-or-critical (classes 2,3) vs rest
    y_binary = (y_true >= 2).astype(int)
    score_binary = y_pred_probs[:, 2] + y_pred_probs[:, 3]
    
    metrics = {
        'auprc': average_precision_score(y_binary, score_binary),
        'auroc': roc_auc_score(y_binary, score_binary),
        'log_loss': log_loss(y_true, y_pred_probs),
        'macro_f1': f1_score(y_true, y_pred_class, average='macro')
    }
    
    return metrics

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for images, labels, _ in tqdm(dataloader, desc='Training'):
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        probs = torch.softmax(outputs, dim=1).detach().cpu().numpy()
        all_preds.append(probs)
        all_labels.append(labels.cpu().numpy())
    
    all_preds = np.vstack(all_preds)
    all_labels = np.concatenate(all_labels)
    
    metrics = compute_metrics(all_labels, all_preds)
    metrics['loss'] = total_loss / len(dataloader)
    
    return metrics

def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels, _ in tqdm(dataloader, desc='Validation'):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            all_preds.append(probs)
            all_labels.append(labels.cpu().numpy())
    
    all_preds = np.vstack(all_preds)
    all_labels = np.concatenate(all_labels)
    
    metrics = compute_metrics(all_labels, all_preds)
    metrics['loss'] = total_loss / len(dataloader)
    
    return metrics

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("Loading data...")
    train_labels = pd.read_csv(args.train_labels)
    val_labels = pd.read_csv(args.val_labels)
    metadata = pd.read_csv(args.metadata)
    
    print(f"Train samples: {len(train_labels)}")
    print(f"Val samples: {len(val_labels)}")
    print(f"Class distribution (train):\n{train_labels['class'].value_counts().sort_index()}")
    
    # Create datasets
    train_dataset = CXRDataset(
        args.train_images, train_labels, metadata, 
        transform=get_transforms('train')
    )
    val_dataset = CXRDataset(
        args.val_images, val_labels, metadata,
        transform=get_transforms('val')
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, 
        shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=4, pin_memory=True
    )
    
    # Create model
    print("Creating model...")
    model = CXRClassifier(num_classes=4, pretrained=True).to(device)
    
    # Class weights for imbalanced data
    class_counts = train_labels['class'].value_counts().sort_index().values
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * len(class_counts)
    class_weights = torch.FloatTensor(class_weights).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )
    
    # Training loop
    best_auprc = 0
    history = []
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device)
        
        scheduler.step(val_metrics['auprc'])
        
        print(f"Train - Loss: {train_metrics['loss']:.4f}, AUPRC: {train_metrics['auprc']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f}, AUPRC: {val_metrics['auprc']:.4f}, "
              f"AUROC: {val_metrics['auroc']:.4f}, Macro-F1: {val_metrics['macro_f1']:.4f}")
        
        history.append({
            'epoch': epoch + 1,
            'train': train_metrics,
            'val': val_metrics
        })
        
        # Save best model
        if val_metrics['auprc'] > best_auprc:
            best_auprc = val_metrics['auprc']
            os.makedirs(args.output_dir, exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_metrics': val_metrics,
            }, os.path.join(args.output_dir, 'best_model.pth'))
            print(f"Saved best model with AUPRC: {best_auprc:.4f}")
    
    # Save training history
    with open(os.path.join(args.output_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\nTraining complete. Best validation AUPRC: {best_auprc:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_images', default='data/images/train')
    parser.add_argument('--val_images', default='data/images/val')
    parser.add_argument('--train_labels', default='data/labels_train.csv')
    parser.add_argument('--val_labels', default='data/labels_val.csv')
    parser.add_argument('--metadata', default='data/metadata.csv')
    parser.add_argument('--output_dir', default='models')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-4)
    
    args = parser.parse_args()
    main(args)