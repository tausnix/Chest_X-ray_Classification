import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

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

def generate_predictions(model, device, images_dir, labels_df):
    """Generate predictions for all images"""
    transform = get_transforms()
    
    predictions = []
    true_labels = []
    image_ids = []
    
    model.eval()
    with torch.no_grad():
        for idx, row in labels_df.iterrows():
            image_id = row['image_id']
            true_label = row['class']
            
            # Load image - image_id already includes extension
            img_path = os.path.join(images_dir, image_id)
            
            if not os.path.exists(img_path):
                continue
            
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img).unsqueeze(0).to(device)
            
            # Predict
            output = model(img_tensor)
            probs = torch.softmax(output, dim=1)[0].cpu().numpy()
            pred_class = np.argmax(probs)
            
            predictions.append({
                'image_id': image_id,
                'true_class': true_label,
                'pred_class': pred_class,
                'p0': probs[0],
                'p1': probs[1],
                'p2': probs[2],
                'p3': probs[3],
                'confidence': probs[pred_class]
            })
    
    return pd.DataFrame(predictions)

def plot_confusion_matrix(y_true, y_pred, output_path):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=[0, 1, 2, 3], 
                yticklabels=[0, 1, 2, 3])
    plt.xlabel('Predicted Class')
    plt.ylabel('True Class')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrix to {output_path}")

def analyze_errors(results_df):
    """Analyze error patterns"""
    print("\n" + "=" * 60)
    print("ERROR ANALYSIS")
    print("=" * 60)
    
    # Overall accuracy
    correct = (results_df['true_class'] == results_df['pred_class']).sum()
    total = len(results_df)
    accuracy = correct / total
    print(f"\nOverall Accuracy: {accuracy:.4f} ({correct}/{total})")
    
    # Errors by type
    errors = results_df[results_df['true_class'] != results_df['pred_class']]
    print(f"\nTotal Errors: {len(errors)} ({len(errors)/total*100:.2f}%)")
    
    # Error breakdown
    print("\nError Breakdown:")
    print("-" * 60)
    
    error_types = {}
    for _, row in errors.iterrows():
        true_cls = int(row['true_class'])
        pred_cls = int(row['pred_class'])
        key = f"{true_cls}→{pred_cls}"
        error_types[key] = error_types.get(key, 0) + 1
    
    for error_type, count in sorted(error_types.items(), key=lambda x: -x[1]):
        pct = count / len(errors) * 100
        print(f"  {error_type}: {count:4d} ({pct:5.2f}% of errors)")
    
    # Critical misses (false negatives for urgent/critical)
    critical_misses = errors[(errors['true_class'] >= 2) & (errors['pred_class'] < 2)]
    print(f"\n⚠️  CRITICAL MISSES (urgent/critical → routine/non-urgent): {len(critical_misses)}")
    
    if len(critical_misses) > 0:
        print("   Top 5 critical misses by confidence:")
        top_misses = critical_misses.nlargest(5, 'confidence')
        for idx, row in top_misses.iterrows():
            print(f"   - {row['image_id']}: True={row['true_class']}, "
                  f"Pred={row['pred_class']}, Conf={row['confidence']:.3f}")
    
    # Over-triage (false positives for urgent/critical)
    over_triage = errors[(errors['true_class'] < 2) & (errors['pred_class'] >= 2)]
    print(f"\n📢 OVER-TRIAGE (routine/non-urgent → urgent/critical): {len(over_triage)}")
    
    # Confidence analysis
    print("\n" + "=" * 60)
    print("CONFIDENCE ANALYSIS")
    print("=" * 60)
    
    correct_preds = results_df[results_df['true_class'] == results_df['pred_class']]
    incorrect_preds = results_df[results_df['true_class'] != results_df['pred_class']]
    
    print(f"\nMean confidence (correct): {correct_preds['confidence'].mean():.4f}")
    print(f"Mean confidence (incorrect): {incorrect_preds['confidence'].mean():.4f}")
    
    # Low confidence correct predictions
    low_conf_correct = correct_preds[correct_preds['confidence'] < 0.5]
    print(f"\nLow confidence correct predictions (<0.5): {len(low_conf_correct)}")
    
    # High confidence errors
    high_conf_errors = incorrect_preds[incorrect_preds['confidence'] > 0.7]
    print(f"High confidence errors (>0.7): {len(high_conf_errors)}")
    
    if len(high_conf_errors) > 0:
        print("\nTop 5 high-confidence errors:")
        for idx, row in high_conf_errors.nlargest(5, 'confidence').iterrows():
            print(f"  - {row['image_id']}: True={row['true_class']}, "
                  f"Pred={row['pred_class']}, Conf={row['confidence']:.3f}")

def analyze_per_class_performance(results_df):
    """Analyze performance per class"""
    print("\n" + "=" * 60)
    print("PER-CLASS PERFORMANCE")
    print("=" * 60)
    
    y_true = results_df['true_class']
    y_pred = results_df['pred_class']
    
    report = classification_report(y_true, y_pred, 
                                   target_names=['Class 0', 'Class 1', 'Class 2', 'Class 3'],
                                   digits=4)
    print("\n" + report)

def visualize_difficult_cases(results_df, images_dir, num_cases=5):
    """Visualize most difficult cases"""
    os.makedirs('outputs/error_cases', exist_ok=True)
    
    # Get errors sorted by confidence
    errors = results_df[results_df['true_class'] != results_df['pred_class']]
    errors = errors.sort_values('confidence', ascending=False)
    
    class_names = ['Routine', 'Non-urgent', 'Urgent', 'Critical']
    
    for idx, row in errors.head(num_cases).iterrows():
        image_id = row['image_id']
        
        img_path = os.path.join(images_dir, f"{image_id}.png")
        if not os.path.exists(img_path):
            img_path = os.path.join(images_dir, f"{image_id}.jpg")
        
        if not os.path.exists(img_path):
            continue
        
        img = Image.open(img_path).convert('RGB')
        
        plt.figure(figsize=(10, 6))
        plt.imshow(img)
        plt.axis('off')
        
        true_cls = int(row['true_class'])
        pred_cls = int(row['pred_class'])
        
        title = f"Image: {image_id}\n"
        title += f"True: Class {true_cls} ({class_names[true_cls]})\n"
        title += f"Pred: Class {pred_cls} ({class_names[pred_cls]})\n"
        title += f"Confidence: {row['confidence']:.3f}\n"
        title += f"Probs: [{row['p0']:.3f}, {row['p1']:.3f}, {row['p2']:.3f}, {row['p3']:.3f}]"
        
        plt.title(title, fontsize=10, loc='left')
        
        output_path = f"outputs/error_cases/error_{image_id}.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved error case: {output_path}")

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
    
    print(f"Generating predictions for {len(labels_df)} images...")
    results_df = generate_predictions(model, device, args.images_dir, labels_df)
    
    # Save results
    os.makedirs('outputs', exist_ok=True)
    results_df.to_csv('outputs/validation_predictions_detailed.csv', index=False)
    print("Saved detailed predictions to outputs/validation_predictions_detailed.csv")
    
    # Confusion matrix
    plot_confusion_matrix(results_df['true_class'], results_df['pred_class'], 
                         'outputs/confusion_matrix.png')
    
    # Error analysis
    analyze_errors(results_df)
    
    # Per-class performance
    analyze_per_class_performance(results_df)
    
    # Visualize difficult cases
    if args.visualize_errors:
        print("\nVisualizing difficult cases...")
        visualize_difficult_cases(results_df, args.images_dir, num_cases=10)
    
    print("\n" + "=" * 60)
    print("ERROR ANALYSIS COMPLETE")
    print("=" * 60)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='models/best_model.pth')
    parser.add_argument('--images_dir', default='data/images/val')
    parser.add_argument('--labels_csv', default='data/labels_val.csv')
    parser.add_argument('--visualize_errors', action='store_true',
                       help='Generate visualizations of error cases')
    
    args = parser.parse_args()
    main(args)