import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from collections import Counter

def load_data():
    """Load all data files"""
    train_labels = pd.read_csv('data/labels_train.csv')
    val_labels = pd.read_csv('data/labels_val.csv')
    metadata = pd.read_csv('data/metadata.csv')
    splits = pd.read_csv('data/splits.csv')
    
    return train_labels, val_labels, metadata, splits

def analyze_class_distribution(train_labels, val_labels):
    """Analyze class distribution across splits"""
    print("=" * 60)
    print("CLASS DISTRIBUTION ANALYSIS")
    print("=" * 60)
    
    print("\nTraining Set:")
    train_dist = train_labels['class'].value_counts().sort_index()
    for cls, count in train_dist.items():
        pct = count / len(train_labels) * 100
        print(f"  Class {cls}: {count:5d} ({pct:5.2f}%)")
    
    print(f"\nTotal training samples: {len(train_labels)}")
    
    print("\nValidation Set:")
    val_dist = val_labels['class'].value_counts().sort_index()
    for cls, count in val_dist.items():
        pct = count / len(val_labels) * 100
        print(f"  Class {cls}: {count:5d} ({pct:5.2f}%)")
    
    print(f"\nTotal validation samples: {len(val_labels)}")
    
    # Imbalance ratio
    print("\nClass Imbalance Analysis:")
    print(f"  Max/Min ratio (train): {train_dist.max() / train_dist.min():.2f}x")
    print(f"  Max/Min ratio (val): {val_dist.max() / val_dist.min():.2f}x")
    
    return train_dist, val_dist

def analyze_image_properties(image_dir, labels_df, sample_size=100):
    """Analyze image dimensions and properties"""
    print("\n" + "=" * 60)
    print("IMAGE PROPERTIES ANALYSIS")
    print("=" * 60)
    
    widths, heights, aspects = [], [], []
    
    # Sample images
    sampled_ids = labels_df['image_id'].sample(min(sample_size, len(labels_df)), random_state=42)
    
    for img_id in sampled_ids:
        # image_id already includes extension
        img_path = os.path.join(image_dir, img_id)
        
        if os.path.exists(img_path):
            img = Image.open(img_path)
            w, h = img.size
            widths.append(w)
            heights.append(h)
            aspects.append(w / h)
    
    print(f"\nSampled {len(widths)} images:")
    print(f"  Width  - Min: {min(widths):4d}, Max: {max(widths):4d}, Mean: {np.mean(widths):.1f}")
    print(f"  Height - Min: {min(heights):4d}, Max: {max(heights):4d}, Mean: {np.mean(heights):.1f}")
    print(f"  Aspect - Min: {min(aspects):.2f}, Max: {max(aspects):.2f}, Mean: {np.mean(aspects):.2f}")
    
    return widths, heights, aspects

def analyze_metadata(metadata):
    """Analyze metadata fields"""
    print("\n" + "=" * 60)
    print("METADATA ANALYSIS")
    print("=" * 60)
    
    print(f"\nMetadata columns: {list(metadata.columns)}")
    print(f"Total entries: {len(metadata)}")
    
    for col in metadata.columns:
        if col != 'image_id':
            print(f"\n{col}:")
            # Check if column is numeric
            if pd.api.types.is_numeric_dtype(metadata[col]):
                print(f"  Min: {metadata[col].min()}, Max: {metadata[col].max()}")
                print(f"  Mean: {metadata[col].mean():.2f}, Std: {metadata[col].std():.2f}")
            else:
                # Handle categorical/string columns
                value_counts = metadata[col].value_counts()
                print(f"  Unique values: {len(value_counts)}")
                print(f"  Top 5:")
                for val, count in value_counts.head().items():
                    print(f"    {val}: {count}")

def visualize_distributions(train_dist, val_dist):
    """Create visualization plots"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Training distribution
    axes[0].bar(train_dist.index, train_dist.values, color='steelblue', alpha=0.7)
    axes[0].set_xlabel('Class')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Training Set Class Distribution')
    axes[0].set_xticks([0, 1, 2, 3])
    axes[0].grid(axis='y', alpha=0.3)
    
    # Validation distribution
    axes[1].bar(val_dist.index, val_dist.values, color='coral', alpha=0.7)
    axes[1].set_xlabel('Class')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Validation Set Class Distribution')
    axes[1].set_xticks([0, 1, 2, 3])
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('outputs/class_distribution.png', dpi=150, bbox_inches='tight')
    print("\nSaved visualization to outputs/class_distribution.png")

def urgent_vs_nonurgent_analysis(train_labels, val_labels):
    """Analyze binary grouping: urgent/critical vs routine/non-urgent"""
    print("\n" + "=" * 60)
    print("BINARY TRIAGE ANALYSIS (Urgent/Critical vs Rest)")
    print("=" * 60)
    
    train_urgent = (train_labels['class'] >= 2).sum()
    train_nonurgent = (train_labels['class'] < 2).sum()
    
    val_urgent = (val_labels['class'] >= 2).sum()
    val_nonurgent = (val_labels['class'] < 2).sum()
    
    print(f"\nTraining Set:")
    print(f"  Non-urgent (classes 0,1): {train_nonurgent} ({train_nonurgent/len(train_labels)*100:.2f}%)")
    print(f"  Urgent/Critical (classes 2,3): {train_urgent} ({train_urgent/len(train_labels)*100:.2f}%)")
    
    print(f"\nValidation Set:")
    print(f"  Non-urgent (classes 0,1): {val_nonurgent} ({val_nonurgent/len(val_labels)*100:.2f}%)")
    print(f"  Urgent/Critical (classes 2,3): {val_urgent} ({val_urgent/len(val_labels)*100:.2f}%)")

def main():
    os.makedirs('outputs', exist_ok=True)
    
    print("CHEST X-RAY TRIAGE CHALLENGE - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    
    # Load data
    train_labels, val_labels, metadata, splits = load_data()
    
    # Analyze class distribution
    train_dist, val_dist = analyze_class_distribution(train_labels, val_labels)
    
    # Analyze urgent vs non-urgent
    urgent_vs_nonurgent_analysis(train_labels, val_labels)
    
    # Analyze image properties
    if os.path.exists('data/images/train'):
        analyze_image_properties('data/images/train', train_labels, sample_size=100)
    
    # Analyze metadata
    if len(metadata.columns) > 1:
        analyze_metadata(metadata)
    
    # Visualize
    visualize_distributions(train_dist, val_dist)
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)

if __name__ == '__main__':
    main()