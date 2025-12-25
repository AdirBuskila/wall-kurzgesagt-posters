"""
Wall Grid Creator
=================
Creates the final 5x11 grid with wall posters and reserved spots for covers.
"""

import os
import sys
import csv
import numpy as np
import cv2
from PIL import Image
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ============================================================================
# CONFIGURATION
# ============================================================================

WALL_FOLDER = "Wall"
ANALYSIS_SIZE = 300

# Grid configuration
GRID_ROWS = 5
GRID_COLS = 11

# Cover photo positions (row, col) - these will be left BLANK
COVER_POSITIONS = [(0, 3), (0, 4), (0, 5), (0, 6), (0, 7)]

# Images to DROP (don't use) - partial filenames
IMAGES_TO_DROP = [
    "164544",
    "164815", 
    "164620",
    "165141",
    "165303",
    "165104",
    "164632",
    "165453"
]

# Cell dimensions for preview
CELL_WIDTH_CM = 28
CELL_HEIGHT_CM = 33
PREVIEW_CELL_WIDTH = 140
PREVIEW_CELL_HEIGHT = 165

# Output files
OUTPUT_CSV = "wall_grid_order.csv"
OUTPUT_PREVIEW = "wall_grid_preview.png"


def get_wall_images():
    """Get all wall images, excluding the ones to drop."""
    all_images = sorted([f for f in os.listdir(WALL_FOLDER) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    # Filter out images to drop
    filtered_images = []
    dropped = []
    
    for img in all_images:
        should_drop = False
        for drop_pattern in IMAGES_TO_DROP:
            if drop_pattern in img:
                should_drop = True
                dropped.append(img)
                break
        if not should_drop:
            filtered_images.append(img)
    
    print(f"📁 Total images in Wall folder: {len(all_images)}")
    print(f"❌ Dropped {len(dropped)} images:")
    for d in dropped:
        print(f"   - {d}")
    print(f"✅ Keeping {len(filtered_images)} images")
    
    return filtered_images


def compute_average_lab(image_path: str, target_size: int = ANALYSIS_SIZE) -> tuple[float, float, float]:
    """Compute average LAB color for an image."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    img_resized = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)
    img_lab = cv2.cvtColor(img_resized, cv2.COLOR_BGR2LAB)
    
    avg_l = np.mean(img_lab[:, :, 0])
    avg_a = np.mean(img_lab[:, :, 1])
    avg_b = np.mean(img_lab[:, :, 2])
    
    return (avg_l, avg_a, avg_b)


def analyze_images(filenames):
    """Analyze all images and return LAB colors."""
    print(f"\n🎨 Analyzing {len(filenames)} images...")
    
    lab_colors = {}
    for filename in filenames:
        filepath = os.path.join(WALL_FOLDER, filename)
        try:
            lab = compute_average_lab(filepath)
            lab_colors[filename] = lab
        except Exception as e:
            print(f"  ✗ Error with {filename}: {e}")
    
    print(f"✅ Analyzed {len(lab_colors)} images")
    return lab_colors


def compute_gradient_order(lab_colors):
    """Use PCA to sort images by color gradient."""
    print(f"\n📊 Computing gradient order using PCA...")
    
    filenames = list(lab_colors.keys())
    lab_array = np.array([lab_colors[f] for f in filenames])
    
    # Normalize LAB values
    lab_normalized = lab_array.copy()
    lab_normalized[:, 0] = lab_array[:, 0] / 255.0
    lab_normalized[:, 1] = (lab_array[:, 1] - 128) / 128.0
    lab_normalized[:, 2] = (lab_array[:, 2] - 128) / 128.0
    
    # PCA to 1D
    pca = PCA(n_components=1)
    pca_values = pca.fit_transform(lab_normalized).flatten()
    
    # Sort by PCA value
    sorted_indices = np.argsort(pca_values)
    sorted_filenames = [filenames[i] for i in sorted_indices]
    
    print(f"  PCA explained variance: {pca.explained_variance_ratio_[0]:.3f}")
    print(f"✅ Gradient order computed")
    
    return sorted_filenames


def build_grid(sorted_filenames):
    """
    Build the grid, placing images and leaving cover positions blank.
    
    Grid layout:
    - Row 0: cols 0,1 (posters), cols 2-6 (COVERS/blank), cols 7-10 (posters)
    - Rows 1-4: all posters
    """
    print(f"\n🔲 Building {GRID_ROWS}×{GRID_COLS} grid...")
    
    # Create list of all grid positions
    all_positions = []
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            all_positions.append((row, col))
    
    # Separate cover positions from poster positions
    cover_set = set(COVER_POSITIONS)
    poster_positions = [pos for pos in all_positions if pos not in cover_set]
    
    print(f"  Total cells: {len(all_positions)}")
    print(f"  Cover cells (blank): {len(COVER_POSITIONS)} at {COVER_POSITIONS}")
    print(f"  Poster cells: {len(poster_positions)}")
    print(f"  Posters available: {len(sorted_filenames)}")
    
    # Build grid data
    grid_data = []
    
    # Add cover positions (blank)
    for row, col in COVER_POSITIONS:
        grid_data.append({
            'row': row,
            'col': col,
            'filename': 'COVER',
            'type': 'cover'
        })
    
    # Add poster positions
    for idx, (row, col) in enumerate(poster_positions):
        if idx < len(sorted_filenames):
            grid_data.append({
                'row': row,
                'col': col,
                'filename': sorted_filenames[idx],
                'type': 'poster'
            })
        else:
            grid_data.append({
                'row': row,
                'col': col,
                'filename': 'EMPTY',
                'type': 'empty'
            })
    
    # Sort by position for nice output
    grid_data.sort(key=lambda x: (x['row'], x['col']))
    
    print(f"✅ Grid built")
    return grid_data


def save_csv(grid_data):
    """Save grid to CSV."""
    print(f"\n📄 Saving to {OUTPUT_CSV}...")
    
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['row', 'col', 'filename', 'type'])
        writer.writeheader()
        writer.writerows(grid_data)
    
    print(f"✅ CSV saved")


def create_preview(grid_data):
    """Create visual preview of the grid."""
    print(f"\n🖼️  Creating preview {OUTPUT_PREVIEW}...")
    
    fig_width = GRID_COLS * PREVIEW_CELL_WIDTH / 100
    fig_height = GRID_ROWS * PREVIEW_CELL_HEIGHT / 100
    
    fig, axes = plt.subplots(GRID_ROWS, GRID_COLS, figsize=(fig_width, fig_height))
    plt.subplots_adjust(wspace=0.02, hspace=0.02, left=0, right=1, top=1, bottom=0)
    
    # Initialize all axes
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            ax = axes[r, c]
            ax.axis('off')
    
    # Place content
    for item in grid_data:
        row = item['row']
        col = item['col']
        ax = axes[row, col]
        
        if item['type'] == 'cover':
            # Blank cell with "COVER" text
            ax.set_facecolor('#e0e0e0')
            ax.text(0.5, 0.5, 'COVER', ha='center', va='center', 
                   fontsize=10, fontweight='bold', color='#666666',
                   transform=ax.transAxes)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            # Add border
            rect = patches.Rectangle((0.02, 0.02), 0.96, 0.96, 
                                     linewidth=2, edgecolor='#999999', 
                                     facecolor='#e0e0e0')
            ax.add_patch(rect)
        elif item['type'] == 'poster':
            filepath = os.path.join(WALL_FOLDER, item['filename'])
            try:
                img = Image.open(filepath)
                img = img.convert('RGB')
                img = img.resize((PREVIEW_CELL_WIDTH, PREVIEW_CELL_HEIGHT), Image.Resampling.LANCZOS)
                ax.imshow(np.array(img))
            except Exception as e:
                ax.set_facecolor('#ffcccc')
                ax.text(0.5, 0.5, 'ERROR', ha='center', va='center', transform=ax.transAxes)
        
        ax.axis('off')
    
    plt.savefig(OUTPUT_PREVIEW, dpi=150, bbox_inches='tight', pad_inches=0)
    plt.close()
    
    print(f"✅ Preview saved")


def main():
    print("=" * 60)
    print("🖼️  WALL GRID CREATOR")
    print("=" * 60)
    
    # Step 1: Get images (excluding dropped ones)
    filenames = get_wall_images()
    
    if len(filenames) == 0:
        print("❌ No images found!")
        return
    
    # Step 2: Analyze colors
    lab_colors = analyze_images(filenames)
    
    # Step 3: Compute gradient order
    sorted_filenames = compute_gradient_order(lab_colors)
    
    # Step 4: Build grid
    grid_data = build_grid(sorted_filenames)
    
    # Step 5: Save outputs
    save_csv(grid_data)
    create_preview(grid_data)
    
    # Summary
    print("\n" + "=" * 60)
    print("🎉 COMPLETE!")
    print("=" * 60)
    print(f"  📄 Grid order: {OUTPUT_CSV}")
    print(f"  🖼️  Preview: {OUTPUT_PREVIEW}")
    print(f"  📊 Grid: {GRID_ROWS} rows × {GRID_COLS} cols")
    print(f"  🎨 Posters placed: {len([x for x in grid_data if x['type'] == 'poster'])}")
    print(f"  📷 Cover spots (blank): {len([x for x in grid_data if x['type'] == 'cover'])}")
    print("=" * 60)


if __name__ == "__main__":
    main()

