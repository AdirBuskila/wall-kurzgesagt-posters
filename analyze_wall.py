"""
Wall Poster Analysis and Grid Planning
=======================================
Analyzes the Wall folder images, identifies darkest ones to drop,
and plans the grid with cover photos in top row middle.
"""

import os
import sys
import csv
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ============================================================================
# CONFIGURATION
# ============================================================================

WALL_FOLDER = "Wall"
COVERS_FOLDER = "Covers"  # Folder for 2021-2025 cover photos
ANALYSIS_SIZE = 300

# Grid configuration
GRID_ROWS = 5
GRID_COLS = 11
TOTAL_CELLS = GRID_ROWS * GRID_COLS  # 55

# Cover photos placement (top row, middle 5 columns: 3,4,5,6,7)
COVER_POSITIONS = [(0, 3), (0, 4), (0, 5), (0, 6), (0, 7)]  # (row, col)
NUM_COVERS = len(COVER_POSITIONS)

# Wall posters needed = 55 - 5 covers = 50
WALL_POSTERS_NEEDED = TOTAL_CELLS - NUM_COVERS

# Cell dimensions
CELL_WIDTH_CM = 28
CELL_HEIGHT_CM = 33
PREVIEW_CELL_WIDTH = 140
PREVIEW_CELL_HEIGHT = 165

# Output files
OUTPUT_CSV = "wall_grid_order.csv"
OUTPUT_PREVIEW = "wall_grid_preview.png"
OUTPUT_ANALYSIS = "wall_analysis.csv"


def compute_average_lab(image_path: str, target_size: int = ANALYSIS_SIZE) -> tuple[float, float, float]:
    """Compute average LAB color for an image."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Resize to square for consistency
    img_resized = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)
    
    # Convert BGR to LAB
    img_lab = cv2.cvtColor(img_resized, cv2.COLOR_BGR2LAB)
    
    avg_l = np.mean(img_lab[:, :, 0])
    avg_a = np.mean(img_lab[:, :, 1])
    avg_b = np.mean(img_lab[:, :, 2])
    
    return (avg_l, avg_a, avg_b)


def analyze_wall_images():
    """Analyze all images in the Wall folder."""
    print("=" * 60)
    print("🖼️  WALL POSTER ANALYSIS")
    print("=" * 60 + "\n")
    
    # Get all images
    image_files = sorted([f for f in os.listdir(WALL_FOLDER) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    print(f"📁 Found {len(image_files)} images in '{WALL_FOLDER}/' folder\n")
    
    # Analyze each image
    print("🎨 Analyzing colors...")
    results = []
    
    for filename in image_files:
        filepath = os.path.join(WALL_FOLDER, filename)
        try:
            lab = compute_average_lab(filepath)
            lightness = lab[0]  # L channel (0-255, higher = brighter)
            results.append({
                'filename': filename,
                'L': lab[0],
                'a': lab[1],
                'b': lab[2],
                'lightness': lightness
            })
            brightness_bar = "█" * int(lightness / 10)
            print(f"  {filename}: L={lightness:.1f} {brightness_bar}")
        except Exception as e:
            print(f"  ✗ Error with {filename}: {e}")
    
    # Sort by lightness (darkest first)
    results_sorted = sorted(results, key=lambda x: x['lightness'])
    
    print(f"\n✅ Analyzed {len(results)} images\n")
    
    return results, results_sorted


def identify_images_to_drop(results_sorted, num_to_drop):
    """Identify the darkest images to drop."""
    print("=" * 60)
    print(f"🔍 IDENTIFYING {num_to_drop} DARKEST IMAGES TO DROP")
    print("=" * 60 + "\n")
    
    to_drop = results_sorted[:num_to_drop]
    to_keep = results_sorted[num_to_drop:]
    
    print("❌ SUGGESTED TO DROP (darkest):")
    print("-" * 40)
    for i, img in enumerate(to_drop, 1):
        print(f"  {i}. {img['filename']} (L={img['lightness']:.1f})")
    
    print(f"\n✅ KEEPING {len(to_keep)} images")
    print(f"   Lightness range: {to_keep[0]['lightness']:.1f} - {to_keep[-1]['lightness']:.1f}")
    
    return to_drop, to_keep


def save_analysis_csv(results_sorted, to_drop_filenames, output_path=OUTPUT_ANALYSIS):
    """Save detailed analysis to CSV."""
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'lightness_L', 'a', 'b', 'status'])
        for r in results_sorted:
            status = 'DROP' if r['filename'] in to_drop_filenames else 'KEEP'
            writer.writerow([r['filename'], f"{r['L']:.1f}", f"{r['a']:.1f}", f"{r['b']:.1f}", status])
    print(f"\n📄 Analysis saved to {output_path}")


def create_thumbnail_grid(results_sorted, to_drop, num_cols=10):
    """Create a visual thumbnail grid showing all images with drop indicators."""
    from PIL import Image, ImageDraw, ImageFont
    
    to_drop_filenames = {img['filename'] for img in to_drop}
    
    thumb_size = 100
    padding = 5
    num_images = len(results_sorted)
    num_rows = (num_images + num_cols - 1) // num_cols
    
    grid_width = num_cols * (thumb_size + padding) + padding
    grid_height = num_rows * (thumb_size + padding) + padding + 40  # Extra for title
    
    grid_img = Image.new('RGB', (grid_width, grid_height), (255, 255, 255))
    draw = ImageDraw.Draw(grid_img)
    
    # Title
    draw.text((padding, 5), "Sorted by brightness (darkest → brightest). RED = suggested to drop", fill=(0, 0, 0))
    
    for idx, img_data in enumerate(results_sorted):
        row = idx // num_cols
        col = idx % num_cols
        
        x = padding + col * (thumb_size + padding)
        y = 40 + padding + row * (thumb_size + padding)
        
        filepath = os.path.join(WALL_FOLDER, img_data['filename'])
        try:
            img = Image.open(filepath)
            img.thumbnail((thumb_size - 4, thumb_size - 4))
            
            # Add border (red if to drop, green if keep)
            border_color = (255, 0, 0) if img_data['filename'] in to_drop_filenames else (0, 200, 0)
            draw.rectangle([x, y, x + thumb_size - 1, y + thumb_size - 1], outline=border_color, width=3)
            
            # Paste thumbnail
            paste_x = x + (thumb_size - img.width) // 2
            paste_y = y + (thumb_size - img.height) // 2
            grid_img.paste(img, (paste_x, paste_y))
            
        except Exception as e:
            draw.rectangle([x, y, x + thumb_size - 1, y + thumb_size - 1], fill=(200, 200, 200))
    
    grid_img.save("wall_analysis_thumbnails.png")
    print(f"📸 Thumbnail grid saved to wall_analysis_thumbnails.png")


def main():
    # Step 1: Analyze all images
    results, results_sorted = analyze_wall_images()
    
    num_images = len(results)
    num_to_drop = num_images - WALL_POSTERS_NEEDED
    
    print("=" * 60)
    print("📊 GRID PLANNING SUMMARY")
    print("=" * 60)
    print(f"  Grid size: {GRID_ROWS} rows × {GRID_COLS} cols = {TOTAL_CELLS} cells")
    print(f"  Cover photos: {NUM_COVERS} (top row, columns 3-7)")
    print(f"  Wall posters available: {num_images}")
    print(f"  Wall posters needed: {WALL_POSTERS_NEEDED}")
    print(f"  Need to drop: {num_to_drop}")
    print("=" * 60 + "\n")
    
    if num_to_drop <= 0:
        print("✅ No images need to be dropped!")
        if num_to_drop < 0:
            print(f"⚠️  Warning: Need {abs(num_to_drop)} more images to fill the grid")
        return
    
    # Step 2: Identify darkest images to drop
    to_drop, to_keep = identify_images_to_drop(results_sorted, num_to_drop)
    
    # Step 3: Save analysis
    to_drop_filenames = {img['filename'] for img in to_drop}
    save_analysis_csv(results_sorted, to_drop_filenames)
    
    # Step 4: Create thumbnail visualization
    print("\n🖼️  Creating thumbnail visualization...")
    create_thumbnail_grid(results_sorted, to_drop)
    
    print("\n" + "=" * 60)
    print("📝 NEXT STEPS")
    print("=" * 60)
    print("1. Review the suggested images to drop in 'wall_analysis_thumbnails.png'")
    print("2. The darkest 8 images are marked with RED borders")
    print("3. If you agree, I'll create the final grid with your cover photos")
    print("4. Please tell me where your 2021-2025 cover photos are located!")
    print("=" * 60)


if __name__ == "__main__":
    main()


