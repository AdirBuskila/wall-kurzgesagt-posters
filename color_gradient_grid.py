"""
Color Gradient Grid Generator
=============================
Automatically downloads images, analyzes their colors, and arranges them
into a smooth color gradient grid using PCA on LAB color space.

Requirements:
    pip install Pillow numpy opencv-python scikit-learn matplotlib requests

Usage:
    python color_gradient_grid.py
"""

import os
import sys
import csv
import time
import requests
import numpy as np
import cv2
from PIL import Image
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from io import BytesIO

# Fix Windows console encoding for Unicode characters
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ============================================================================
# CONFIGURATION
# ============================================================================

IMAGES_FOLDER = "images"
NUM_IMAGES = 55
# Cell dimensions in cm (28 cm wide × 33 cm tall - portrait rectangle)
CELL_WIDTH_CM = 28
CELL_HEIGHT_CM = 33
# Pixel dimensions for generated images (maintaining aspect ratio)
IMAGE_WIDTH = 560   # 28 cm * 20 pixels/cm
IMAGE_HEIGHT = 660  # 33 cm * 20 pixels/cm
ANALYSIS_SIZE = 300  # Size for LAB analysis (square for consistent color analysis)
GRID_ROWS = 5
GRID_COLS = 11
OUTPUT_CSV = "gradient_order.csv"
OUTPUT_PREVIEW = "grid_preview.png"
# Preview cell size (maintaining 28:33 aspect ratio)
PREVIEW_CELL_WIDTH = 140   # pixels in preview
PREVIEW_CELL_HEIGHT = 165  # pixels in preview (140 * 33/28 ≈ 165)


# ============================================================================
# 1️⃣ DOWNLOAD/GENERATE IMAGES
# ============================================================================

def generate_gradient_colors(num_colors: int) -> list[tuple[int, int, int]]:
    """
    Generate a diverse set of colors spanning the color spectrum.
    Includes various hues, saturations, and lightness values.
    
    Args:
        num_colors: Number of colors to generate
        
    Returns:
        List of RGB tuples
    """
    import colorsys
    
    colors = []
    
    # Generate colors with varying hue, saturation, and lightness
    # This creates a rich palette that will show clear gradients
    
    # Strategy: Create layers of colors
    # 1. Pure hues at full saturation
    # 2. Pastel versions (high lightness)
    # 3. Dark versions (low lightness)
    # 4. Desaturated versions
    
    hue_steps = 12  # 12 distinct hues around the color wheel
    
    variations = [
        (1.0, 0.5),   # Full saturation, medium lightness (vivid)
        (0.7, 0.7),   # Medium-high saturation, light (pastel-ish)
        (1.0, 0.3),   # Full saturation, dark
        (0.4, 0.5),   # Low saturation, medium (muted)
        (0.6, 0.8),   # Medium saturation, very light (soft pastels)
    ]
    
    for h_idx in range(hue_steps):
        hue = h_idx / hue_steps
        for sat, light in variations:
            # Convert HLS to RGB
            r, g, b = colorsys.hls_to_rgb(hue, light, sat)
            colors.append((int(r * 255), int(g * 255), int(b * 255)))
    
    # Add grayscale values
    for gray in [20, 60, 100, 140, 180, 220, 250]:
        colors.append((gray, gray, gray))
    
    # Shuffle to make the sorting challenge more interesting
    import random
    random.seed(42)  # Deterministic shuffle
    random.shuffle(colors)
    
    return colors[:num_colors]


def create_textured_color_image(color: tuple[int, int, int], width: int, height: int) -> Image.Image:
    """
    Create an image with a dominant color but with some texture/variation
    to make it more visually interesting than a solid color.
    
    Args:
        color: RGB tuple for the dominant color
        width: Image width in pixels
        height: Image height in pixels
        
    Returns:
        PIL Image object
    """
    # Create base image with the color (height, width, channels)
    img_array = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Add the base color
    img_array[:, :, 0] = color[0]
    img_array[:, :, 1] = color[1]
    img_array[:, :, 2] = color[2]
    
    # Add subtle noise/texture for visual interest
    noise = np.random.randint(-15, 16, (height, width, 3), dtype=np.int16)
    img_array = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Add a subtle vertical gradient overlay for depth (top to bottom)
    gradient = np.linspace(0.9, 1.1, height).reshape(-1, 1)
    gradient = np.tile(gradient, (1, width))
    gradient = np.stack([gradient] * 3, axis=2)
    img_array = np.clip(img_array * gradient, 0, 255).astype(np.uint8)
    
    return Image.fromarray(img_array, mode='RGB')


def download_images(folder: str = IMAGES_FOLDER, num_images: int = NUM_IMAGES) -> list[str]:
    """
    Generate color images with dominant single colors.
    Creates images locally with textured solid colors for clear gradient visualization.
    
    Args:
        folder: Directory to save images
        num_images: Number of images to generate
        
    Returns:
        List of saved image filenames
    """
    # Create folder if it doesn't exist
    os.makedirs(folder, exist_ok=True)
    
    # Clear existing images
    for f in os.listdir(folder):
        if f.endswith('.jpg'):
            os.remove(os.path.join(folder, f))
    
    saved_files = []
    print(f"🎨 Generating {num_images} color images ({IMAGE_WIDTH}×{IMAGE_HEIGHT} px, {CELL_WIDTH_CM}×{CELL_HEIGHT_CM} cm)...")
    
    # Generate diverse colors
    colors = generate_gradient_colors(num_images)
    
    for i, color in enumerate(colors):
        try:
            # Create textured color image with rectangular dimensions
            img = create_textured_color_image(color, IMAGE_WIDTH, IMAGE_HEIGHT)
            
            # Save the image
            filename = f"image_{i+1:03d}.jpg"
            filepath = os.path.join(folder, filename)
            img.save(filepath, "JPEG", quality=90)
            
            saved_files.append(filename)
            hex_color = f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}"
            print(f"  ✓ Created {filename} - Color: {hex_color} ({i+1}/{num_images})")
            
        except Exception as e:
            print(f"  ✗ Failed to create image {i+1}: {e}")
    
    print(f"✅ Successfully created {len(saved_files)} images\n")
    return saved_files


# ============================================================================
# 2️⃣ COMPUTE AVERAGE LAB COLOR
# ============================================================================

def compute_average_lab(image_path: str, target_size: int = ANALYSIS_SIZE) -> tuple[float, float, float]:
    """
    Load an image, resize it to a square, convert to LAB, and compute average color.
    
    Args:
        image_path: Path to the image file
        target_size: Size to resize the image to (square)
        
    Returns:
        Tuple of (L, a, b) average values
    """
    # Load image with OpenCV (BGR format)
    img = cv2.imread(image_path)
    
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Resize to square for consistency
    img_resized = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)
    
    # Convert BGR to LAB color space
    img_lab = cv2.cvtColor(img_resized, cv2.COLOR_BGR2LAB)
    
    # Compute average LAB values across all pixels
    # LAB in OpenCV: L [0-255], a [0-255], b [0-255] (centered at 128 for a,b)
    avg_l = np.mean(img_lab[:, :, 0])
    avg_a = np.mean(img_lab[:, :, 1])
    avg_b = np.mean(img_lab[:, :, 2])
    
    return (avg_l, avg_a, avg_b)


def analyze_all_images(folder: str, filenames: list[str]) -> dict[str, tuple[float, float, float]]:
    """
    Compute average LAB color for all images.
    
    Args:
        folder: Directory containing images
        filenames: List of image filenames
        
    Returns:
        Dictionary mapping filename to (L, a, b) tuple
    """
    print("🎨 Computing average LAB colors...")
    
    lab_colors = {}
    
    for i, filename in enumerate(filenames):
        filepath = os.path.join(folder, filename)
        try:
            lab = compute_average_lab(filepath)
            lab_colors[filename] = lab
            print(f"  ✓ Analyzed {filename}: L={lab[0]:.1f}, a={lab[1]:.1f}, b={lab[2]:.1f}")
        except Exception as e:
            print(f"  ✗ Error analyzing {filename}: {e}")
    
    print(f"✅ Analyzed {len(lab_colors)} images\n")
    return lab_colors


# ============================================================================
# 3️⃣ COMPUTE GRADIENT ORDER USING PCA
# ============================================================================

def compute_gradient_order(lab_colors: dict[str, tuple[float, float, float]]) -> list[str]:
    """
    Use PCA to reduce LAB colors to 1D and sort images along the principal axis.
    
    Args:
        lab_colors: Dictionary mapping filename to (L, a, b) tuple
        
    Returns:
        List of filenames sorted by gradient order
    """
    print("📊 Computing gradient order using PCA...")
    
    # Prepare data for PCA
    filenames = list(lab_colors.keys())
    lab_array = np.array([lab_colors[f] for f in filenames])
    
    # Normalize the LAB values for better PCA results
    # L is [0-255], a and b are [0-255] centered at 128
    lab_normalized = lab_array.copy()
    lab_normalized[:, 0] = lab_array[:, 0] / 255.0  # L: 0-1
    lab_normalized[:, 1] = (lab_array[:, 1] - 128) / 128.0  # a: -1 to 1
    lab_normalized[:, 2] = (lab_array[:, 2] - 128) / 128.0  # b: -1 to 1
    
    # Apply PCA to reduce to 1 dimension
    pca = PCA(n_components=1)
    pca_values = pca.fit_transform(lab_normalized).flatten()
    
    # Sort by PCA value to get gradient order
    sorted_indices = np.argsort(pca_values)
    sorted_filenames = [filenames[i] for i in sorted_indices]
    
    # Print PCA info
    print(f"  PCA explained variance ratio: {pca.explained_variance_ratio_[0]:.3f}")
    print(f"  PCA components: L={pca.components_[0][0]:.3f}, a={pca.components_[0][1]:.3f}, b={pca.components_[0][2]:.3f}")
    print(f"✅ Gradient order computed\n")
    
    return sorted_filenames


# ============================================================================
# 4️⃣ BUILD GRID
# ============================================================================

def build_grid(sorted_filenames: list[str], rows: int = GRID_ROWS, cols: int = GRID_COLS) -> list[dict]:
    """
    Arrange sorted images into a grid, filling row by row, left to right.
    
    Args:
        sorted_filenames: List of filenames in gradient order
        rows: Number of grid rows
        cols: Number of grid columns
        
    Returns:
        List of dictionaries with row, col, filename
    """
    print(f"🔲 Building {rows}×{cols} grid...")
    
    grid_data = []
    
    for idx, filename in enumerate(sorted_filenames):
        row = idx // cols
        col = idx % cols
        
        if row < rows:
            grid_data.append({
                "row": row,
                "col": col,
                "filename": filename
            })
    
    print(f"✅ Grid built with {len(grid_data)} images\n")
    return grid_data


# ============================================================================
# 5️⃣ OUTPUT RESULTS
# ============================================================================

def save_csv(grid_data: list[dict], output_path: str = OUTPUT_CSV) -> None:
    """
    Save grid arrangement to CSV file.
    
    Args:
        grid_data: List of dictionaries with row, col, filename
        output_path: Path to save CSV
    """
    print(f"📄 Saving grid order to {output_path}...")
    
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["row", "col", "filename"])
        writer.writeheader()
        writer.writerows(grid_data)
    
    print(f"✅ CSV saved\n")


def create_preview(
    grid_data: list[dict],
    folder: str = IMAGES_FOLDER,
    output_path: str = OUTPUT_PREVIEW,
    cell_width: int = PREVIEW_CELL_WIDTH,
    cell_height: int = PREVIEW_CELL_HEIGHT,
    rows: int = GRID_ROWS,
    cols: int = GRID_COLS
) -> None:
    """
    Create a visual preview image of the grid arrangement.
    
    Args:
        grid_data: List of dictionaries with row, col, filename
        folder: Directory containing images
        output_path: Path to save preview image
        cell_width: Width of each cell in pixels
        cell_height: Height of each cell in pixels
        rows: Number of grid rows
        cols: Number of grid columns
    """
    print(f"🖼️  Creating visual preview {output_path}...")
    print(f"   Cell size: {cell_width}×{cell_height} px (aspect ratio {CELL_WIDTH_CM}:{CELL_HEIGHT_CM} cm)")
    
    # Create figure with appropriate size (maintaining aspect ratio)
    fig_width = cols * cell_width / 100  # inches (at 100 dpi)
    fig_height = rows * cell_height / 100
    
    fig, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height))
    
    # Remove spacing between subplots
    plt.subplots_adjust(wspace=0.02, hspace=0.02, left=0, right=1, top=1, bottom=0)
    
    # Initialize all axes (hide them by default)
    for r in range(rows):
        for c in range(cols):
            ax = axes[r, c] if rows > 1 else axes[c]
            ax.axis("off")
    
    # Place images in grid
    for item in grid_data:
        row = item["row"]
        col = item["col"]
        filename = item["filename"]
        filepath = os.path.join(folder, filename)
        
        try:
            img = Image.open(filepath)
            img = img.convert("RGB")
            # Resize for preview (maintaining rectangular aspect ratio)
            img = img.resize((cell_width, cell_height), Image.Resampling.LANCZOS)
            
            ax = axes[row, col] if rows > 1 else axes[col]
            ax.imshow(np.array(img))
            ax.axis("off")
        except Exception as e:
            print(f"  ⚠ Could not load {filename}: {e}")
    
    # Save with high DPI for quality
    plt.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()
    
    print(f"✅ Preview saved\n")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main entry point for the color gradient grid generator."""
    
    print("=" * 60)
    print("🌈 COLOR GRADIENT GRID GENERATOR")
    print("=" * 60 + "\n")
    
    # Step 1: Download images
    filenames = download_images()
    
    if len(filenames) < NUM_IMAGES:
        print(f"⚠ Warning: Only {len(filenames)} images downloaded (expected {NUM_IMAGES})")
    
    if len(filenames) == 0:
        print("❌ No images downloaded. Exiting.")
        return
    
    # Step 2: Compute average LAB color for each image
    lab_colors = analyze_all_images(IMAGES_FOLDER, filenames)
    
    if len(lab_colors) == 0:
        print("❌ No images analyzed. Exiting.")
        return
    
    # Step 3: Compute gradient order using PCA
    sorted_filenames = compute_gradient_order(lab_colors)
    
    # Step 4: Build grid arrangement
    grid_data = build_grid(sorted_filenames)
    
    # Step 5: Output results
    save_csv(grid_data)
    create_preview(grid_data)
    
    # Summary
    print("=" * 60)
    print("🎉 COMPLETE!")
    print("=" * 60)
    print(f"  📁 Images folder: {IMAGES_FOLDER}/")
    print(f"  📄 Grid order: {OUTPUT_CSV}")
    print(f"  🖼️  Preview: {OUTPUT_PREVIEW}")
    print(f"  📊 Grid size: {GRID_ROWS} rows × {GRID_COLS} cols = {GRID_ROWS * GRID_COLS} cells")
    print("=" * 60)


if __name__ == "__main__":
    main()

