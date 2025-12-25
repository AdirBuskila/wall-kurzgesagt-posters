"""
Advanced Wall Grid Sorting
==========================
Multiple algorithms for creating visually pleasing color gradient arrangements.

Approaches:
1. Dominant Colors (K-means) + 2D HSL sorting
2. Edge-based matching (puzzle style) 
3. Optimization-based (minimize neighbor color distance)
4. Quadrant analysis (4 sub-regions per image)
"""

import os
import sys
import csv
import numpy as np
import cv2
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
import colorsys
import random

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ============================================================================
# CONFIGURATION
# ============================================================================

WALL_FOLDER = "Wall"
GRID_ROWS = 5
GRID_COLS = 11
COVER_POSITIONS = [(0, 3), (0, 4), (0, 5), (0, 6), (0, 7)]

IMAGES_TO_DROP = [
    "164544", "164815", "164620", "165141",
    "165303", "165104", "164632", "165453"
]

PREVIEW_CELL_WIDTH = 140
PREVIEW_CELL_HEIGHT = 165


def get_wall_images():
    """Get filtered wall images."""
    all_images = sorted([f for f in os.listdir(WALL_FOLDER) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    filtered = []
    for img in all_images:
        if not any(drop in img for drop in IMAGES_TO_DROP):
            filtered.append(img)
    
    print(f"📁 Using {len(filtered)} images (dropped {len(all_images) - len(filtered)})")
    return filtered


def load_image_rgb(filepath, size=300):
    """Load and resize image to RGB numpy array."""
    img = cv2.imread(filepath)
    img = cv2.resize(img, (size, size))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_rgb


# ============================================================================
# APPROACH 1: DOMINANT COLORS + 2D HSL SORTING
# ============================================================================

def extract_dominant_colors(img_rgb, n_colors=3):
    """Extract dominant colors using K-means clustering."""
    pixels = img_rgb.reshape(-1, 3).astype(np.float32)
    
    kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
    kmeans.fit(pixels)
    
    # Get cluster centers and their sizes
    colors = kmeans.cluster_centers_
    labels = kmeans.labels_
    
    # Calculate percentage of each color
    unique, counts = np.unique(labels, return_counts=True)
    percentages = counts / len(labels)
    
    # Sort by percentage (most dominant first)
    sorted_idx = np.argsort(-percentages)
    
    return [(colors[i], percentages[i]) for i in sorted_idx]


def rgb_to_hsl(r, g, b):
    """Convert RGB to HSL."""
    r, g, b = r/255.0, g/255.0, b/255.0
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return h * 360, s * 100, l * 100


def analyze_dominant_colors(filenames):
    """Analyze dominant colors for all images."""
    print("\n🎨 Extracting dominant colors (K-means)...")
    
    results = {}
    for filename in filenames:
        filepath = os.path.join(WALL_FOLDER, filename)
        img = load_image_rgb(filepath)
        dominant = extract_dominant_colors(img, n_colors=3)
        
        # Weighted average of dominant colors
        weighted_rgb = np.zeros(3)
        for color, weight in dominant:
            weighted_rgb += color * weight
        
        h, s, l = rgb_to_hsl(*weighted_rgb)
        
        results[filename] = {
            'dominant_colors': dominant,
            'weighted_rgb': weighted_rgb,
            'hsl': (h, s, l),
            'hue': h,
            'saturation': s,
            'lightness': l
        }
    
    print(f"✅ Analyzed {len(results)} images")
    return results


def sort_2d_hsl(filenames, color_data):
    """
    Sort images for 2D grid using HSL:
    - Horizontal: Hue (color wheel)
    - Vertical: Lightness (dark to bright)
    """
    print("\n📊 Sorting by 2D HSL (Hue × Lightness)...")
    
    # Create list with HSL data
    items = [(f, color_data[f]['hue'], color_data[f]['lightness']) 
             for f in filenames]
    
    # Sort primarily by hue, secondarily by lightness
    items.sort(key=lambda x: (x[1], x[2]))
    
    return [item[0] for item in items]


# ============================================================================
# APPROACH 2: EDGE-BASED MATCHING (PUZZLE STYLE)
# ============================================================================

def get_edge_colors(img_rgb, edge_width=20):
    """Extract average colors from each edge of the image."""
    h, w = img_rgb.shape[:2]
    
    edges = {
        'top': img_rgb[:edge_width, :, :].mean(axis=(0, 1)),
        'bottom': img_rgb[-edge_width:, :, :].mean(axis=(0, 1)),
        'left': img_rgb[:, :edge_width, :].mean(axis=(0, 1)),
        'right': img_rgb[:, -edge_width:, :].mean(axis=(0, 1))
    }
    
    return edges


def analyze_edges(filenames):
    """Analyze edge colors for all images."""
    print("\n🧩 Analyzing edge colors (puzzle matching)...")
    
    results = {}
    for filename in filenames:
        filepath = os.path.join(WALL_FOLDER, filename)
        img = load_image_rgb(filepath)
        edges = get_edge_colors(img)
        
        results[filename] = edges
    
    print(f"✅ Analyzed edges for {len(results)} images")
    return results


def compute_edge_compatibility(img1_edges, img2_edges, direction):
    """
    Compute how well two images match at their shared edge.
    direction: 'horizontal' (img1 left of img2) or 'vertical' (img1 above img2)
    """
    if direction == 'horizontal':
        # img1's right edge should match img2's left edge
        edge1 = img1_edges['right']
        edge2 = img2_edges['left']
    else:  # vertical
        # img1's bottom edge should match img2's top edge
        edge1 = img1_edges['bottom']
        edge2 = img2_edges['top']
    
    # Euclidean distance in RGB space (lower = better match)
    return np.linalg.norm(edge1 - edge2)


# ============================================================================
# APPROACH 3: QUADRANT ANALYSIS
# ============================================================================

def analyze_quadrants(img_rgb):
    """Divide image into 4 quadrants and get average color of each."""
    h, w = img_rgb.shape[:2]
    mid_h, mid_w = h // 2, w // 2
    
    quadrants = {
        'top_left': img_rgb[:mid_h, :mid_w, :].mean(axis=(0, 1)),
        'top_right': img_rgb[:mid_h, mid_w:, :].mean(axis=(0, 1)),
        'bottom_left': img_rgb[mid_h:, :mid_w, :].mean(axis=(0, 1)),
        'bottom_right': img_rgb[mid_h:, mid_w:, :].mean(axis=(0, 1))
    }
    
    return quadrants


def analyze_all_quadrants(filenames):
    """Analyze quadrants for all images."""
    print("\n🔲 Analyzing quadrants (4 sub-regions)...")
    
    results = {}
    for filename in filenames:
        filepath = os.path.join(WALL_FOLDER, filename)
        img = load_image_rgb(filepath)
        quads = analyze_quadrants(img)
        
        # Also compute overall feature vector
        feature = np.concatenate([quads['top_left'], quads['top_right'],
                                   quads['bottom_left'], quads['bottom_right']])
        results[filename] = {
            'quadrants': quads,
            'feature_vector': feature
        }
    
    print(f"✅ Analyzed quadrants for {len(results)} images")
    return results


# ============================================================================
# APPROACH 4: OPTIMIZATION-BASED PLACEMENT
# ============================================================================

def compute_color_distance_matrix(filenames, color_data):
    """Compute pairwise color distances between all images."""
    n = len(filenames)
    distances = np.zeros((n, n))
    
    for i, f1 in enumerate(filenames):
        for j, f2 in enumerate(filenames):
            if i != j:
                rgb1 = color_data[f1]['weighted_rgb']
                rgb2 = color_data[f2]['weighted_rgb']
                distances[i, j] = np.linalg.norm(rgb1 - rgb2)
    
    return distances


def greedy_neighbor_placement(filenames, color_data, poster_positions):
    """
    Greedy algorithm: Place images one by one, each time choosing
    the image that best matches its already-placed neighbors.
    """
    print("\n🔄 Running greedy neighbor optimization...")
    
    n_positions = len(poster_positions)
    n_images = len(filenames)
    
    # Build position adjacency (which positions are neighbors)
    pos_to_idx = {pos: i for i, pos in enumerate(poster_positions)}
    
    def get_neighbors(pos):
        """Get adjacent positions."""
        row, col = pos
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            npos = (row + dr, col + dc)
            if npos in pos_to_idx:
                neighbors.append(npos)
        return neighbors
    
    # Start from center-ish position
    placement = {}  # pos -> filename
    used_images = set()
    
    # Place first image at first position
    start_pos = poster_positions[0]
    
    # Find the "median" colored image to start with
    hues = [(f, color_data[f]['hue']) for f in filenames]
    hues.sort(key=lambda x: x[1])
    start_image = hues[len(hues)//2][0]
    
    placement[start_pos] = start_image
    used_images.add(start_image)
    
    # Iteratively place remaining images
    remaining_positions = list(poster_positions[1:])
    
    while remaining_positions and len(used_images) < n_images:
        best_score = float('inf')
        best_pos = None
        best_img = None
        
        for pos in remaining_positions:
            neighbors = get_neighbors(pos)
            placed_neighbors = [n for n in neighbors if n in placement]
            
            if not placed_neighbors:
                continue
            
            # Find best image for this position
            for img in filenames:
                if img in used_images:
                    continue
                
                # Compute average distance to placed neighbors
                total_dist = 0
                for npos in placed_neighbors:
                    nimg = placement[npos]
                    rgb1 = color_data[img]['weighted_rgb']
                    rgb2 = color_data[nimg]['weighted_rgb']
                    total_dist += np.linalg.norm(rgb1 - rgb2)
                
                avg_dist = total_dist / len(placed_neighbors)
                
                if avg_dist < best_score:
                    best_score = avg_dist
                    best_pos = pos
                    best_img = img
        
        if best_pos is None:
            # No position with placed neighbors, just take first available
            best_pos = remaining_positions[0]
            for img in filenames:
                if img not in used_images:
                    best_img = img
                    break
        
        placement[best_pos] = best_img
        used_images.add(best_img)
        remaining_positions.remove(best_pos)
    
    # Fill any remaining positions
    for pos in remaining_positions:
        for img in filenames:
            if img not in used_images:
                placement[pos] = img
                used_images.add(img)
                break
    
    print(f"✅ Placed {len(placement)} images")
    return placement


# ============================================================================
# APPROACH 5: SIMULATED ANNEALING
# ============================================================================

def compute_grid_energy(placement, poster_positions, color_data):
    """
    Compute total energy (color distance) of the grid.
    Lower energy = better gradient (neighbors are more similar).
    """
    pos_to_idx = {pos: i for i, pos in enumerate(poster_positions)}
    total_energy = 0
    
    for pos, img in placement.items():
        row, col = pos
        # Check right and bottom neighbors only (to avoid double counting)
        for dr, dc in [(0, 1), (1, 0)]:
            npos = (row + dr, col + dc)
            if npos in placement:
                nimg = placement[npos]
                rgb1 = color_data[img]['weighted_rgb']
                rgb2 = color_data[nimg]['weighted_rgb']
                total_energy += np.linalg.norm(rgb1 - rgb2)
    
    return total_energy


def simulated_annealing(filenames, color_data, poster_positions, 
                        initial_temp=1000, cooling_rate=0.995, iterations=50000):
    """
    Simulated annealing to optimize image placement.
    """
    print(f"\n🔥 Running simulated annealing ({iterations} iterations)...")
    
    # Start with random placement
    shuffled = filenames.copy()
    random.seed(42)
    random.shuffle(shuffled)
    
    placement = {pos: img for pos, img in zip(poster_positions, shuffled)}
    
    current_energy = compute_grid_energy(placement, poster_positions, color_data)
    best_placement = placement.copy()
    best_energy = current_energy
    
    temp = initial_temp
    
    for i in range(iterations):
        # Pick two random positions and swap
        pos1, pos2 = random.sample(poster_positions, 2)
        
        # Swap
        placement[pos1], placement[pos2] = placement[pos2], placement[pos1]
        
        new_energy = compute_grid_energy(placement, poster_positions, color_data)
        delta = new_energy - current_energy
        
        # Accept or reject
        if delta < 0 or random.random() < np.exp(-delta / temp):
            current_energy = new_energy
            if current_energy < best_energy:
                best_energy = current_energy
                best_placement = placement.copy()
        else:
            # Revert swap
            placement[pos1], placement[pos2] = placement[pos2], placement[pos1]
        
        temp *= cooling_rate
        
        if i % 10000 == 0:
            print(f"  Iteration {i}: energy={current_energy:.1f}, best={best_energy:.1f}, temp={temp:.1f}")
    
    print(f"✅ Final energy: {best_energy:.1f}")
    return best_placement


# ============================================================================
# VISUALIZATION
# ============================================================================

def create_preview(grid_data, output_path, title=""):
    """Create visual preview."""
    fig_width = GRID_COLS * PREVIEW_CELL_WIDTH / 100
    fig_height = GRID_ROWS * PREVIEW_CELL_HEIGHT / 100
    
    fig, axes = plt.subplots(GRID_ROWS, GRID_COLS, figsize=(fig_width, fig_height))
    plt.subplots_adjust(wspace=0.02, hspace=0.02, left=0, right=1, top=0.95, bottom=0)
    
    if title:
        fig.suptitle(title, fontsize=12, fontweight='bold')
    
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            axes[r, c].axis('off')
    
    for item in grid_data:
        row, col = item['row'], item['col']
        ax = axes[row, col]
        
        if item['type'] == 'cover':
            ax.set_facecolor('#e0e0e0')
            ax.text(0.5, 0.5, 'COVER', ha='center', va='center',
                   fontsize=8, color='#666', transform=ax.transAxes)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        elif item['type'] == 'poster':
            filepath = os.path.join(WALL_FOLDER, item['filename'])
            try:
                img = Image.open(filepath).convert('RGB')
                img = img.resize((PREVIEW_CELL_WIDTH, PREVIEW_CELL_HEIGHT))
                ax.imshow(np.array(img))
            except:
                ax.set_facecolor('#ffcccc')
        ax.axis('off')
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
    plt.close()
    print(f"📸 Saved: {output_path}")


def placement_to_grid_data(placement):
    """Convert placement dict to grid_data list."""
    grid_data = []
    
    # Add covers
    for pos in COVER_POSITIONS:
        grid_data.append({'row': pos[0], 'col': pos[1], 'filename': 'COVER', 'type': 'cover'})
    
    # Add posters
    for pos, filename in placement.items():
        grid_data.append({'row': pos[0], 'col': pos[1], 'filename': filename, 'type': 'poster'})
    
    grid_data.sort(key=lambda x: (x['row'], x['col']))
    return grid_data


def save_csv(grid_data, output_path):
    """Save grid to CSV."""
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['row', 'col', 'filename', 'type'])
        writer.writeheader()
        writer.writerows(grid_data)


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("🎨 ADVANCED WALL GRID SORTING")
    print("=" * 70)
    
    # Get images
    filenames = get_wall_images()
    
    # Get poster positions (excluding covers)
    cover_set = set(COVER_POSITIONS)
    poster_positions = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)
                        if (r, c) not in cover_set]
    
    print(f"\n📊 Grid: {GRID_ROWS}×{GRID_COLS} = {GRID_ROWS*GRID_COLS} cells")
    print(f"   Covers: {len(COVER_POSITIONS)}, Posters: {len(poster_positions)}")
    
    # Analyze images
    color_data = analyze_dominant_colors(filenames)
    
    # =========================================================================
    # METHOD 1: Simple 2D HSL Sort
    # =========================================================================
    print("\n" + "=" * 70)
    print("METHOD 1: 2D HSL Sorting (Hue × Lightness)")
    print("=" * 70)
    
    sorted_files = sort_2d_hsl(filenames, color_data)
    placement1 = {pos: sorted_files[i] for i, pos in enumerate(poster_positions)}
    grid_data1 = placement_to_grid_data(placement1)
    create_preview(grid_data1, "grid_method1_hsl.png", "Method 1: HSL Sorting")
    
    # =========================================================================
    # METHOD 2: Greedy Neighbor Matching
    # =========================================================================
    print("\n" + "=" * 70)
    print("METHOD 2: Greedy Neighbor Matching")
    print("=" * 70)
    
    placement2 = greedy_neighbor_placement(filenames, color_data, poster_positions)
    grid_data2 = placement_to_grid_data(placement2)
    create_preview(grid_data2, "grid_method2_greedy.png", "Method 2: Greedy Neighbor")
    
    # =========================================================================
    # METHOD 3: Simulated Annealing
    # =========================================================================
    print("\n" + "=" * 70)
    print("METHOD 3: Simulated Annealing Optimization")
    print("=" * 70)
    
    placement3 = simulated_annealing(filenames, color_data, poster_positions)
    grid_data3 = placement_to_grid_data(placement3)
    create_preview(grid_data3, "grid_method3_annealing.png", "Method 3: Simulated Annealing")
    save_csv(grid_data3, "wall_grid_optimized.csv")
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("🎉 COMPLETE! Compare the results:")
    print("=" * 70)
    print("  📸 grid_method1_hsl.png      - Simple HSL sorting")
    print("  📸 grid_method2_greedy.png   - Greedy neighbor matching")
    print("  📸 grid_method3_annealing.png - Simulated annealing (usually best)")
    print("  📄 wall_grid_optimized.csv   - Final grid order")
    print("=" * 70)


if __name__ == "__main__":
    main()

