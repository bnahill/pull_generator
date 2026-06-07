# Copyright (C) 2026 Ben
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import argparse
import cv2
import numpy as np
import os
import sys
import time
from skimage import measure
import trimesh
import math
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

def process_contour_task(task_args):
    """
    Processes a single door pull contour, generating a 3D STL file.
    
    This function performs the following steps:
    1. Upscales and optionally smooths the contour boundary to prevent pixelation.
    2. Identifies dark decorative features on the front face of the pull.
    3. Finds the optimal location for the captive nut using a geodesic shortest-path 
       graph algorithm to minimize the longest lever arm (providing optimal support 
       and centering for U/rainbow shapes).
    4. Computes a 3D volume using a Signed Distance Field (SDF) representing the pull's 
       extruded body, draft angle, rounded edges, feature cuts, and the captive nut recess.
    5. Converts the volume to a 3D mesh using Marching Cubes, centers it, and saves it.

    Parameters:
        task_args (tuple): A tuple containing all task arguments:
            - out_file (str): Destination path for the generated STL file.
            - area (float): Original area of the contour in pixels.
            - shifted_contour (np.ndarray): Contour points shifted to crop coordinates.
            - thresh_crop (np.ndarray): Binary image crop containing the contour.
            - gray_crop (np.ndarray): Grayscale image crop for feature extraction.
            - depth (float): Total thickness/extrusion depth of the pull in mm.
            - draft_angle (float): Angle (in degrees) of the sloped sides for demolding.
            - mm_per_pixel (float): Scale factor mapping image pixels to physical millimeters.
            - smooth (float): Standard deviation for Gaussian smoothing (0 to disable).
            - add_nut (bool): If True, a captive nut recess is cut into the back of the pull.
            - edge_radius (float): Fillet radius (in mm) for rounding the front outer edges.
            - scale_factor (int): Upscaling factor to smooth pixelated boundaries.
            - feature_depth (float): Depth (in mm) of decorative face cuts.
            - feature_edge_radius (float): Fillet radius (in mm) for decorative cuts.
            - feature_threshold (int): Grayscale threshold below which pixels are considered features.
    """
    (
        out_file, area, shifted_contour, thresh_crop, gray_crop,
        depth, draft_angle, mm_per_pixel, smooth, add_nut,
        edge_radius, scale_factor, feature_depth, feature_edge_radius,
        feature_threshold
    ) = task_args
    
    try:
        # 1. Upscaling and contour masking
        # Create a clean binary mask of the contour scaled up by scale_factor.
        # This increases the grid resolution to avoid pixelation / staircase effects.
        scaled_shape = (thresh_crop.shape[0] * scale_factor, thresh_crop.shape[1] * scale_factor)
        clean_mask = np.zeros(scaled_shape, dtype=np.uint8)
        scaled_contour = (shifted_contour * scale_factor).astype(np.int32)
        cv2.drawContours(clean_mask, [scaled_contour], -1, 255, thickness=cv2.FILLED)
        
        local_mm_per_pixel = mm_per_pixel / scale_factor
        
        # 2. Decorative Front Feature detection
        # Resize gray crop and extract dark pattern features (pixels below feature_threshold).
        # We erode the clean mask to make sure the features stay inside the pull bounds
        # and do not leak onto the sloped/rounded edges.
        gray_scaled = cv2.resize(gray_crop, (scaled_shape[1], scaled_shape[0]), interpolation=cv2.INTER_LINEAR)
        _, feature_mask = cv2.threshold(gray_scaled, feature_threshold, 255, cv2.THRESH_BINARY_INV)
        kernel = np.ones((scale_factor, scale_factor), np.uint8)
        inner_mask = cv2.erode(clean_mask, kernel, iterations=1)
        feature_mask = cv2.bitwise_and(feature_mask, inner_mask)
        
        # Compute 2D Signed Distance Field (SDF) of the decorative feature mask
        if np.any(feature_mask):
            feat_dist_inside = cv2.distanceTransform(feature_mask, cv2.DIST_L2, 5)
            feat_dist_outside = cv2.distanceTransform(cv2.bitwise_not(feature_mask), cv2.DIST_L2, 5)
            feat_sdf_mm = (feat_dist_inside - feat_dist_outside) * local_mm_per_pixel
        else:
            feat_sdf_mm = np.full(scaled_shape, -10.0, dtype=np.float32)
            
        # Optional: Smooth the boundaries of the clean mask to clean up pixel steps.
        if smooth > 0:
            ksize = int(smooth * scale_factor) * 2 + 1
            clean_mask = cv2.GaussianBlur(clean_mask, (ksize, ksize), 0)
            _, clean_mask = cv2.threshold(clean_mask, 127, 255, cv2.THRESH_BINARY)
            
        # Compute 2D distance transform for the clean outer shape mask
        dist_inside = cv2.distanceTransform(clean_mask, cv2.DIST_L2, 5)
        dist_outside = cv2.distanceTransform(cv2.bitwise_not(clean_mask), cv2.DIST_L2, 5)
        
        # 3. Geodesic Centering & Captive Nut calculations
        if add_nut:
            # Require at least 7.5mm distance from the edge for the nut
            # to ensure there is enough surrounding wall thickness.
            min_radius_mm = 7.5
            valid_mask = (dist_inside * local_mm_per_pixel) >= min_radius_mm
            
            # If no point is deep enough inside, fallback to the deepest 50% region.
            if np.any(valid_mask):
                candidates_mask = valid_mask
            else:
                max_thick = np.max(dist_inside)
                candidates_mask = dist_inside >= (max_thick * 0.5) if max_thick > 0 else np.ones_like(clean_mask, dtype=bool)
                
            # Construct a grid graph where each inside pixel is a node.
            # We connect adjacent pixels to compute geodesic (shortest inside-shape) paths.
            pixel_y, pixel_x = np.where(clean_mask > 0)
            N_pixels = len(pixel_y)
            
            index_grid = np.full(clean_mask.shape, -1, dtype=np.int32)
            index_grid[pixel_y, pixel_x] = np.arange(N_pixels, dtype=np.int32)
            
            # Connections to 8 neighbors with Euclidean edge weights: 1.0 or sqrt(2)
            directions = [
                (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                (-1, -1, np.sqrt(2)), (-1, 1, np.sqrt(2)), (1, -1, np.sqrt(2)), (1, 1, np.sqrt(2))
            ]
            
            sources = []
            targets = []
            weights = []
            
            # Build sparse adjacency matrix arrays
            for dy, dx, w in directions:
                shifted_y = pixel_y + dy
                shifted_x = pixel_x + dx
                in_bounds = (shifted_y >= 0) & (shifted_y < clean_mask.shape[0]) & (shifted_x >= 0) & (shifted_x < clean_mask.shape[1])
                
                t_idx = index_grid[shifted_y[in_bounds], shifted_x[in_bounds]]
                valid_neighbors = t_idx != -1
                
                s_idx = np.arange(N_pixels)[in_bounds][valid_neighbors]
                t_idx = t_idx[valid_neighbors]
                
                sources.append(s_idx)
                targets.append(t_idx)
                weights.append(np.full_like(s_idx, w, dtype=np.float32))
                
            sources = np.concatenate(sources)
            targets = np.concatenate(targets)
            weights = np.concatenate(weights)
            
            graph = csr_matrix((weights, (sources, targets)), shape=(N_pixels, N_pixels))
            
            candidates = np.argwhere(candidates_mask)
            
            # Downsample candidate set to at most 100 points to keep runtime and memory usage low.
            num_candidates = len(candidates)
            step = max(1, num_candidates // 100)
            candidates = candidates[::step]
            candidate_indices = index_grid[candidates[:, 0], candidates[:, 1]]
            
            # Run Dijkstra's shortest path algorithm in batches to find the point that 
            # minimizes the maximum geodesic distance to any other point on the shape.
            # This minimizes the lever arm, centering the mounting point even on complex U-shapes.
            chunk_size = 50
            max_geo_dists = []
            
            for i in range(0, len(candidates), chunk_size):
                chunk_indices = candidate_indices[i:i+chunk_size]
                dists = dijkstra(graph, directed=False, indices=chunk_indices)
                dists[np.isinf(dists)] = 1e9
                max_geo_dists.append(np.max(dists, axis=1))
                
            max_geo_dists = np.concatenate(max_geo_dists)
            best_idx = np.argmin(max_geo_dists)
            
            py_idx, px_idx = int(candidates[best_idx, 0]), int(candidates[best_idx, 1])
            max_r = dist_inside[py_idx, px_idx] * local_mm_per_pixel
            
            if max_r < 4.0:
                print(f"\nWarning: A contour in {os.path.basename(out_file)} is too thin for a captive nut (max inscribed radius {max_r:.1f}mm).")
                
            # Determine the optimal sliding direction (angle) for inserting the nut.
            # We test 36 directions to see which direction remains the deepest inside the shape.
            S = 7.5  # Nut slide travel distance (reduced by 25% for a smaller footprint)
            angles = np.linspace(0, 2*np.pi, 36, endpoint=False)
            best_angle = 0
            max_dist = -1
            for a in angles:
                ex_idx = int(px_idx + (S / local_mm_per_pixel) * math.cos(a))
                ey_idx = int(py_idx + (S / local_mm_per_pixel) * math.sin(a))
                if 0 <= ex_idx < clean_mask.shape[1] and 0 <= ey_idx < clean_mask.shape[0]:
                    d = dist_inside[ey_idx, ex_idx]
                    if d > max_dist:
                        max_dist = d
                        best_angle = a
                        
            # Create a 2D physical grid in millimeters
            x_lin = np.arange(clean_mask.shape[1]) * local_mm_per_pixel
            y_lin = np.arange(clean_mask.shape[0]) * local_mm_per_pixel
            X_grid, Y_grid = np.meshgrid(x_lin, y_lin)
            
            px_mm = px_idx * local_mm_per_pixel
            py_mm = py_idx * local_mm_per_pixel
            
            dx_global = X_grid - px_mm
            dy_global = Y_grid - py_mm
            
            # Rotate coordinates so the local X-axis is aligned with the sliding path.
            lx = dx_global * (-math.cos(best_angle)) + dy_global * (-math.sin(best_angle))
            ly = dx_global * (-math.sin(best_angle)) + dy_global * (math.cos(best_angle))
            
            # Hexagon parameters (M4 nut is 7mm flat-to-flat -> flat-to-point is ~8.1mm, M4 thread is 4mm diameter)
            # Nut flat-to-flat radius is 4.0mm (with tolerances: flat-to-flat diameter = 8.0mm, flat-to-flat radius r_nut = 4.4mm)
            r_nut = 4.4
            kx = math.sqrt(3)/2
            ky = 0.5
            
            py_abs = np.abs(ly)
            
            # 2D SDF for the hexagonal seat (final resting position)
            px_seat = np.abs(lx)
            sdf_seat_2d = np.maximum(py_abs, px_seat * kx + py_abs * ky) - r_nut
            
            # 2D SDF for the entry hole (where the nut enters)
            px_entry = np.abs(lx + S)
            sdf_entry_2d = np.maximum(py_abs, px_entry * kx + py_abs * ky) - r_nut
            
            # 2D SDF for the slide corridor connecting entry to seat
            dx_slide = np.maximum(0, np.maximum(lx, -S - lx))
            sdf_slide_2d = np.maximum(py_abs, dx_slide * kx + py_abs * ky) - r_nut
            
            # 2D SDF for the capsule-shaped screw slot (M4 screw -> radius 2.25mm)
            sdf_screw_2d = np.sqrt(dx_slide**2 + ly**2) - 2.25
            
        # Get Signed Distance Field values (positive inside, negative outside)
        sdf_pixels = dist_inside - dist_outside
        sdf_mm = sdf_pixels * local_mm_per_pixel
        
        H, W = sdf_mm.shape
        
        # Configure Z resolution and discrete slices
        z_res = mm_per_pixel
        num_z_steps = int(math.ceil(depth / z_res))
        if num_z_steps < 2:
            num_z_steps = 2
            z_res = depth / num_z_steps
            
        Z_mm = np.linspace(-z_res * 2, depth + z_res * 2, num=num_z_steps + 5)
        
        # Initialize 3D grid volume
        V = np.full((H + 2, W + 2, len(Z_mm)), -10.0, dtype=np.float32)
        draft_rad = math.radians(draft_angle)
        
        # Build the 3D volume slice by slice along the Z axis
        for k, z in enumerate(Z_mm):
            # Apply draft angle taper (taper inwards towards the front face)
            taper = z * math.tan(draft_rad)
            sdf_z = sdf_mm - taper
            
            # Apply edge filleting/rounding on the front face of the pull
            if edge_radius > 0.0:
                v_bottom = np.minimum(sdf_z, z)
                if z < edge_radius:
                    mask = sdf_z < edge_radius
                    dx_edge = edge_radius - sdf_z[mask]
                    dy_edge = edge_radius - z
                    rounded = edge_radius - np.sqrt(dx_edge**2 + dy_edge**2)
                    v_bottom[mask] = rounded
            else:
                v_bottom = np.minimum(sdf_z, z)
                
            # Limit the volume height to the total depth
            v_slice = np.minimum(v_bottom, depth - z)
            
            # Carve decorative front features if requested
            if feature_depth > 0:
                a = -feat_sdf_mm
                b = z - feature_depth
                v_cut_neg = np.maximum(a, b)
                
                # Apply rounding to the decorative cuts
                if feature_edge_radius > 0.0:
                    r = feature_edge_radius
                    mask_bottom = (a > -r) & (b > -r)
                    if np.any(mask_bottom):
                        v_cut_neg[mask_bottom] = np.sqrt((a[mask_bottom] + r)**2 + (b + r)**2) - r
                    
                    v_slice_new = np.minimum(v_slice, v_cut_neg)
                    
                    mask_top = (v_slice < r) & (v_cut_neg < r)
                    if np.any(mask_top):
                        v_slice_new[mask_top] = r - np.sqrt((r - v_slice[mask_top])**2 + (r - v_cut_neg[mask_top])**2)
                    
                    v_slice = v_slice_new
                else:
                    v_slice = np.minimum(v_slice, v_cut_neg)
                    
            # Cut the captive nut and screw pockets into the back side of the pull (z_pocket = depth - z)
            if add_nut:
                z_seat_bottom = 2.0  # Bottom level of the nut pocket flat
                z_slide_bottom = 3.0  # Slide channel bottom (relative to back face)
                z_slide_top = 6.6   # Top of the nut pocket/slide channel
                z_slide_center = 4.8
                half_t = 1.8         # Half thickness of the nut pocket (3.6mm total)
                
                z_pocket = depth - z
                
                # Combine 2D shapes with 1D height limits to build 3D SDF subtractors
                v_entry_3d = np.maximum(sdf_entry_2d, z_pocket - z_slide_top)
                v_slide_3d = np.maximum(sdf_slide_2d, np.abs(z_pocket - z_slide_center) - half_t)
                v_seat_3d = np.maximum(sdf_seat_2d, np.maximum(z_seat_bottom - z_pocket, z_pocket - z_slide_top))
                v_screw_3d = np.maximum(sdf_screw_2d, z_pocket - z_seat_bottom)
                
                v_pocket = np.minimum.reduce([v_entry_3d, v_slide_3d, v_seat_3d, v_screw_3d])
                # Subtract pocket (SDF intersection with negative shape)
                v_slice = np.minimum(v_slice, v_pocket)
                
            V[1:-1, 1:-1, k] = v_slice
            
        # Extract the 3D surface mesh using Marching Cubes
        verts, faces, normals, values = measure.marching_cubes(
            V, level=0.0, spacing=(local_mm_per_pixel, local_mm_per_pixel, Z_mm[1] - Z_mm[0])
        )
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)
        
        # Center the mesh on the XY plane and align the back face with Z = 0
        mesh.apply_translation(-mesh.center_mass)
        mesh.apply_translation([0, 0, -mesh.bounds[0][2]])
        
        mesh.export(out_file)
    except Exception as e:
        print(f"\nFailed to generate mesh for {out_file}: {e}")

def get_image_tasks(image_path: str, out_dir: str, depth: float, draft_angle: float, mm_per_pixel: float, min_area: int, smooth: float, add_nut: bool, edge_radius: float, scale_factor: int, feature_depth: float, feature_edge_radius: float, feature_threshold: int):
    """
    Reads an input image, detects design contours, crops them with padding,
    and constructs a list of parameter tuples (tasks) for parallel processing.

    Parameters:
        image_path (str): Path to the input image file.
        out_dir (str): Directory where the output STL files will be saved.
        depth (float): Extrusion thickness (in mm).
        draft_angle (float): Angle for tapered sides (in degrees).
        mm_per_pixel (float): Millimeter size per image pixel.
        min_area (int): Minimum pixel area of a contour to process.
        smooth (float): Outer contour smoothing factor.
        add_nut (bool): Whether to include the captive nut pocket.
        edge_radius (float): Fillet radius (in mm) for front outer edges.
        scale_factor (int): Contour upscaling factor.
        feature_depth (float): Depth (in mm) of decorative face cuts.
        feature_edge_radius (float): Fillet radius (in mm) for decorative cuts.
        feature_threshold (int): Grayscale threshold for decorative features.

    Returns:
        list of tuple: A list of tasks, where each task is a tuple of parameters 
                       for process_contour_task.
    """
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    # Read image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return []

    # Convert to gray and invert binary threshold (black drawing on white background -> white on black)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    
    # Detect individual outer shapes
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter and sort contours by area size (largest first)
    valid_contours = []
    for c in contours:
        area = cv2.contourArea(c)
        if area >= min_area:
            valid_contours.append((c, area))
    
    valid_contours.sort(key=lambda x: x[1], reverse=True)
    print(f"Found {len(contours)} total contours in {image_path}. Processing {len(valid_contours)} contours with area >= {min_area}.")
    
    img_base = os.path.splitext(os.path.basename(image_path))[0]
    
    # Slice/crop around each contour and build task arguments
    tasks = []
    for idx, (contour, area) in enumerate(valid_contours):
        x, y, w, h = cv2.boundingRect(contour)
        # Pad crop box by 10% to ensure distance field calculations at the edges are clean
        pad = max(10, int(w * 0.1))
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(img.shape[1], x + w + pad)
        y2 = min(img.shape[0], y + h + pad)
        
        thresh_crop = thresh[y1:y2, x1:x2].copy()
        gray_crop = gray[y1:y2, x1:x2].copy()
        # Shift contour coordinates to local crop coordinate system
        shifted_contour = contour - [x1, y1]
        
        # Name the output STL file based on input image name and contour rank
        out_file = os.path.join(out_dir, f"{img_base}_design_{idx+1}.stl")
        
        tasks.append((
            out_file, area, shifted_contour, thresh_crop, gray_crop,
            depth, draft_angle, mm_per_pixel, smooth, add_nut,
            edge_radius, scale_factor, feature_depth, feature_edge_radius,
            feature_threshold
        ))
    return tasks

def print_progress_bar(iteration, total, prefix='', suffix='', decimals=1, length=40, fill='█', printEnd="\r"):
    """
    Draws a text-based progress bar on a single line in stdout.
    
    Parameters:
        iteration (int): Current completed iteration index.
        total (int): Total number of iterations.
        prefix (str): Prefix text to show on the left.
        suffix (str): Suffix text to show on the right.
        decimals (int): Number of decimals for the percentage.
        length (int): Total character width of the progress bar.
        fill (str): Progress bar fill character.
        printEnd (str): Carriage return character to keep updates on the same line.
    """
    percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
    filledLength = int(length * iteration // total)
    bar = fill * filledLength + '-' * (length - filledLength)
    sys.stdout.write(f'\r{prefix} |{bar}| {percent}% {suffix}')
    sys.stdout.flush()
    if iteration == total:
        sys.stdout.write('\n')
        sys.stdout.flush()

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed
    
    # CLI Argument Parsing
    parser = argparse.ArgumentParser(description="Convert an image of door pull designs to STL files.")
    parser.add_argument("image", nargs="+", help="Path to input PNG image(s)")
    parser.add_argument("--out-dir", default="pulls_stl", help="Output directory for STLs")
    parser.add_argument("--depth", type=float, default=10.0, help="Extrusion depth in mm")
    parser.add_argument("--draft-angle", type=float, default=5.0, help="Draft angle in degrees")
    parser.add_argument("--mm-per-pixel", type=float, default=0.1, help="Scale: mm per pixel")
    parser.add_argument("--min-area", type=float, default=200.0, help="Minimum contour area to process")
    parser.add_argument("--smooth", type=float, default=2.0, help="Amount of smoothing to apply (radius in pixels, 0 to disable)")
    parser.add_argument("--add-nut", action="store_true", default=True, help="Generate captive nut pocket")
    parser.add_argument("--no-nut", action="store_false", dest="add_nut", help="Disable captive nut pocket")
    parser.add_argument("--edge-radius", type=float, default=1.0, help="Radius for rounding the outside edges on the extrusion face (in mm)")
    parser.add_argument("--scale-factor", type=int, default=4, help="Upscale factor for smoothing pixel boundaries")
    parser.add_argument("--feature-depth", type=float, default=1.0, help="Depth of feature cuts in mm")
    parser.add_argument("--feature-edge-radius", type=float, default=0.5, help="Radius for rounding the feature cuts (in mm)")
    parser.add_argument("--feature-threshold", type=int, default=128, help="Threshold for identifying dark features (0-255)")
    parser.add_argument("--jobs", type=int, default=8, help="Number of parallel processes to run")
    
    args = parser.parse_args()
    
    # Extract tasks for each input image
    image_tasks = {}
    for img_path in args.image:
        tasks = get_image_tasks(
            img_path, args.out_dir, args.depth, args.draft_angle,
            args.mm_per_pixel, args.min_area, args.smooth, args.add_nut,
            args.edge_radius, args.scale_factor, args.feature_depth,
            args.feature_edge_radius, args.feature_threshold
        )
        if tasks:
            image_tasks[img_path] = tasks
            
    all_tasks = []
    for tasks in image_tasks.values():
        all_tasks.extend(tasks)
        
    print(f"Total contours to process: {len(all_tasks)}")
    
    if len(all_tasks) == 0:
        print("No contours found to process.")
    else:
        global_start_time = time.time()
        print(f"Starting parallel processing with {args.jobs} jobs...")
        
        # Dispatch tasks to the process pool executor
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            future_to_task = {}
            image_futures = {img_path: set() for img_path in image_tasks}
            
            for img_path, tasks in image_tasks.items():
                for task in tasks:
                    future = executor.submit(process_contour_task, task)
                    future_to_task[future] = (img_path, task)
                    image_futures[img_path].add(future)
                    
            completed_count = 0
            total_count = len(all_tasks)
            image_start_times = {img_path: global_start_time for img_path in image_tasks}
            image_completed = set()
            
            # Initial print of progress bar
            print_progress_bar(0, total_count, prefix='Progress:', suffix='Complete', length=40)
            
            # Monitor job progress as they complete
            for future in as_completed(future_to_task):
                completed_count += 1
                img_path, task = future_to_task[future]
                
                # Update progress bar
                print_progress_bar(completed_count, total_count, prefix='Progress:', suffix=f'{completed_count}/{total_count} Contours', length=40)
                
                image_futures[img_path].remove(future)
                
                # If all tasks associated with a particular image have finished, print statistics
                if len(image_futures[img_path]) == 0 and img_path not in image_completed:
                    image_completed.add(img_path)
                    end_time = time.time()
                    elapsed = end_time - image_start_times[img_path]
                    num_contours = len(image_tasks[img_path])
                    img_name = os.path.basename(img_path)
                    
                    # Print statistics line cleanly
                    sys.stdout.write('\n')
                    sys.stdout.write(f"[Stats] Image '{img_name}': Processed {num_contours} contours in {elapsed:.2f}s ({elapsed/num_contours:.2f}s/contour, {num_contours/elapsed:.2f} contours/s)\n")
                    sys.stdout.flush()
                    
                    # Reprint progress bar at the correct new bottom position
                    print_progress_bar(completed_count, total_count, prefix='Progress:', suffix=f'{completed_count}/{total_count} Contours', length=40)
                    
        total_elapsed = time.time() - global_start_time
        print(f"\nAll processing completed in {total_elapsed:.2f}s.")
