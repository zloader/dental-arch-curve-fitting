import numpy as np
import open3d as o3d
from scipy import interpolate
from scipy.optimize import minimize
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
from datetime import datetime


class DentalArchProcessor:
    def __init__(self, stl_path):
        """Initialize with STL file path"""
        self.mesh = o3d.io.read_triangle_mesh(stl_path)
        self.arch_curve = None
        self.occlusal_points = None
        self.jaw_type = None
        self.detected_teeth = []
        self.detected_gaps = []

    def preprocess_mesh(self):
        """Clean and orient the mesh"""
        # Remove duplicates and repair
        self.mesh.remove_duplicated_vertices()
        self.mesh.remove_duplicated_triangles()
        self.mesh.remove_degenerate_triangles()
        self.mesh.remove_non_manifold_edges()

        # Smooth the mesh
        self.mesh = self.mesh.filter_smooth_laplacian(number_of_iterations=10)

        # Compute normals
        self.mesh.compute_vertex_normals()

        return self.mesh

    def detect_jaw_type(self):
        """Detect if this is an upper or lower jaw"""
        vertices = np.asarray(self.mesh.vertices)
        normals = np.asarray(self.mesh.vertex_normals)

        if len(normals) == 0:
            self.mesh.compute_vertex_normals()
            normals = np.asarray(self.mesh.vertex_normals)

        # Determine up direction (axis with most variation)
        x_range = vertices[:, 0].max() - vertices[:, 0].min()
        y_range = vertices[:, 1].max() - vertices[:, 1].min()
        z_range = vertices[:, 2].max() - vertices[:, 2].min()
        up_axis = np.argmin([x_range, y_range, z_range])

        print(f"Up axis: {['X', 'Y', 'Z'][up_axis]} (range: {[x_range, y_range, z_range][up_axis]:.2f})")

        # Get the "top" portion of the mesh to analyze
        axis_values = vertices[:, up_axis]
        axis_median = np.median(axis_values)

        # Look at points in the upper half of the mesh
        upper_half_mask = axis_values > axis_median
        upper_half_normals = normals[upper_half_mask, up_axis]

        # Look at points in the lower half of the mesh
        lower_half_mask = axis_values < axis_median
        lower_half_normals = normals[lower_half_mask, up_axis]

        # Analyze normal distributions
        upper_positive = np.sum(upper_half_normals > 0.3)
        upper_negative = np.sum(upper_half_normals < -0.3)
        lower_positive = np.sum(lower_half_normals > 0.3)
        lower_negative = np.sum(lower_half_normals < -0.3)

        print(f"Upper half normals - Positive: {upper_positive}, Negative: {upper_negative}")
        print(f"Lower half normals - Positive: {lower_positive}, Negative: {lower_negative}")

        # Additional geometric analysis: check mesh curvature/concavity
        # Upper jaws tend to be more "bowl-shaped" (concave), lower jaws more "dome-shaped" (convex)

        # Calculate average curvature direction
        # Upper jaw: occlusal surface faces down, so we expect more negative normals in the "contact" area
        # Lower jaw: occlusal surface faces up, so we expect more positive normals in the "contact" area

        # Find the middle region (likely occlusal surface)
        middle_third_min = axis_median - (axis_values.max() - axis_median) * 0.2
        middle_third_max = axis_median + (axis_values.max() - axis_median) * 0.2
        middle_mask = (axis_values > middle_third_min) & (axis_values < middle_third_max)
        middle_normals = normals[middle_mask, up_axis]

        middle_positive = np.sum(middle_normals > 0.2)
        middle_negative = np.sum(middle_normals < -0.2)

        print(f"Middle region normals - Positive: {middle_positive}, Negative: {middle_negative}")

        # Decision logic
        # Upper jaw characteristics:
        # - More downward normals in the middle/contact area
        # - Bowl-like shape (concave)
        # Lower jaw characteristics:
        # - More upward normals in the middle/contact area
        # - Dome-like shape (convex)

        score_upper = 0
        score_lower = 0

        # Score based on middle region (most important for occlusal surface)
        if middle_negative > middle_positive * 1.2:
            score_upper += 3
            print("Middle region suggests upper jaw (more downward normals)")
        elif middle_positive > middle_negative * 1.2:
            score_lower += 3
            print("Middle region suggests lower jaw (more upward normals)")

        # Score based on overall distribution
        if upper_negative > upper_positive:
            score_upper += 1
            print("Upper region suggests upper jaw (more downward normals)")
        else:
            score_lower += 1
            print("Upper region suggests lower jaw (more upward normals)")

        # Score based on geometric shape analysis
        # Check if the mesh is more "open" at the top (upper jaw) or bottom (lower jaw)
        top_10_percent = np.percentile(axis_values, 90)
        bottom_10_percent = np.percentile(axis_values, 10)

        top_mask = axis_values > top_10_percent
        bottom_mask = axis_values < bottom_10_percent

        top_spread = np.std(vertices[top_mask][:, :2]) if np.sum(top_mask) > 0 else 0
        bottom_spread = np.std(vertices[bottom_mask][:, :2]) if np.sum(bottom_mask) > 0 else 0

        print(f"Spread analysis - Top: {top_spread:.2f}, Bottom: {bottom_spread:.2f}")

        if top_spread > bottom_spread * 1.1:
            score_upper += 1
            print("Shape suggests upper jaw (more open at top)")
        elif bottom_spread > top_spread * 1.1:
            score_lower += 1
            print("Shape suggests lower jaw (more open at bottom)")

        # Make final decision
        print(f"Final scores - Upper: {score_upper}, Lower: {score_lower}")

        if score_upper > score_lower:
            jaw_type = "upper"
        elif score_lower > score_upper:
            jaw_type = "lower"
        else:
            # Tie-breaker: use the original simple method
            if middle_negative > middle_positive:
                jaw_type = "upper"
            else:
                jaw_type = "lower"
            print("Using tie-breaker logic")

        print(f"Detected jaw type: {jaw_type}")
        return jaw_type, up_axis

    def extract_occlusal_surface(self, height_threshold=0.8, normal_threshold=0.3):
        """Extract the occlusal (biting) surface points"""
        vertices = np.asarray(self.mesh.vertices)
        normals = np.asarray(self.mesh.vertex_normals)

        print(f"Total vertices: {len(vertices)}")
        print(f"Vertex range - X: [{vertices[:, 0].min():.2f}, {vertices[:, 0].max():.2f}]")
        print(f"Vertex range - Y: [{vertices[:, 1].min():.2f}, {vertices[:, 1].max():.2f}]")
        print(f"Vertex range - Z: [{vertices[:, 2].min():.2f}, {vertices[:, 2].max():.2f}]")

        # Detect jaw type and up axis
        jaw_type, up_axis = self.detect_jaw_type()

        print(f"Detected up axis: {['X', 'Y', 'Z'][up_axis]}")

        # Choose appropriate normal direction based on jaw type
        if jaw_type == "upper":
            # Upper jaw: occlusal surface normals point downward
            normal_mask = normals[:, up_axis] < -normal_threshold
            # Use lower portion of the upper jaw (closer to occlusal surface)
            axis_max = vertices[:, up_axis].max()
            axis_min = vertices[:, up_axis].min()
            axis_threshold = axis_min + (axis_max - axis_min) * (1 - height_threshold)
            position_mask = vertices[:, up_axis] < axis_threshold
        else:
            # Lower jaw: occlusal surface normals point upward
            normal_mask = normals[:, up_axis] > normal_threshold
            # Use upper portion of the lower jaw
            axis_max = vertices[:, up_axis].max()
            axis_min = vertices[:, up_axis].min()
            axis_threshold = axis_min + (axis_max - axis_min) * height_threshold
            position_mask = vertices[:, up_axis] > axis_threshold

        print(f"Points with correct normal orientation: {np.sum(normal_mask)}")
        print(f"Points in target region: {np.sum(position_mask)}")

        # Combine masks
        occlusal_mask = normal_mask & position_mask
        print(f"Final occlusal points: {np.sum(occlusal_mask)}")

        # Fallback strategies
        if np.sum(occlusal_mask) == 0:
            print("No occlusal points found! Trying fallback strategies...")

            # Fallback 1: Try just normal direction
            occlusal_mask = normal_mask
            print(f"Fallback 1 - normal only: {np.sum(occlusal_mask)}")

            if np.sum(occlusal_mask) == 0:
                # Fallback 2: Try just position
                occlusal_mask = position_mask
                print(f"Fallback 2 - position only: {np.sum(occlusal_mask)}")

                if np.sum(occlusal_mask) == 0:
                    # Fallback 3: Use extreme points based on jaw type
                    if jaw_type == "upper":
                        # Use bottom 20% for upper jaw
                        sorted_indices = np.argsort(vertices[:, up_axis])
                        extreme_20_percent = int(0.2 * len(vertices))
                        occlusal_mask = np.zeros(len(vertices), dtype=bool)
                        occlusal_mask[sorted_indices[:extreme_20_percent]] = True
                    else:
                        # Use top 20% for lower jaw
                        sorted_indices = np.argsort(vertices[:, up_axis])
                        extreme_20_percent = int(0.2 * len(vertices))
                        occlusal_mask = np.zeros(len(vertices), dtype=bool)
                        occlusal_mask[sorted_indices[-extreme_20_percent:]] = True

                    print(f"Fallback 3 - extreme points: {np.sum(occlusal_mask)}")

        # Additional filtering to remove outliers
        candidate_points = vertices[occlusal_mask]

        if len(candidate_points) > 100:  # Only filter if we have enough points
            # Remove points that are too far from the median in any direction
            for axis in range(3):
                median_val = np.median(candidate_points[:, axis])
                std_val = np.std(candidate_points[:, axis])
                axis_mask = np.abs(candidate_points[:, axis] - median_val) < 3 * std_val
                candidate_points = candidate_points[axis_mask]

                # Update the full mask
                if len(candidate_points) > 0:
                    # Find which original points are still in candidate_points
                    original_indices = np.where(occlusal_mask)[0]
                    remaining_mask = np.zeros(len(vertices), dtype=bool)
                    for point in candidate_points:
                        distances = np.sum((vertices - point) ** 2, axis=1)
                        closest_idx = np.argmin(distances)
                        remaining_mask[closest_idx] = True
                    occlusal_mask = remaining_mask

            print(f"After outlier removal: {np.sum(occlusal_mask)}")

        self.occlusal_points = vertices[occlusal_mask]
        self.jaw_type = jaw_type

        if len(self.occlusal_points) == 0:
            raise ValueError("Could not extract any occlusal points. Check your STL file orientation.")

        return self.occlusal_points

    def fit_arch_curve_polynomial(self, degree=3):
        """Fit polynomial curve to occlusal points"""
        if self.occlusal_points is None:
            self.extract_occlusal_surface()

        points = self.occlusal_points

        if len(points) == 0:
            raise ValueError("No occlusal points available for fitting")

        print(f"Fitting polynomial to {len(points)} points")

        # Project to XY plane and fit polynomial
        x, y = points[:, 0], points[:, 1]

        # Check if we have enough variation in X and Y
        x_range = x.max() - x.min()
        y_range = y.max() - y.min()

        print(f"Point spread - X: {x_range:.2f}, Y: {y_range:.2f}")

        if x_range < 1e-6 or y_range < 1e-6:
            raise ValueError("Points don't have enough variation for curve fitting")

        # Sort points by angle to handle U-shape properly
        center_x, center_y = np.mean(x), np.mean(y)
        angles = np.arctan2(y - center_y, x - center_x)
        sorted_indices = np.argsort(angles)

        x_sorted = x[sorted_indices]
        y_sorted = y[sorted_indices]

        # Remove duplicate x values for polynomial fitting
        unique_x, unique_indices = np.unique(x_sorted, return_index=True)
        unique_y = y_sorted[unique_indices]

        if len(unique_x) < degree + 1:
            print(f"Not enough unique points for degree {degree}, reducing to {len(unique_x) - 1}")
            degree = max(1, len(unique_x) - 1)

        # Fit polynomial
        coeffs = np.polyfit(unique_x, unique_y, degree)

        # Generate smooth curve
        x_curve = np.linspace(unique_x.min(), unique_x.max(), 100)
        y_curve = np.polyval(coeffs, x_curve)

        # Add Z coordinates (average height)
        z_curve = np.full_like(x_curve, np.mean(points[:, 2]))

        self.arch_curve = np.column_stack([x_curve, y_curve, z_curve])

        return self.arch_curve, coeffs

    def fit_arch_curve_spline(self, smoothing_factor=0.1):
        """Fit B-spline curve to occlusal points"""
        if self.occlusal_points is None:
            self.extract_occlusal_surface()

        points = self.occlusal_points

        # Use DBSCAN to remove outliers
        clustering = DBSCAN(eps=2.0, min_samples=5).fit(points)
        main_cluster_mask = clustering.labels_ == 0  # Largest cluster
        filtered_points = points[main_cluster_mask]

        # Sort points along the arch
        center = np.mean(filtered_points, axis=0)
        angles = np.arctan2(filtered_points[:, 1] - center[1],
                            filtered_points[:, 0] - center[0])
        sorted_indices = np.argsort(angles)
        sorted_points = filtered_points[sorted_indices]

        # Parameterize by cumulative distance
        distances = np.sqrt(np.sum(np.diff(sorted_points, axis=0) ** 2, axis=1))
        t = np.concatenate([[0], np.cumsum(distances)])

        # Fit splines for each coordinate
        spline_x = interpolate.UnivariateSpline(t, sorted_points[:, 0], s=smoothing_factor * len(t))
        spline_y = interpolate.UnivariateSpline(t, sorted_points[:, 1], s=smoothing_factor * len(t))
        spline_z = interpolate.UnivariateSpline(t, sorted_points[:, 2], s=smoothing_factor * len(t))

        # Generate smooth curve
        t_new = np.linspace(0, t[-1], 200)
        self.arch_curve = np.column_stack([
            spline_x(t_new),
            spline_y(t_new),
            spline_z(t_new)
        ])

        return self.arch_curve, (spline_x, spline_y, spline_z)

    def fit_parametric_arch(self, arch_type='parabolic'):
        """Fit parametric dental arch model"""
        if self.occlusal_points is None:
            self.extract_occlusal_surface()

        points = self.occlusal_points[:, :2]  # Use XY only

        def parabolic_arch(params, t):
            """Parabolic arch model: x = a*t^2 + b, y = c*t"""
            a, b, c, d = params
            x = a * t ** 2 + b
            y = c * t + d
            return np.column_stack([x, y])

        def beta_function_arch(params, t):
            """Beta function arch model"""
            a, b, alpha, beta = params
            r = a * (np.sin(t)) ** alpha * (np.cos(t)) ** beta
            x = r * np.cos(t) + b
            y = r * np.sin(t)
            return np.column_stack([x, y])

        # Initial parameter guess
        if arch_type == 'parabolic':
            initial_params = [0.1, 0, 1, 0]
            arch_func = parabolic_arch
        else:  # beta function
            initial_params = [10, 0, 2, 2]
            arch_func = beta_function_arch

        def objective(params):
            """Minimize distance between model and points"""
            if arch_type == 'parabolic':
                t_range = np.linspace(-1, 1, len(points))
            else:
                t_range = np.linspace(0, np.pi, len(points))

            model_points = arch_func(params, t_range)

            # Find closest model point for each data point
            distances = []
            for point in points:
                dists = np.sqrt(np.sum((model_points - point) ** 2, axis=1))
                distances.append(np.min(dists))

            return np.mean(distances)

        # Optimize parameters
        result = minimize(objective, initial_params, method='BFGS')
        optimal_params = result.x

        # Generate fitted curve
        if arch_type == 'parabolic':
            t_curve = np.linspace(-1, 1, 100)
        else:
            t_curve = np.linspace(0, np.pi, 100)

        curve_2d = arch_func(optimal_params, t_curve)
        z_avg = np.mean(self.occlusal_points[:, 2])
        self.arch_curve = np.column_stack([curve_2d, np.full(len(curve_2d), z_avg)])

        return self.arch_curve, optimal_params

    def detect_teeth_and_gaps(self, segment_count=16, distance_threshold=3.0,
                              tooth_width_threshold=1.5):
        """Detect individual teeth and gaps with numbering"""
        if self.arch_curve is None:
            raise ValueError("Must fit arch curve first")

        # Standard dental numbering systems (16 teeth per jaw max)
        if self.jaw_type == "upper":
            # Upper jaw: right to left from patient's perspective
            # Palmer: 1-16, FDI: 18,17,16,15,14,13,12,11,21,22,23,24,25,26,27,28
            tooth_numbers_palmer = [8, 7, 6, 5, 4, 3, 2, 1, 1, 2, 3, 4, 5, 6, 7, 8]  # Right 8-1, Left 1-8
            tooth_numbers_fdi = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]  # FDI upper
        else:
            # Lower jaw: right to left from patient's perspective
            # Palmer: 17-32, FDI: 48,47,46,45,44,43,42,41,31,32,33,34,35,36,37,38
            tooth_numbers_palmer = [8, 7, 6, 5, 4, 3, 2, 1, 1, 2, 3, 4, 5, 6, 7, 8]  # Right 8-1, Left 1-8
            tooth_numbers_fdi = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]  # FDI lower

        # Limit to actual segment count to avoid out-of-bounds
        tooth_numbers_palmer = tooth_numbers_palmer[:segment_count]
        tooth_numbers_fdi = tooth_numbers_fdi[:segment_count]

        teeth = []
        gaps = []
        curve_points = self.arch_curve
        mesh_vertices = np.asarray(self.mesh.vertices)

        # Divide curve into segments (expected tooth positions)
        segment_length = len(curve_points) // segment_count

        for i in range(segment_count):
            start_idx = i * segment_length
            end_idx = min((i + 1) * segment_length, len(curve_points))
            segment_points = curve_points[start_idx:end_idx]

            if len(segment_points) == 0:
                continue

            # Find mesh points near this segment
            segment_center = np.mean(segment_points, axis=0)

            # Calculate distances from mesh vertices to segment points
            min_distances = []
            closest_mesh_points = []

            for seg_point in segment_points:
                distances = np.sqrt(np.sum((mesh_vertices - seg_point) ** 2, axis=1))
                min_dist = np.min(distances)
                closest_idx = np.argmin(distances)
                min_distances.append(min_dist)
                closest_mesh_points.append(mesh_vertices[closest_idx])

            avg_distance = np.mean(min_distances)
            closest_mesh_points = np.array(closest_mesh_points)

            # Determine if this is a tooth or gap
            is_tooth = avg_distance <= distance_threshold

            if is_tooth:
                # Additional check: tooth should have sufficient width/volume
                if len(closest_mesh_points) > 0:
                    tooth_width = np.max(np.sqrt(np.sum(
                        (closest_mesh_points - segment_center) ** 2, axis=1)))

                    if tooth_width >= tooth_width_threshold:
                        # Calculate bounding box
                        bbox_min = np.min(closest_mesh_points, axis=0)
                        bbox_max = np.max(closest_mesh_points, axis=0)

                        tooth_info = {
                            'segment': i,
                            'tooth_number_palmer': tooth_numbers_palmer[i],
                            'tooth_number_fdi': tooth_numbers_fdi[i],
                            'center': segment_center,
                            'avg_distance': avg_distance,
                            'width': tooth_width,
                            'bbox_min': bbox_min,
                            'bbox_max': bbox_max,
                            'mesh_points': closest_mesh_points,
                            'arch_segment': segment_points,
                            'confidence': min(1.0, tooth_width_threshold / max(avg_distance, 0.1))
                        }
                        teeth.append(tooth_info)
                    else:
                        # Too narrow, likely a gap
                        gap_info = {
                            'segment': i,
                            'expected_tooth_palmer': tooth_numbers_palmer[i],
                            'expected_tooth_fdi': tooth_numbers_fdi[i],
                            'center': segment_center,
                            'avg_distance': avg_distance,
                            'width': tooth_width,
                            'reason': 'insufficient_width'
                        }
                        gaps.append(gap_info)
                else:
                    # No mesh points found
                    gap_info = {
                        'segment': i,
                        'expected_tooth_palmer': tooth_numbers_palmer[i],
                        'expected_tooth_fdi': tooth_numbers_fdi[i],
                        'center': segment_center,
                        'avg_distance': avg_distance,
                        'width': 0,
                        'reason': 'no_mesh_points'
                    }
                    gaps.append(gap_info)
            else:
                # Distance too large, likely a gap
                gap_info = {
                    'segment': i,
                    'expected_tooth_palmer': tooth_numbers_palmer[i],
                    'expected_tooth_fdi': tooth_numbers_fdi[i],
                    'center': segment_center,
                    'avg_distance': avg_distance,
                    'width': 0,
                    'reason': 'excessive_distance'
                }
                gaps.append(gap_info)

        self.detected_teeth = teeth
        self.detected_gaps = gaps

        return teeth, gaps

    def detect_gaps(self, segment_count=16, distance_threshold=3.0):
        """Legacy method - now calls the enhanced detection"""
        teeth, gaps = self.detect_teeth_and_gaps(segment_count, distance_threshold)
        return gaps

    def visualize_results(self, show_gaps=True, show_bounding_boxes=True, numbering_system='palmer'):
        """Visualize the mesh, arch curve, detected teeth and gaps with numbering"""
        fig = plt.figure(figsize=(18, 12))

        # Create three subplots: 3D view, top-down view, and summary
        ax1 = fig.add_subplot(221, projection='3d')
        ax2 = fig.add_subplot(222)
        ax3 = fig.add_subplot(223)
        ax4 = fig.add_subplot(224)

        # Plot mesh vertices in 3D
        vertices = np.asarray(self.mesh.vertices)
        ax1.scatter(vertices[::20, 0], vertices[::20, 1], vertices[::20, 2],
                    c='lightblue', alpha=0.2, s=0.5, label='Mesh')

        # Plot occlusal points in 3D
        if self.occlusal_points is not None:
            ax1.scatter(self.occlusal_points[::5, 0], self.occlusal_points[::5, 1],
                        self.occlusal_points[::5, 2], c='blue', s=2, alpha=0.6, label='Occlusal Surface')

            # Top-down view of occlusal points
            ax2.scatter(self.occlusal_points[::5, 0], self.occlusal_points[::5, 1],
                        c='blue', s=3, alpha=0.4, label='Occlusal Points')

        # Plot arch curve
        if self.arch_curve is not None:
            ax1.plot(self.arch_curve[:, 0], self.arch_curve[:, 1],
                     self.arch_curve[:, 2], c='red', linewidth=2, label='Fitted Arch')

            # Top-down view of arch curve
            ax2.plot(self.arch_curve[:, 0], self.arch_curve[:, 1],
                     c='red', linewidth=2, label='Fitted Arch')

        # Detect teeth and gaps
        try:
            teeth, gaps = self.detect_teeth_and_gaps()

            # Plot detected teeth
            for i, tooth in enumerate(teeth):
                center = tooth['center']
                tooth_num = tooth[f'tooth_number_{numbering_system}']

                # 3D view
                ax1.scatter(center[0], center[1], center[2],
                            c='green', s=100, marker='o',
                            edgecolors='darkgreen', linewidth=2,
                            label='Detected Tooth' if i == 0 else "")

                # Top-down view
                ax2.scatter(center[0], center[1], c='green', s=80, marker='o',
                            edgecolors='darkgreen', linewidth=2,
                            label='Detected Tooth' if i == 0 else "")
                ax2.annotate(f'T{tooth_num}', (center[0], center[1]),
                             xytext=(5, 5), textcoords='offset points',
                             fontsize=9, fontweight='bold', color='darkgreen')

                # Show bounding boxes in top-down view
                if show_bounding_boxes and 'bbox_min' in tooth:
                    bbox_min = tooth['bbox_min']
                    bbox_max = tooth['bbox_max']

                    # Draw rectangle
                    width = bbox_max[0] - bbox_min[0]
                    height = bbox_max[1] - bbox_min[1]
                    rect = plt.Rectangle((bbox_min[0], bbox_min[1]), width, height,
                                         fill=False, edgecolor='green', alpha=0.5, linestyle='--')
                    ax2.add_patch(rect)

            # Plot gaps
            if show_gaps:
                for i, gap in enumerate(gaps):
                    center = gap['center']
                    expected_num = gap[f'expected_tooth_{numbering_system}']

                    # 3D view
                    ax1.scatter(center[0], center[1], center[2],
                                c='red', s=150, marker='X',
                                edgecolors='darkred', linewidth=2,
                                label='Missing Tooth' if i == 0 else "")

                    # Top-down view
                    ax2.scatter(center[0], center[1], c='red', s=120, marker='X',
                                edgecolors='darkred', linewidth=2,
                                label='Missing Tooth' if i == 0 else "")
                    ax2.annotate(f'M{expected_num}', (center[0], center[1]),
                                 xytext=(5, -15), textcoords='offset points',
                                 fontsize=9, fontweight='bold', color='darkred')

            # Create summary charts
            self._create_summary_charts(ax3, ax4, teeth, gaps, numbering_system)

            # Print detailed results
            print(f"\n=== DENTAL ANALYSIS RESULTS ({self.jaw_type.upper()} JAW) ===")
            print(f"Numbering System: {numbering_system.upper()}")
            print(f"\nDetected Teeth: {len(teeth)}")
            for tooth in teeth:
                tooth_num = tooth[f'tooth_number_{numbering_system}']
                conf = tooth['confidence']
                print(f"  • Tooth {tooth_num}: Confidence {conf:.2f}, Width {tooth['width']:.1f}mm")

            print(f"\nMissing Teeth: {len(gaps)}")
            for gap in gaps:
                expected_num = gap[f'expected_tooth_{numbering_system}']
                reason = gap['reason'].replace('_', ' ').title()
                print(f"  • Missing Tooth {expected_num}: {reason} (Distance: {gap['avg_distance']:.1f}mm)")

        except Exception as e:
            print(f"Tooth/gap detection failed: {e}")
            import traceback
            traceback.print_exc()

        # Set labels and titles
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        ax1.legend(loc='upper left', fontsize=8)
        title = f'3D View - {self.jaw_type.title() if self.jaw_type else "Unknown"} Jaw'
        ax1.set_title(title)

        ax2.set_xlabel('X (mm)')
        ax2.set_ylabel('Y (mm)')
        ax2.legend(loc='upper left', fontsize=8)
        ax2.set_title(f'Top-Down View ({numbering_system.upper()} Numbering)')
        ax2.set_aspect('equal')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def _create_summary_charts(self, ax3, ax4, teeth, gaps, numbering_system):
        """Create summary charts for tooth analysis"""

        # Chart 1: Tooth presence/absence map
        all_expected = len(self.detected_teeth) + len(self.detected_gaps)
        if all_expected == 0:
            all_expected = 16  # Default fallback

        # Get actual tooth and gap numbers from our detection results
        detected_tooth_numbers = [tooth[f'tooth_number_{numbering_system}'] for tooth in teeth]
        missing_tooth_numbers = [gap[f'expected_tooth_{numbering_system}'] for gap in gaps]

        print(f"DEBUG - Detected teeth: {detected_tooth_numbers}")
        print(f"DEBUG - Missing teeth: {missing_tooth_numbers}")

        # Create a combined list of all possible positions
        all_positions = detected_tooth_numbers + missing_tooth_numbers
        all_positions = sorted(list(set(all_positions)))  # Remove duplicates and sort

        print(f"DEBUG - All positions: {all_positions}")

        if not all_positions:
            # Fallback if no positions detected
            all_positions = list(range(1, 9))  # Show 8 positions as example

        colors = []
        labels = []

        for pos in all_positions:
            if pos in detected_tooth_numbers:
                colors.append('green')
                labels.append(f'T{pos}')
            elif pos in missing_tooth_numbers:
                colors.append('red')
                labels.append(f'M{pos}')
            else:
                colors.append('gray')
                labels.append(f'{pos}')

        # Create the bar chart
        positions_indices = list(range(len(all_positions)))
        bars = ax3.bar(positions_indices, [1] * len(all_positions), color=colors, alpha=0.7)

        ax3.set_xlabel('Tooth Position')
        ax3.set_ylabel('Status')
        ax3.set_title('Tooth Presence Map')
        ax3.set_xticks(positions_indices)

        # Format x-axis labels based on numbering system
        if numbering_system == 'palmer':
            # For Palmer, just show the number
            display_labels = [str(pos) for pos in all_positions]
        else:
            # For FDI, show the full number
            display_labels = [str(pos) for pos in all_positions]

        ax3.set_xticklabels(display_labels, rotation=45, fontsize=8)
        ax3.set_ylim(0, 1.2)

        # Add status indicators above bars
        for i, (pos, color) in enumerate(zip(all_positions, colors)):
            status = 'Present' if color == 'green' else 'Missing' if color == 'red' else 'Unknown'
            ax3.text(i, 1.05, status[0], ha='center', va='bottom', fontsize=8, fontweight='bold')

        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='green', alpha=0.7, label='Present'),
                           Patch(facecolor='red', alpha=0.7, label='Missing'),
                           Patch(facecolor='gray', alpha=0.7, label='Unknown')]
        ax3.legend(handles=legend_elements, loc='upper right', fontsize=8)

        # Chart 2: Confidence scores for detected teeth
        if teeth:
            tooth_labels = [f"T{tooth[f'tooth_number_{numbering_system}']}" for tooth in teeth]
            confidences = [tooth['confidence'] for tooth in teeth]

            bars = ax4.bar(range(len(teeth)), confidences,
                           color=['green' if c > 0.7 else 'orange' if c > 0.4 else 'red' for c in confidences])
            ax4.set_xlabel('Detected Teeth')
            ax4.set_ylabel('Confidence Score')
            ax4.set_title('Tooth Detection Confidence')
            ax4.set_xticks(range(len(teeth)))
            ax4.set_xticklabels(tooth_labels, rotation=45, fontsize=8)
            ax4.set_ylim(0, 1)
            ax4.axhline(y=0.7, color='green', linestyle='--', alpha=0.5, label='High Confidence')
            ax4.axhline(y=0.4, color='orange', linestyle='--', alpha=0.5, label='Medium Confidence')
            ax4.legend(fontsize=8)
        else:
            ax4.text(0.5, 0.5, 'No teeth detected', ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Tooth Detection Confidence')

    def export_results(self, filename=None, numbering_system='palmer'):
        """Export detection results to a structured format"""
        if not hasattr(self, 'detected_teeth') or not hasattr(self, 'detected_gaps'):
            print("No detection results to export. Run detect_teeth_and_gaps() first.")
            return

        if filename is None:
            filename = f"dental_analysis_{self.jaw_type}_{numbering_system}.txt"

        with open(filename, 'w') as f:
            f.write(f"DENTAL ANALYSIS RESULTS\n")
            f.write(f"========================\n")
            f.write(f"Jaw Type: {self.jaw_type.upper()}\n")
            f.write(f"Numbering System: {numbering_system.upper()}\n")
            f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write(f"DETECTED TEETH ({len(self.detected_teeth)}):\n")
            f.write("-" * 40 + "\n")
            for tooth in self.detected_teeth:
                tooth_num = tooth[f'tooth_number_{numbering_system}']
                f.write(f"Tooth {tooth_num}:\n")
                f.write(f"  Position: ({tooth['center'][0]:.2f}, {tooth['center'][1]:.2f}, {tooth['center'][2]:.2f})\n")
                f.write(f"  Confidence: {tooth['confidence']:.3f}\n")
                f.write(f"  Width: {tooth['width']:.2f} mm\n")
                if 'bbox_min' in tooth:
                    f.write(
                        f"  Bounding Box: ({tooth['bbox_min'][0]:.2f}, {tooth['bbox_min'][1]:.2f}, {tooth['bbox_min'][2]:.2f}) to ")
                    f.write(f"({tooth['bbox_max'][0]:.2f}, {tooth['bbox_max'][1]:.2f}, {tooth['bbox_max'][2]:.2f})\n")
                f.write("\n")

            f.write(f"MISSING TEETH ({len(self.detected_gaps)}):\n")
            f.write("-" * 40 + "\n")
            for gap in self.detected_gaps:
                expected_num = gap[f'expected_tooth_{numbering_system}']
                f.write(f"Missing Tooth {expected_num}:\n")
                f.write(
                    f"  Expected Position: ({gap['center'][0]:.2f}, {gap['center'][1]:.2f}, {gap['center'][2]:.2f})\n")
                f.write(f"  Reason: {gap['reason'].replace('_', ' ').title()}\n")
                f.write(f"  Distance to Mesh: {gap['avg_distance']:.2f} mm\n\n")

        print(f"Results exported to: {filename}")

        return filename


# Example usage with debugging
if __name__ == "__main__":
    # Initialize processor
    try:
        processor = DentalArchProcessor("./data/jaw-bottom.stl")
        print("STL file loaded successfully")

        # Preprocess mesh
        processor.preprocess_mesh()
        print("Mesh preprocessing completed")

        # Extract occlusal surface with debugging
        processor.extract_occlusal_surface()
        print("Occlusal surface extraction completed")

        # Try polynomial curve fitting first (most robust)
        print("\nFitting polynomial curve...")
        try:
            arch_poly, coeffs = processor.fit_arch_curve_polynomial(degree=2)  # Start with degree 2
            print("Polynomial fitting successful")

            # Detect teeth and gaps with numbering
            print("\nDetecting teeth and gaps...")
            teeth, gaps = processor.detect_teeth_and_gaps()

            # Visualize with different numbering systems
            print("\nVisualizing with Palmer numbering...")
            processor.visualize_results(show_gaps=True, numbering_system='palmer')

            print("\nVisualizing with FDI numbering...")
            processor.visualize_results(show_gaps=True, numbering_system='fdi')

            # Export results
            processor.export_results(numbering_system='palmer')

        except Exception as e:
            print(f"Polynomial fitting failed: {e}")
            print("Trying spline fitting...")

            try:
                arch_spline, splines = processor.fit_arch_curve_spline()
                print("Spline fitting successful")
                gaps = processor.detect_gaps()
                processor.visualize_results(show_gaps=True, numbering_system='palmer')
            except Exception as e2:
                print(f"Spline fitting also failed: {e2}")
                print("Please check your STL file - it may not contain a recognizable jaw structure")

    except FileNotFoundError:
        print("STL file not found. Please check the file path.")
        print("Using a sample mesh for demonstration...")

        # Create a sample jaw-like mesh for testing
        import open3d as o3d


# OopCompanion:suppressRename


# OopCompanion:suppressRename


# OopCompanion:suppressRename


# OopCompanion:suppressRename

        # Create a simple U-shaped mesh
        theta = np.linspace(0, np.pi, 50)
        r = 10
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        z = np.zeros_like(x) + 5

        # Add some noise to make it more realistic
        x += np.random.normal(0, 0.5, len(x))
        y += np.random.normal(0, 0.5, len(y))
        z += np.random.normal(0, 0.2, len(z))

        points = np.column_stack([x, y, z])

        # Create a simple mesh from points
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        mesh = pcd.compute_convex_hull()[0]

        # Test with synthetic data
        processor.mesh = mesh
        processor.preprocess_mesh()
        processor.extract_occlusal_surface(height_threshold=0.1)
        arch_poly, coeffs = processor.fit_arch_curve_polynomial(degree=2)
        teeth, gaps = processor.detect_teeth_and_gaps()
        processor.visualize_results(show_gaps=True, numbering_system='palmer')

    except Exception as e:
        print(f"Unexpected error: {e}")
        print("Please ensure you have all required packages installed:")
        print("pip install open3d scipy scikit-learn matplotlib numpy")