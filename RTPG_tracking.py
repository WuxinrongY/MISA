import cv2    
import numpy as np
from collections import defaultdict
import glob
import os
import logging
try:
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: sklearn not available, using simple spatial grouping for tracking boxes")


def calculate_affine_transform_from_boxes(prev_boxes, curr_boxes, prev_ids, curr_ids):
    """
    Calculate affine transform matrix based on motion of tracking boxes
    
    Args:
        prev_boxes: List of tracking boxes in previous frame [(x1,y1,x2,y2), ...]
        curr_boxes: List of tracking boxes in current frame [(x1,y1,x2,y2), ...]
        prev_ids: List of tracker IDs in previous frame
        curr_ids: List of tracker IDs in current frame
    
    Returns:
        affine_matrices: Dictionary of affine transform matrices for each tracking target {tracker_id: matrix}
        global_affine: Global affine transform matrix
    """
    affine_matrices = {}
    matched_pairs = []
    
    # Match boxes with same ID in previous and current frames
    for i, curr_id in enumerate(curr_ids):
        if curr_id in prev_ids:
            prev_idx = prev_ids.index(curr_id)
            prev_box = prev_boxes[prev_idx]
            curr_box = curr_boxes[i]
            
            # Calculate box center
            prev_center = np.array([
                (prev_box[0] + prev_box[2]) / 2,
                (prev_box[1] + prev_box[3]) / 2
            ])
            curr_center = np.array([
                (curr_box[0] + curr_box[2]) / 2,
                (curr_box[1] + curr_box[3]) / 2
            ])
            
            # Calculate box size change
            prev_size = np.array([prev_box[2] - prev_box[0], prev_box[3] - prev_box[1]])
            curr_size = np.array([curr_box[2] - curr_box[0], curr_box[3] - curr_box[1]])
            
            # Avoid division by zero
            scale_x = curr_size[0] / prev_size[0] if prev_size[0] > 0 else 1.0
            scale_y = curr_size[1] / prev_size[1] if prev_size[1] > 0 else 1.0
            
            # Calculate translation
            translation = curr_center - prev_center * np.array([scale_x, scale_y])
            
            # Build affine transform matrix (2x3)
            affine_matrix = np.array([
                [scale_x, 0, translation[0]],
                [0, scale_y, translation[1]]
            ], dtype=np.float32)
            
            affine_matrices[curr_id] = affine_matrix
            matched_pairs.append((prev_center, curr_center))
    
    # Calculate global affine transform matrix
    global_affine = None
    if len(matched_pairs) >= 2:
        # Use all matched point pairs to calculate global affine transform
        src_points = np.array([pair[0] for pair in matched_pairs], dtype=np.float32)
        dst_points = np.array([pair[1] for pair in matched_pairs], dtype=np.float32)
        
        if len(src_points) >= 3:
            global_affine = cv2.getAffineTransform(src_points[:3], dst_points[:3])
        elif len(src_points) == 2:
            # If only two points, calculate simple translation and scaling
            center_displacement = np.mean(dst_points - src_points, axis=0)
            global_affine = np.array([
                [1.0, 0, center_displacement[0]],
                [0, 1.0, center_displacement[1]]
            ], dtype=np.float32)
    
    return affine_matrices, global_affine


def predict_next_position(current_box, affine_matrix):
    """
    Predict next frame position using affine transform matrix
    
    Args:
        current_box: Current box (x1, y1, x2, y2)
        affine_matrix: Affine transform matrix (2x3)
    
    Returns:
        predicted_box: Predicted box position (x1, y1, x2, y2)
    """
    if affine_matrix is None:
        return current_box
    
    x1, y1, x2, y2 = current_box
    
    # Get four corners of the box
    corners = np.array([
        [x1, y1, 1],
        [x2, y1, 1],
        [x2, y2, 1],
        [x1, y2, 1]
    ], dtype=np.float32).T
    
    # Apply affine transform
    transformed_corners = affine_matrix @ corners
    
    # Calculate transformed bounding box
    min_x = np.min(transformed_corners[0, :])
    max_x = np.max(transformed_corners[0, :])
    min_y = np.min(transformed_corners[1, :])
    max_y = np.max(transformed_corners[1, :])
    
    return (int(min_x), int(min_y), int(max_x), int(max_y))


def analyze_motion_pattern(trajectory, window_size=5):
    """
    Analyze motion pattern and calculate motion parameters
    
    Args:
        trajectory: List of trajectory points [(x1,y1), (x2,y2), ...]
        window_size: Analysis window size
    
    Returns:
        motion_info: Motion information dictionary
    """
    if len(trajectory) < 2:
        return {
            'velocity': (0, 0),
            'acceleration': (0, 0),
            'direction': 0,
            'speed': 0,
            'motion_type': 'static'
        }
    
    trajectory = np.array(trajectory)
    
    # Calculate velocity (average of recent frames)
    recent_points = trajectory[-min(window_size, len(trajectory)):]
    if len(recent_points) >= 2:
        velocities = np.diff(recent_points, axis=0)
        avg_velocity = np.mean(velocities, axis=0)
    else:
        avg_velocity = np.array([0, 0])
    
    # Calculate acceleration
    if len(recent_points) >= 3:
        accelerations = np.diff(velocities, axis=0)
        avg_acceleration = np.mean(accelerations, axis=0)
    else:
        avg_acceleration = np.array([0, 0])
    
    # Calculate motion direction and speed
    speed = np.linalg.norm(avg_velocity)
    direction = np.arctan2(avg_velocity[1], avg_velocity[0]) * 180 / np.pi
    
    # Determine motion type
    if speed < 1.0:
        motion_type = 'static'
    elif np.linalg.norm(avg_acceleration) < 0.5:
        motion_type = 'uniform'
    else:
        motion_type = 'accelerated'
    
    return {
        'velocity': tuple(avg_velocity),
        'acceleration': tuple(avg_acceleration),
        'direction': direction,
        'speed': speed,
        'motion_type': motion_type
    }


def fuse_affine_matrices(affine_matrices, fusion_method='weighted_average', confidences=None):
    """
    Fuse multiple affine transform matrices into a global matrix
    
    Args:
        affine_matrices: Dictionary of affine transform matrices {tracker_id: matrix}
        fusion_method: Fusion method ('simple_average', 'weighted_average', 'robust_median', 'decompose_fusion')
        confidences: Confidence dictionary {tracker_id: confidence}, used for weighted average
    
    Returns:
        fused_matrix: Fused global affine transform matrix (2x3)
        fusion_info: Fusion information dictionary
    """
    if not affine_matrices:
        return None, {'method': fusion_method, 'num_matrices': 0}
    
    matrices = list(affine_matrices.values())
    tracker_ids = list(affine_matrices.keys())
    
    if len(matrices) == 1:
        return matrices[0], {'method': fusion_method, 'num_matrices': 1}
    
    fusion_info = {
        'method': fusion_method,
        'num_matrices': len(matrices),
        'tracker_ids': tracker_ids
    }
    
    if fusion_method == 'simple_average':
        # Simple average fusion
        fused_matrix = np.mean(matrices, axis=0).astype(np.float32)
        
    elif fusion_method == 'weighted_average':
        # Weighted average fusion
        if confidences is None:
            # If no confidence, use simple average
            fused_matrix = np.mean(matrices, axis=0).astype(np.float32)
        else:
            weights = np.array([confidences.get(tid, 1.0) for tid in tracker_ids])
            weights = weights / np.sum(weights)  # Normalize weights
            
            fused_matrix = np.zeros_like(matrices[0])
            for i, matrix in enumerate(matrices):
                fused_matrix += weights[i] * matrix
            fused_matrix = fused_matrix.astype(np.float32)
            
            fusion_info['weights'] = weights.tolist()
    
    elif fusion_method == 'robust_median':
        # Robust median fusion
        fused_matrix = np.median(matrices, axis=0).astype(np.float32)
        
    elif fusion_method == 'decompose_fusion':
        # Decomposition fusion: process translation, rotation, scaling separately
        translations = []
        scales_x = []
        scales_y = []
        rotations = []
        
        for matrix in matrices:
            # Extract translation
            tx, ty = matrix[0, 2], matrix[1, 2]
            translations.append((tx, ty))
            
            # Extract scaling and rotation
            a, b = matrix[0, 0], matrix[0, 1]
            c, d = matrix[1, 0], matrix[1, 1]
            
            # Calculate scaling
            scale_x = np.sqrt(a*a + c*c)
            scale_y = np.sqrt(b*b + d*d)
            scales_x.append(scale_x)
            scales_y.append(scale_y)
            
            # Calculate rotation angle
            rotation = np.arctan2(c, a)
            rotations.append(rotation)
        
        # Fuse components
        avg_translation = np.mean(translations, axis=0)
        avg_scale_x = np.mean(scales_x)
        avg_scale_y = np.mean(scales_y)
        avg_rotation = np.mean(rotations)
        
        # Reconstruct affine transform matrix
        cos_r = np.cos(avg_rotation)
        sin_r = np.sin(avg_rotation)
        
        fused_matrix = np.array([
            [avg_scale_x * cos_r, -avg_scale_y * sin_r, avg_translation[0]],
            [avg_scale_x * sin_r, avg_scale_y * cos_r, avg_translation[1]]
        ], dtype=np.float32)
        
        fusion_info.update({
            'avg_translation': avg_translation.tolist(),
            'avg_scale': [avg_scale_x, avg_scale_y],
            'avg_rotation': float(avg_rotation)
        })
    
    else:
        raise ValueError(f"Unknown fusion method: {fusion_method}")
    
    return fused_matrix, fusion_info


def calculate_matrix_confidence(prev_box, curr_box, trajectory=None, template_confidence=None):
    """
    Calculate confidence of affine transform matrix
    
    Args:
        prev_box: Box in previous frame (x1, y1, x2, y2)
        curr_box: Box in current frame (x1, y1, x2, y2)
        trajectory: Trajectory history
        template_confidence: Template matching confidence
    
    Returns:
        confidence: Confidence value [0, 1]
    """
    confidence = 1.0
    
    # Confidence based on box size change
    prev_w, prev_h = prev_box[2] - prev_box[0], prev_box[3] - prev_box[1]
    curr_w, curr_h = curr_box[2] - curr_box[0], curr_box[3] - curr_box[1]
    
    size_change_x = abs(curr_w - prev_w) / max(prev_w, 1)
    size_change_y = abs(curr_h - prev_h) / max(prev_h, 1)
    
    # excessive size change will reduce confidence
    size_confidence = max(0, 1 - max(size_change_x, size_change_y))
    confidence *= size_confidence
    
    # Confidence based on motion consistency
    if trajectory and len(trajectory) >= 3:
        recent_velocities = []
        for i in range(1, min(4, len(trajectory))):
            vel = np.array(trajectory[-i]) - np.array(trajectory[-i-1])
            recent_velocities.append(vel)
        
        if len(recent_velocities) >= 2:
            vel_std = np.std(recent_velocities, axis=0)
            motion_consistency = max(0, 1 - np.mean(vel_std) / 10.0)
            confidence *= motion_consistency
    
    # Confidence based on template matching
    if template_confidence is not None:
        confidence *= template_confidence
    
    return max(0.1, min(1.0, confidence))  # Limit to range [0.1, 1.0]


def adaptive_fusion_strategy(affine_matrices, confidences, scene_motion_level='medium', motion_patterns=None):
    """
    Adaptively select fusion strategy, only considering moving targets
    
    Args:
        affine_matrices: Dictionary of affine transform matrices
        confidences: Confidence dictionary
        scene_motion_level: Scene motion level ('low', 'medium', 'high')
    
    Returns:
        best_matrix: Best fused matrix
        strategy_info: Strategy information
    """
    num_matrices = len(affine_matrices)
    
    if num_matrices <= 1:
        if num_matrices == 1:
            return list(affine_matrices.values())[0], {'strategy': 'single_matrix'}
        else:
            return None, {'strategy': 'no_matrices'}
    
    # Filter out matrices of moving targets
    moving_matrices = {}
    moving_confidences = {}
    
    for tracker_id, matrix in affine_matrices.items():
        # Check if it is a moving target (by checking translation or matrix change degree)
        translation_magnitude = np.sqrt(matrix[0, 2]**2 + matrix[1, 2]**2)
        scaling_change = abs(1.0 - (matrix[0, 0] + matrix[1, 1])/2.0)
        
        # If translation is greater than threshold or scaling change is large, consider it as a moving target
        if translation_magnitude > 2.0 or scaling_change > 0.05:
            moving_matrices[tracker_id] = matrix
            if tracker_id in confidences:
                moving_confidences[tracker_id] = confidences[tracker_id]
    
    # If no moving targets are detected, fallback to using all targets
    if not moving_matrices:
        moving_matrices = affine_matrices
        moving_confidences = confidences
        strategy_info = {'strategy': 'fallback_all_objects', 'reason': 'no_moving_objects_detected'}
    else:
        strategy_info = {'strategy': 'moving_objects_only', 'moving_count': len(moving_matrices)}
    
    strategy_info.update({
        'total_matrices': num_matrices,
        'used_matrices': len(moving_matrices),
        'scene_motion': scene_motion_level
    })

    pattern_ids = [tid for tid in moving_matrices if motion_patterns and tid in motion_patterns]
    if len(pattern_ids) >= 2:
        speeds = np.array([motion_patterns[tid].get('speed', 0.0) for tid in pattern_ids], dtype=float)
        motion_types = [motion_patterns[tid].get('motion_type', 'unknown') for tid in pattern_ids]
        speed_variance = float(np.var(speeds))
        unique_types = set(motion_types)

        if speed_variance < 1.0 and len(unique_types) == 1:
            method = 'simple_average'
            strategy_info['reason'] = f'uniform_motion (speed_var={speed_variance:.2f}, types={unique_types})'
        elif 'accelerated' in unique_types and 'uniform' in unique_types:
            method = 'decompose_fusion'
            strategy_info['reason'] = f'mixed_motion_types ({unique_types})'
        elif scene_motion_level == 'high' or speed_variance > 10.0:
            method = 'robust_median'
            strategy_info['reason'] = f'high_motion_variance (speed_var={speed_variance:.1f})'
        else:
            method = 'weighted_average'
            strategy_info['reason'] = f'speed_weighted (speed_var={speed_variance:.1f})'
            # Only use matrices that have matching motion measurements. This keeps
            # tracker IDs and weights aligned when a tracker has no trajectory yet.
            moving_matrices = {tid: moving_matrices[tid] for tid in pattern_ids}
            weight_sum = float(np.sum(speeds))
            weights = np.full(len(speeds), 1.0 / len(speeds)) if weight_sum <= 0 else speeds / weight_sum
            moving_confidences = {tid: float(weight) for tid, weight in zip(pattern_ids, weights)}
            strategy_info['speed_weights'] = moving_confidences.copy()
            strategy_info['used_matrices'] = len(moving_matrices)
    else:
        conf_values = list(moving_confidences.values()) if moving_confidences else [1.0]
        avg_confidence = float(np.mean(conf_values))
        conf_variance = float(np.var(conf_values))
        strategy_info['avg_confidence'] = avg_confidence
        strategy_info['conf_variance'] = conf_variance

        if conf_variance < 0.01:
            method = 'simple_average' if avg_confidence > 0.8 else 'robust_median'
        elif max(conf_values) - min(conf_values) > 0.3:
            method = 'weighted_average'
        else:
            if scene_motion_level == 'high':
                method = 'robust_median'
            else:
                method = 'decompose_fusion'
        strategy_info['reason'] = 'confidence_based_fallback'

    logging.info(f"Adaptive fusion strategy: total_matrices={num_matrices}, moving_matrices={len(moving_matrices)}")
    logging.info(f"strategy_info: {strategy_info}")
    
    strategy_info['selected_method'] = method
    
    # Perform fusion - only use matrices of moving targets
    fused_matrix, fusion_info = fuse_affine_matrices(
        moving_matrices, method, moving_confidences
    )
    
    strategy_info.update(fusion_info)
    return fused_matrix, strategy_info


def visualize_fusion_masks(frame1, frame2, affine_matrices, confidences, motion_patterns=None):
    """
    Generate masks for each fusion scheme for easy comparison
    
    Args:
        frame1: Previous frame image
        frame2: Current frame image
        affine_matrices: Dictionary of affine transform matrices
        confidences: Confidence dictionary
        motion_patterns: Motion pattern dictionary
    
    Returns:
        fusion_masks: Dictionary of masks for different fusion schemes
    """
    height, width = frame2.shape[:2]
    fusion_masks = {}
    
    # Filter moving targets
    moving_matrices = {}
    moving_confidences = {}
    
    if motion_patterns:
        for tracker_id, matrix in affine_matrices.items():
            if tracker_id in motion_patterns and motion_patterns[tracker_id]['motion_type'] != "static":
                moving_matrices[tracker_id] = matrix
                if tracker_id in confidences:
                    moving_confidences[tracker_id] = confidences[tracker_id]
    else:
        # If no motion pattern information, use previous threshold method
        for tracker_id, matrix in affine_matrices.items():
            translation_magnitude = np.sqrt(matrix[0, 2]**2 + matrix[1, 2]**2)
            scaling_change = abs(1.0 - (matrix[0, 0] + matrix[1, 1])/2.0)
            
            if translation_magnitude > 2.0 or scaling_change > 0.05:
                moving_matrices[tracker_id] = matrix
                if tracker_id in confidences:
                    moving_confidences[tracker_id] = confidences[tracker_id]
    
    # If no moving targets, use all targets
    if not moving_matrices:
        moving_matrices = affine_matrices
        moving_confidences = confidences
    
    if len(moving_matrices) == 0:
        return fusion_masks
    
    # Generate mask for each fusion scheme
    fusion_methods = ['simple_average', 'weighted_average', 'robust_median', 'decompose_fusion']
    
    for method in fusion_methods:
        try:
            # Fuse matrices
            fused_matrix, fusion_info = fuse_affine_matrices(
                moving_matrices, method, moving_confidences
            )
            
            if fused_matrix is not None:
                # Expand 2x3 matrix to 3x3
                if fused_matrix.shape == (2, 3):
                    homography_matrix = np.vstack([fused_matrix, [0, 0, 1]])
                else:
                    homography_matrix = fused_matrix
                
                # Invert matrix
                homography_matrix = np.linalg.inv(homography_matrix)
                
                # Calculate compensated image
                compensated = cv2.warpPerspective(frame1, homography_matrix, (width, height), 
                                                flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
                
                # Calculate mask
                vertex = np.array([[0, 0], [width, 0], [width, height], [0, height]], 
                                dtype=np.float32).reshape(-1, 1, 2)
                homo_inv = np.linalg.inv(homography_matrix)
                vertex_trans = cv2.perspectiveTransform(vertex, homo_inv)
                vertex_transformed = np.array(vertex_trans, dtype=np.int32).reshape(1, 4, 2)
                im = np.zeros(frame1.shape[:2], dtype='uint8')
                cv2.polylines(im, vertex_transformed, 1, 255)
                cv2.fillPoly(im, vertex_transformed, 255)
                mask = 255 - im
                
                # Calculate frame difference
                if len(frame1.shape) == 3:
                    gray_frame1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
                    gray_frame2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
                    gray_compensated = cv2.cvtColor(compensated, cv2.COLOR_BGR2GRAY)
                else:
                    gray_frame2 = frame2
                    gray_compensated = compensated
                
                frameDiff = cv2.absdiff(gray_frame2, gray_compensated)
                
                # Threshold processing
                fix_coef = np.mean(frameDiff)
                T_1 = 5 + int(fix_coef)
                _, thresh = cv2.threshold(frameDiff, T_1, 255, cv2.THRESH_BINARY)
                thresh_masked = thresh - mask
                thresh_masked = cv2.medianBlur(thresh_masked, 5)
                
                # Morphological operations
                kernel1 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                open_demo = cv2.morphologyEx(thresh_masked, cv2.MORPH_OPEN, kernel1, iterations=1)
                
                kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                close_demo = cv2.morphologyEx(open_demo, cv2.MORPH_CLOSE, kernel2, iterations=3)
                
                # Store results
                fusion_masks[method] = {
                    'mask': close_demo,
                    'compensated': compensated,
                    'frame_diff': frameDiff,
                    'fusion_info': fusion_info,
                    'homography': homography_matrix
                }
                
        except Exception as e:
            print(f"Error processing fusion method {method}: {e}")
            continue
    
    return fusion_masks


def display_fusion_comparison(frame2, fusion_masks, save_path=None):
    """
    Display comparison results of different fusion schemes
    
    Args:
        frame2: Current frame image
        fusion_masks: Fusion mask dictionary
        save_path: Save path (optional)
    """
    if not fusion_masks:
        print("No fusion results to display")
        return
    
    num_methods = len(fusion_masks)
    if num_methods == 0:
        return
    
    # Create display image
    rows = 2  # Two rows: top row displays mask, bottom row displays overlay effect
    cols = min(4, num_methods)  # At most 4 columns
    
    fig_height = frame2.shape[0] * rows
    fig_width = frame2.shape[1] * cols
    
    # Create result image
    result_img = np.zeros((fig_height, fig_width, 3), dtype=np.uint8)
    
    method_names = list(fusion_masks.keys())
    
    for i, method in enumerate(method_names[:cols]):
        mask_data = fusion_masks[method]
        mask = mask_data['mask']
        
        # Top row: display pure mask
        y_start = 0
        y_end = frame2.shape[0]
        x_start = i * frame2.shape[1]
        x_end = (i + 1) * frame2.shape[1]
        
        # Convert single-channel mask to three-channel
        mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        result_img[y_start:y_end, x_start:x_end] = mask_colored
        
        # Add method name label
        cv2.putText(result_img, f'{method}', (x_start + 10, y_start + 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Bottom row: display overlay effect
        y_start = frame2.shape[0]
        y_end = fig_height
        
        # Create overlay image
        overlay = frame2.copy()
        mask_overlay = np.zeros_like(overlay)
        mask_overlay[mask > 0] = [0, 255, 0]  # Green indicates detected motion area
        overlay_result = cv2.addWeighted(overlay, 0.7, mask_overlay, 0.3, 0)
        
        result_img[y_start:y_end, x_start:x_end] = overlay_result
        
        # Add statistical information
        motion_pixels = np.sum(mask > 0)
        total_pixels = mask.shape[0] * mask.shape[1]
        motion_ratio = motion_pixels / total_pixels * 100
        
        info_text = f'Motion: {motion_ratio:.1f}%'
        cv2.putText(result_img, info_text, (x_start + 10, y_start + 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add fusion information
        fusion_info = mask_data.get('fusion_info', {})
        if 'num_matrices' in fusion_info:
            matrices_text = f'Matrices: {fusion_info["num_matrices"]}'
            cv2.putText(result_img, matrices_text, (x_start + 10, y_start + 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Add overall title
    cv2.putText(result_img, 'Fusion Methods Comparison (Top: Masks, Bottom: Overlays)', 
               (10, fig_height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    
    # Display results
    cv2.imshow('Fusion Comparison', result_img)
    
    # Save results
    if save_path:
        cv2.imwrite(save_path, result_img)
        print(f"Fusion comparison result saved to: {save_path}")
    
    return result_img


def generate_tracking_boxes(points, frame_shape, min_box_size=50, max_boxes=5, n_clusters=None):
    """
    Generate tracking boxes based on key points
    
    Args:
        points: Key point coordinate array [(x1,y1), (x2,y2), ...]
        frame_shape: Image shape (height, width)
        min_box_size: Minimum box size
        max_boxes: Maximum number of boxes
    
    Returns:
        boxes: List of tracking boxes [(x1,y1,x2,y2), ...]
    """
    if len(points) == 0:
        return []
    
    points = np.array(points)
    height, width = frame_shape[:2]
    
    # Determine box generation strategy based on number of points
    if len(points) <= 3:
        # Few points, generate a box containing all points
        x_min = max(0, int(np.min(points[:, 0]) - min_box_size//2))
        y_min = max(0, int(np.min(points[:, 1]) - min_box_size//2))
        x_max = min(width, int(np.max(points[:, 0]) + min_box_size//2))
        y_max = min(height, int(np.max(points[:, 1]) + min_box_size//2))
        
        # Ensure minimum box size
        if x_max - x_min < min_box_size:
            center_x = (x_min + x_max) // 2
            x_min = max(0, center_x - min_box_size//2)
            x_max = min(width, center_x + min_box_size//2)
        
        if y_max - y_min < min_box_size:
            center_y = (y_min + y_max) // 2
            y_min = max(0, center_y - min_box_size//2)
            y_max = min(height, center_y + min_box_size//2)
            
        return [(x_min, y_min, x_max, y_max)]
    
    else:
        # Many points, use clustering or spatial grouping to generate multiple boxes
        if SKLEARN_AVAILABLE:
            # Use K-means clustering
            if n_clusters is None:
                cluster_count = min(max_boxes, len(points) // 2)
            else:
                cluster_count = max(1, min(int(n_clusters), len(points)))
            kmeans = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(points)
            
            boxes = []
            for cluster_id in range(cluster_count):
                cluster_points = points[cluster_labels == cluster_id]
                if len(cluster_points) > 0:
                    box = _create_box_from_points(cluster_points, width, height, min_box_size)
                    if box:
                        boxes.append(box)
        else:
            # Use simple spatial grouping
            boxes = _simple_spatial_grouping(points, width, height, min_box_size, max_boxes)
        
        return boxes


def _create_box_from_points(points, width, height, min_box_size):
    """Create bounding box from point cloud"""
    x_min = max(0, int(np.min(points[:, 0]) - min_box_size//4))
    y_min = max(0, int(np.min(points[:, 1]) - min_box_size//4))
    x_max = min(width, int(np.max(points[:, 0]) + min_box_size//4))
    y_max = min(height, int(np.max(points[:, 1]) + min_box_size//4))
    
    # Ensure minimum box size
    if x_max - x_min < min_box_size:
        center_x = (x_min + x_max) // 2
        x_min = max(0, center_x - min_box_size//2)
        x_max = min(width, center_x + min_box_size//2)
    
    if y_max - y_min < min_box_size:
        center_y = (y_min + y_max) // 2
        y_min = max(0, center_y - min_box_size//2)
        y_max = min(height, center_y + min_box_size//2)
    
    return (x_min, y_min, x_max, y_max)


def _simple_spatial_grouping(points, width, height, min_box_size, max_boxes):
    """Simple spatial grouping algorithm (when sklearn is not available)"""
    boxes = []
    remaining_points = points.copy()
    
    while len(remaining_points) > 0 and len(boxes) < max_boxes:
        # Select first point as seed
        seed_point = remaining_points[0]
        group_points = [seed_point]
        
        # Find all points within threshold distance from seed point
        threshold = min_box_size * 1.5
        mask = np.sqrt(np.sum((remaining_points - seed_point)**2, axis=1)) < threshold
        group_points = remaining_points[mask]
        
        # Remove grouped points from remaining points
        remaining_points = remaining_points[~mask]
        
        # Create bounding box for this group
        if len(group_points) > 0:
            box = _create_box_from_points(group_points, width, height, min_box_size)
            if box:
                boxes.append(box)
    
    return boxes


def draw_tracking_boxes(frame, boxes, color=(0, 255, 255), thickness=2):
    """
    Draw tracking boxes on image
    
    Args:
        frame: Input image
        boxes: List of tracking boxes [(x1,y1,x2,y2), ...]
        color: Box color
        thickness: Line thickness
    
    Returns:
        frame_with_boxes: Image with defined boxes
    """
    frame_with_boxes = frame.copy()
    
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        # Draw rectangle box
        cv2.rectangle(frame_with_boxes, (x1, y1), (x2, y2), color, thickness)
        
        # Add box label
        cv2.putText(frame_with_boxes, f'Track_{i+1}', (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness)
    
    return frame_with_boxes


class SimpleTracker:
    """Simple tracker based on template matching"""
    
    def __init__(self, frame, bbox, tracker_id):
        self.tracker_id = tracker_id
        self.bbox = bbox  # (x, y, w, h)
        x, y, w, h = bbox
        
        # Ensure frame is single-channel grayscale image
        if len(frame.shape) == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Extract template
        self.template = frame[y:y+h, x:x+w].copy().astype(np.uint8)
        self.template_size = (w, h)
        
        # Tracking state
        self.is_active = True
        self.confidence = 1.0
        self.miss_count = 0
        
    def update(self, frame):
        """Update tracker"""
        if not self.is_active:
            return False, self.bbox
        
        x, y, w, h = self.bbox
        
        # Define search area (slightly larger than template)
        search_scale = 2.0
        search_w = int(w * search_scale)
        search_h = int(h * search_scale)
        
        # Calculate top-left corner of search area
        search_x = max(0, x - (search_w - w) // 2)
        search_y = max(0, y - (search_h - h) // 2)
        
        # Ensure search area is within image bounds
        frame_h, frame_w = frame.shape[:2]
        search_x = min(search_x, frame_w - search_w)
        search_y = min(search_y, frame_h - search_h)
        search_w = min(search_w, frame_w - search_x)
        search_h = min(search_h, frame_h - search_y)
        
        if search_w <= 0 or search_h <= 0:
            self.is_active = False
            return False, self.bbox
        
        # Extract search area
        search_region = frame[search_y:search_y+search_h, search_x:search_x+search_w]
        
        # Ensure both search area and template are uint8 type
        search_region = search_region.astype(np.uint8)
        
        # Template matching
        if (self.template.shape[0] > 0 and self.template.shape[1] > 0 and 
            search_region.shape[0] >= self.template.shape[0] and 
            search_region.shape[1] >= self.template.shape[1]):
            
            result = cv2.matchTemplate(search_region, self.template, cv2.TM_CCOEFF_NORMED)
            
            # Find best match position
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
            
            self.confidence = max_val
            
            # If match similarity is high enough, update position
            if max_val > 0.3:  # Threshold can be adjusted
                # Calculate position in original image
                new_x = search_x + max_loc[0]
                new_y = search_y + max_loc[1]
                
                self.bbox = (new_x, new_y, w, h)
                self.miss_count = 0
                
                # Update template (update slowly to avoid template drift)
                new_template = frame[new_y:new_y+h, new_x:new_x+w].astype(np.uint8)
                if new_template.shape == self.template.shape:
                    alpha = 0.1  # Update weight
                    self.template = ((1 - alpha) * self.template + alpha * new_template).astype(np.uint8)
                
                return True, self.bbox
            else:
                self.miss_count += 1
                
        # If no match found for consecutive frames, mark as inactive
        if self.miss_count > 10:
            self.is_active = False
            
        return self.is_active, self.bbox


class MultiTracker:
    """Multi-object simple tracker"""
    
    def __init__(self, max_disappeared=30):
        self.trackers = []  # Store trackers
        self.trajectories = defaultdict(list)  # Store trajectories
        self.next_id = 0
        self.max_disappeared = max_disappeared
        
        # Affine transform related
        self.prev_boxes = []
        self.prev_ids = []
        self.affine_matrices = {}  # Affine transform matrix for each target
        self.global_affine = None  # Global affine transform matrix
        self.motion_patterns = defaultdict(dict)  # Motion pattern analysis results
        self.matrix_confidences = {}  # Matrix confidence
        self.fusion_history = []  # Fusion history
        
    def initialize_trackers(self, frame, boxes):
        """Initialize multiple trackers"""
        self.trackers.clear()
        self.trajectories.clear()
        self.next_id = 0
        
        # Reset affine transform related data
        self.prev_boxes = []
        self.prev_ids = []
        self.affine_matrices = {}
        self.global_affine = None
        self.motion_patterns = defaultdict(dict)
        self.matrix_confidences = {}
        self.fusion_history = []
        
        # Convert to grayscale image for tracking
        if len(frame.shape) == 3:
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray_frame = frame
        
        for box in boxes:
            x1, y1, x2, y2 = box
            
            # Convert to (x, y, w, h) format
            bbox = (x1, y1, x2 - x1, y2 - y1)
            
            # Create simple tracker
            tracker = SimpleTracker(gray_frame, bbox, self.next_id)
            self.trackers.append(tracker)
            
            # Record initial trajectory point
            center_x = x1 + (x2 - x1) // 2
            center_y = y1 + (y2 - y1) // 2
            self.trajectories[self.next_id].append((center_x, center_y))
            
            # Record initial box info
            self.prev_boxes.append(box)
            self.prev_ids.append(self.next_id)
            
            self.next_id += 1
        logging.info(f"Initialized {len(self.trackers)} trackers.")
        
    def update(self, frame):
        """Update all trackers"""
        # Convert to grayscale image for tracking
        if len(frame.shape) == 3:
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray_frame = frame
        
        updated_boxes = []
        valid_tracker_ids = []
        
        active_trackers = []
        
        for tracker in self.trackers:
            success, bbox = tracker.update(gray_frame)
            
            if success and tracker.is_active:
                x, y, w, h = bbox
                x1, y1, x2, y2 = x, y, x + w, y + h
                
                # Check boundaries
                height, width = frame.shape[:2]
                x1 = max(0, min(x1, width))
                y1 = max(0, min(y1, height))
                x2 = max(0, min(x2, width))
                y2 = max(0, min(y2, height))
                
                # Check box validity
                if x2 > x1 and y2 > y1:
                    updated_boxes.append((x1, y1, x2, y2))
                    valid_tracker_ids.append(tracker.tracker_id)
                    
                    # Update trajectory
                    center_x = x1 + (x2 - x1) // 2
                    center_y = y1 + (y2 - y1) // 2
                    self.trajectories[tracker.tracker_id].append((center_x, center_y))
                    
                    # Limit trajectory length
                    if len(self.trajectories[tracker.tracker_id]) > 50:
                        self.trajectories[tracker.tracker_id] = self.trajectories[tracker.tracker_id][-50:]
                    
                    active_trackers.append(tracker)
        
        # Calculate affine transform matrix
        if len(self.prev_boxes) > 0 and len(updated_boxes) > 0:
            self.affine_matrices, _ = calculate_affine_transform_from_boxes(
                self.prev_boxes, updated_boxes, self.prev_ids, valid_tracker_ids
            )
            
            # Calculate confidence for each matrix
            self.matrix_confidences = {}
            for i, tracker_id in enumerate(valid_tracker_ids):
                if tracker_id in self.prev_ids:
                    prev_idx = self.prev_ids.index(tracker_id)
                    prev_box = self.prev_boxes[prev_idx]
                    curr_box = updated_boxes[i]
                    
                    # Get tracker confidence
                    tracker_confidence = None
                    for tracker in active_trackers:
                        if tracker.tracker_id == tracker_id:
                            tracker_confidence = tracker.confidence
                            break
                    
                    # Calculate matrix confidence
                    confidence = calculate_matrix_confidence(
                        prev_box, curr_box, 
                        self.trajectories.get(tracker_id),
                        tracker_confidence
                    )
                    self.matrix_confidences[tracker_id] = confidence
            
            # Motion information must be available before adaptive fusion.
            for tracker_id in valid_tracker_ids:
                if tracker_id in self.trajectories:
                    self.motion_patterns[tracker_id] = analyze_motion_pattern(self.trajectories[tracker_id])

            if len(self.affine_matrices) > 1:
                self.global_affine, fusion_info = adaptive_fusion_strategy(
                    self.affine_matrices, self.matrix_confidences,
                    motion_patterns=self.motion_patterns
                )
                self.fusion_history.append(fusion_info)
                
                # Limit history length
                if len(self.fusion_history) > 10:
                    self.fusion_history = self.fusion_history[-10:]
            elif len(self.affine_matrices) == 1:
                self.global_affine = list(self.affine_matrices.values())[0]
            
        # Update tracker list, keep only active trackers
        self.trackers = active_trackers
        
        # Save current frame info for next frame affine transform calculation
        self.prev_boxes = updated_boxes.copy()
        self.prev_ids = valid_tracker_ids.copy()
        
        return updated_boxes, valid_tracker_ids
    
    def get_trajectories(self):
        """Get all trajectories"""
        return dict(self.trajectories)
    
    def get_affine_matrices(self):
        """Get affine transform matrices"""
        return self.affine_matrices.copy()
    
    def get_global_affine(self):
        """Get global affine transform matrix"""
        return self.global_affine
    
    def get_motion_patterns(self):
        """Get motion pattern analysis results"""
        return dict(self.motion_patterns)
    
    def predict_next_positions(self):
        """Predict next frame position for all targets"""
        predictions = {}
        for tracker in self.trackers:
            tracker_id = tracker.tracker_id
            if tracker_id in self.affine_matrices:
                current_box = (tracker.bbox[0], tracker.bbox[1], 
                             tracker.bbox[0] + tracker.bbox[2], 
                             tracker.bbox[1] + tracker.bbox[3])
                predicted_box = predict_next_position(current_box, self.affine_matrices[tracker_id])
                predictions[tracker_id] = predicted_box
        return predictions
    
    def get_matrix_confidences(self):
        """Get matrix confidences"""
        return self.matrix_confidences.copy()
    
    def get_fusion_history(self):
        """Get fusion history"""
        return self.fusion_history.copy()


def draw_tracking_boxes_with_trajectories(frame, boxes, tracker_ids, trajectories, 
                                         motion_patterns=None, predictions=None, 
                                         color=(0, 255, 255), thickness=2):
    """
    Draw tracking boxes, trajectories, motion info, and predicted positions on the image
    
    Args:
        frame: Input image
        boxes: List of tracking boxes [(x1,y1,x2,y2), ...]
        tracker_ids: List of tracker IDs
        trajectories: Dictionary of trajectories {tracker_id: [(x1,y1), (x2,y2), ...]}
        motion_patterns: Dictionary of motion patterns {tracker_id: motion_info}
        predictions: Dictionary of predicted positions {tracker_id: (x1,y1,x2,y2)}
        color: Box color
        thickness: Line thickness
    
    Returns:
        frame_with_boxes: Image with drawn boxes and trajectories
    """
    frame_with_boxes = frame.copy()
    
    # Define color list to distinguish different trackers
    colors = [
        (0, 255, 255),   # Yellow
        (255, 0, 255),   # Magenta  
        (255, 255, 0),   # Cyan
        (0, 255, 0),     # Green
        (255, 0, 0),     # Blue
        (0, 0, 255),     # Red
        (128, 255, 255), # Light Yellow
        (255, 128, 255), # Light Magenta
    ]
    
    # Draw trajectories
    for tracker_id, trajectory in trajectories.items():
        if len(trajectory) > 1:
            track_color = colors[tracker_id % len(colors)]
            
            # Draw trajectory lines
            for i in range(1, len(trajectory)):
                pt1 = tuple(map(int, trajectory[i-1]))
                pt2 = tuple(map(int, trajectory[i]))
                cv2.line(frame_with_boxes, pt1, pt2, track_color, 2)
            
            # Draw small dots on trajectory points
            for point in trajectory[-10:]:  # Show only the last 10 points
                cv2.circle(frame_with_boxes, tuple(map(int, point)), 3, track_color, -1)
    
    # Draw predicted positions
    if predictions:
        for tracker_id, pred_box in predictions.items():
            if tracker_id in [id for id in tracker_ids]:
                track_color = colors[tracker_id % len(colors)]
                x1, y1, x2, y2 = pred_box
                
                # Draw predicted box (dashed effect)
                cv2.rectangle(frame_with_boxes, (x1, y1), (x2, y2), track_color, 1)
                cv2.putText(frame_with_boxes, 'PRED', (x1, y1-25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, track_color, 1)
    
    # Draw current tracking boxes
    for i, ((x1, y1, x2, y2), tracker_id) in enumerate(zip(boxes, tracker_ids)):
        track_color = colors[tracker_id % len(colors)]
        
        # Draw rectangle box
        cv2.rectangle(frame_with_boxes, (x1, y1), (x2, y2), track_color, thickness)
        
        # Add box label
        label = f'Track_{tracker_id}'
        
        # Add motion information
        if motion_patterns and tracker_id in motion_patterns:
            pattern = motion_patterns[tracker_id]
            speed = pattern.get('speed', 0)
            motion_type = pattern.get('motion_type', 'unknown')
            label += f' ({motion_type}, {speed:.1f}px/f)'
        
        cv2.putText(frame_with_boxes, label, (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, track_color, thickness)
        
        # Draw a dot at the box center
        center_x = x1 + (x2 - x1) // 2
        center_y = y1 + (y2 - y1) // 2
        cv2.circle(frame_with_boxes, (center_x, center_y), 5, track_color, -1)
        
        # Draw velocity vector
        if motion_patterns and tracker_id in motion_patterns:
            pattern = motion_patterns[tracker_id]
            velocity = pattern.get('velocity', (0, 0))
            if abs(velocity[0]) > 0.5 or abs(velocity[1]) > 0.5:
                # Scale velocity vector for visualization
                scale = 5
                end_x = int(center_x + velocity[0] * scale)
                end_y = int(center_y + velocity[1] * scale)
                cv2.arrowedLine(frame_with_boxes, (center_x, center_y), 
                               (end_x, end_y), track_color, 2, tipLength=0.3)
    
    return frame_with_boxes


def motion_compensate(frame1, frame2, n_clusters=None):
    # grid-based KLT tracking
    lk_params = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    # Create a copy for drawing
    frame_with_points = frame2.copy()

    width = frame2.shape[1]
    height = frame2.shape[0]
    gridSizeW = 32 * 3
    gridSizeH = 24 * 3
    p1 = []
    grid_numW = int(width / gridSizeW - 1)
    grid_numH = int(height / gridSizeH - 1)
    for i in range(grid_numW):
        for j in range(grid_numH):
            point = (np.float32(i * gridSizeW + gridSizeW / 2.0), np.float32(j * gridSizeH + gridSizeH / 2.0))
            p1.append(point)
    
    p1 = np.array(p1)
    pts_num = grid_numW * grid_numH
    pts_prev = p1.reshape(pts_num, 1, 2)

    pts_cur, st, err = cv2.calcOpticalFlowPyrLK(frame1, frame2, pts_prev, None, **lk_params)

    # Select good points
    good_new = pts_cur[st == 1]  # Tracking points in current frame
    good_old = pts_prev[st == 1]  # Tracking points in previous frame

    points_new = []
    points_old = []
    motion_distance = []
    # Draw tracking boxes
    for i, (new, old) in enumerate(zip(good_new, good_old)):
        a, b = new.ravel()
        c, d = old.ravel()
        # Draw feature point in current frame (good_new)
        cv2.circle(frame_with_points, (int(a), int(b)), 3, (0, 255, 0), -1)  # Green dot

        # Draw feature point in previous frame (good_old)
        cv2.circle(frame_with_points, (int(c), int(d)), 3, (0, 0, 255), -1)  # Red dot

        # Draw motion direction
        cv2.line(frame_with_points, (int(c), int(d)), (int(a), int(b)), (255, 0, 0), 2)  # Blue line

        motion_distance0 = np.sqrt((a - c) * (a - c) + (b - d) * (b - d))
        if motion_distance0 > 50:
            continue

        point_new = np.array([a, b])
        point_old = np.array([c, d])
        points_new.append(point_new)
        points_old.append(point_old)

        motion_distance.append(motion_distance0)

    # Generate tracking boxes
    tracking_boxes = generate_tracking_boxes(points_new, frame2.shape, n_clusters=n_clusters)
    frame_with_boxes = draw_tracking_boxes(frame_with_points, tracking_boxes)

    # Show drawing results (can be commented out to improve performance)
    # cv2.imshow('Good Points and Motion', frame_with_points)
    # cv2.imshow('Tracking Boxes', frame_with_boxes)
    # cv2.waitKey(0)

    motion_dist = np.array(motion_distance) if motion_distance else np.array([0])
    avg_dist = np.mean(motion_dist)

    if len(good_old) <= 3 or len(good_new) <= 3:
        homography_matrix = np.array([[0.999, 0, 0], [0, 0.999, 0], [0, 0, 1]])
    else:
        homography_matrix, status = cv2.findHomography(good_new, good_old, cv2.RANSAC, 3.0)

    logging.info(f'Number of key points: {len(points_new)}, Number of generated tracking boxes: {len(tracking_boxes)}')

    if homography_matrix is None:
        homography_matrix = np.array([[0.999, 0, 0], [0, 0.999, 0], [0, 0, 1]])

    # Calculate transformed image using transform matrix
    compensated = cv2.warpPerspective(frame1, homography_matrix, (width, height), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)

    # Calculate mask
    vertex = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32).reshape(-1, 1, 2)
    try:
        homo_inv = np.linalg.inv(homography_matrix)
    except np.linalg.LinAlgError:
        logging.error(f"Cannot calculate inverse transform matrix, using unit matrix instead, {homography_matrix}")
        homo_inv = np.eye(3)

    vertex_trans = cv2.perspectiveTransform(vertex, homo_inv)
    vertex_transformed = np.array(vertex_trans, dtype=np.int32).reshape(1, 4, 2)
    im = np.zeros(frame1.shape[:2], dtype='uint8')
    cv2.polylines(im, vertex_transformed, 1, 255)
    cv2.fillPoly(im, vertex_transformed, 255)
    mask = 255 - im
    return compensated, mask, avg_dist, tracking_boxes


def motion_Diff(frame1, frame2):
    blur_kernel = 7
    prveFrame = cv2.GaussianBlur(frame1, (blur_kernel, blur_kernel), 0)  # Gaussian blur for denoising
    prveFrame = cv2.cvtColor(prveFrame, cv2.COLOR_BGR2GRAY)  # Grayscale

    currentFame = cv2.GaussianBlur(frame2, (blur_kernel, blur_kernel), 0)
    currentFrame = cv2.cvtColor(currentFame, cv2.COLOR_BGR2GRAY)

    img_compensate, mask, avg_dist, tracking_boxes = motion_compensate(prveFrame, currentFrame)

    # Calculate difference between current frame and previous frame
    frameDiff = cv2.absdiff(currentFrame, img_compensate)

    fix_coef = np.mean(frameDiff)
    fix_coef = int(fix_coef)
    fix_dist = 0
    T_1 = 5 + fix_coef + fix_dist
    retVal, thresh = cv2.threshold(frameDiff, T_1, 255, cv2.THRESH_BINARY)
    thresh1 = thresh - mask
    thresh1 = cv2.medianBlur(thresh1, 5)
    
    # Perform opening operation on thresholded image to reduce noise
    kernel1 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    open_demo = cv2.morphologyEx(thresh1, cv2.MORPH_OPEN, kernel1, iterations=1)

    # Perform closing operation on image after opening to reduce holes and fill gaps
    kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    close_demo = cv2.morphologyEx(open_demo, cv2.MORPH_CLOSE, kernel2, iterations=3)

    return open_demo, close_demo, tracking_boxes


def main(frame1_path, frame2_path):
    # Read two frames
    frame1 = cv2.imread(str(frame1_path))
    frame2 = cv2.imread(str(frame2_path))
    if frame1 is None or frame2 is None:
        print("Error: Could not read one of the images.")
        return
        
    open_demo, close_demo, tracking_boxes = motion_Diff(frame1, frame2)
    
    # Draw tracking boxes on original image
    frame2_with_boxes = draw_tracking_boxes(frame2, tracking_boxes)
    
    print(f"Generated {len(tracking_boxes)} tracking boxes:")
    for i, (x1, y1, x2, y2) in enumerate(tracking_boxes):
        print(f"  Box {i+1}: ({x1}, {y1}) -> ({x2}, {y2}), Size: {x2-x1}x{y2-y1}")
    
    # Display results
    cv2.imshow("frame1", frame1)
    cv2.imshow("frame2_with_tracking_boxes", frame2_with_boxes)
    cv2.imshow("open_demo", open_demo)
    cv2.imshow("close_demo", close_demo)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def test_fusion_comparison(frame1_path, frame2_path):
    """Test and compare effects of different fusion schemes"""
    def compare_fusion_methods(frame1, frame2):
        """Compare effects of different fusion methods"""
        if frame1 is None or frame2 is None:
            print("Error: Could not read one of the images.")
            return
        
        # Generate initial tracking boxes
        open_demo, close_demo, initial_boxes = motion_Diff(frame1, frame2)

        if len(initial_boxes) == 0:
            print("No tracking targets detected")
            return
        
        # Initialize tracker
        multi_tracker = MultiTracker(max_disappeared=10)
        multi_tracker.initialize_trackers(frame1, initial_boxes)
        
        # Update tracker
        updated_boxes, tracker_ids = multi_tracker.update(frame2)
        
        # Calculate affine transform matrix
        affine_matrices, global_affine = calculate_affine_transform_from_boxes(
            initial_boxes, updated_boxes, list(range(len(initial_boxes))), tracker_ids
        )
        
        # Calculate confidence
        confidences = {}
        for i, tracker_id in enumerate(tracker_ids):
            if i < len(initial_boxes):
                prev_box = initial_boxes[i]
                curr_box = updated_boxes[i]
                confidence = calculate_matrix_confidence(prev_box, curr_box)
                confidences[tracker_id] = confidence
        
        # Get motion patterns
        motion_patterns = multi_tracker.get_motion_patterns()
        
        print(f"Detected affine transform matrices for {len(affine_matrices)} targets")
        print(f"Motion patterns: {motion_patterns}")
        
        # Generate masks for different fusion schemes
        fusion_masks = visualize_fusion_masks(frame1, frame2, affine_matrices, confidences, motion_patterns)
        
        if fusion_masks:
            # Display comparison results
            comparison_result = display_fusion_comparison(frame2, fusion_masks, 
                                                        save_path="fusion_comparison.jpg")
            
            # Print statistical info for each method
            print("\nFusion method comparison:")
            for method, mask_data in fusion_masks.items():
                mask = mask_data['mask']
                motion_pixels = np.sum(mask > 0)
                total_pixels = mask.shape[0] * mask.shape[1]
                motion_ratio = motion_pixels / total_pixels * 100
                
                fusion_info = mask_data['fusion_info']
                num_matrices = fusion_info.get('num_matrices', 0)
                
                print(f"  {method}:")
                print(f"    Matrices used: {num_matrices}")
                print(f"    Motion pixel ratio: {motion_ratio:.2f}%")
                print(f"    Total motion pixels: {motion_pixels}")
                
                if 'weights' in fusion_info:
                    print(f"    Weights: {fusion_info['weights']}")
        
        return fusion_masks
    
    # Test single pair of images
    frame1 = cv2.imread(str(frame1_path))
    frame2 = cv2.imread(str(frame2_path))
    
    if frame1 is not None and frame2 is not None:
        fusion_masks = compare_fusion_methods(frame1, frame2)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Cannot read test images")


def test_calculate_affine_transform(image_dir):
    def core_calculate_affine_transform(frame1, frame2):
        """Test function for calculating affine transform matrix"""
        if frame1 is None or frame2 is None:
            print("Error: Could not read one of the images.")
            return
        # Generate initial tracking boxes
        open_demo, close_demo, initial_boxes = motion_Diff(frame1, frame2)

        if len(initial_boxes) == 0:
            print("No tracking targets detected")
            return
        # Initialize tracker
        multi_tracker = MultiTracker(max_disappeared=10)
        multi_tracker.initialize_trackers(frame1, initial_boxes)
        # Update tracker
        updated_boxes, tracker_ids = multi_tracker.update(frame2)

        # Calculate affine transform matrix
        affine_matrices, global_affine = calculate_affine_transform_from_boxes(
            initial_boxes, updated_boxes, list(range(len(initial_boxes))), tracker_ids
        )
        
        # Calculate confidence
        confidences = {}
        for i, tracker_id in enumerate(tracker_ids):
            # Simulate confidence calculation
            if i < len(initial_boxes):
                prev_box = initial_boxes[i]
                curr_box = updated_boxes[i]
                confidence = calculate_matrix_confidence(prev_box, curr_box)
                confidences[tracker_id] = confidence
        
        print("Original affine transform matrices:")
        for tracker_id, matrix in affine_matrices.items():
            conf = confidences.get(tracker_id, 0)
            print(f"  Tracker {tracker_id} (Confidence: {conf:.3f}):")
            print(f"    [{matrix[0,0]:.3f} {matrix[0,1]:.3f} {matrix[0,2]:.1f}]")
            print(f"    [{matrix[1,0]:.3f} {matrix[1,1]:.3f} {matrix[1,2]:.1f}]")
        
        # Test different fusion strategies
        if len(affine_matrices) > 1:
            print(f"\nFusion strategy comparison:")
            
            methods = ['simple_average', 'weighted_average', 'robust_median', 'decompose_fusion']
            for method in methods:
                fused_matrix, fusion_info = fuse_affine_matrices(
                    affine_matrices, method, confidences
                )
                if fused_matrix is not None:
                    print(f"\n{method}:")
                    print(f"  [{fused_matrix[0,0]:.3f} {fused_matrix[0,1]:.3f} {fused_matrix[0,2]:.1f}]")
                    print(f"  [{fused_matrix[1,0]:.3f} {fused_matrix[1,1]:.3f} {fused_matrix[1,2]:.1f}]")
                    if 'weights' in fusion_info:
                        print(f"  Weights: {fusion_info['weights']}")
            
            # Use adaptive strategy
            adaptive_matrix, strategy_info = adaptive_fusion_strategy(
                affine_matrices, confidences
            )
            print(f"\nAdaptive fusion strategy:")
            print(f"  Selected method: {strategy_info['selected_method']}")
            print(f"  [{adaptive_matrix[0,0]:.3f} {adaptive_matrix[0,1]:.3f} {adaptive_matrix[0,2]:.1f}]")
            print(f"  [{adaptive_matrix[1,0]:.3f} {adaptive_matrix[1,1]:.3f} {adaptive_matrix[1,2]:.1f}]")
            print(f"  Average confidence: {strategy_info['avg_confidence']:.3f}")
            print(f"  Confidence variance: {strategy_info['conf_variance']:.3f}")
            
            # New: Generate fusion comparison chart
            motion_patterns = multi_tracker.get_motion_patterns()
            fusion_masks = visualize_fusion_masks(frame1, frame2, affine_matrices, confidences, motion_patterns)
            
            if fusion_masks:
                display_fusion_comparison(frame2, fusion_masks, save_path=f"fusion_comparison_{len(affine_matrices)}_targets.jpg")
                
        else:
            print("\nOnly one matrix, no fusion needed")
        # draw tracking boxes
        result_frame = draw_tracking_boxes_with_trajectories(
            frame2, updated_boxes, tracker_ids, multi_tracker.get_trajectories(),
            multi_tracker.get_motion_patterns(), multi_tracker.predict_next_positions()
        )
        cv2.imshow("Tracking Result", result_frame)
        cv2.waitKey(0)
    
    # Read two frames
    image_list = sorted(glob.glob(os.path.join(str(image_dir), "*.jpg")))
    gap = 1  # Frames to skip
    for i in range(min(3, len(image_list) - gap)):  # Only process first 3 pairs for testing
        frame1 = cv2.imread(image_list[i])
        frame2 = cv2.imread(image_list[i + gap])
        if frame1 is None or frame2 is None:
            print(f"Error: Could not read images {i} or {i + gap}.")
            continue
        print(f"Processing images {i} and {i + gap}...")
        core_calculate_affine_transform(frame1, frame2)
    



def demo_simple_tracking(image_path):
    """Demonstrate simple tracking function"""
    # Read video or sequence frames
    
    image_files = sorted(glob.glob(os.path.join(str(image_path), "*.jpg")))
    
    if len(image_files) < 2:
        print("Need at least 2 images for tracking demo")
        return
    
    # Create multi-object tracker
    multi_tracker = MultiTracker(max_disappeared=10)
    
    # Read first two frames to initialize tracking boxes
    frame1 = cv2.imread(image_files[0])
    frame2 = cv2.imread(image_files[1])
    
    if frame1 is None or frame2 is None:
        print("Cannot read initial images")
        return
    
    # Generate initial tracking boxes
    open_demo, close_demo, initial_boxes = motion_Diff(frame1, frame2)
    
    if len(initial_boxes) == 0:
        print("No tracking targets detected")
        return
    
    # Initialize trackers
    multi_tracker.initialize_trackers(frame2, initial_boxes)
    
    print(f"Start tracking {len(initial_boxes)} targets")
    
    # Process subsequent frames
    for i, image_file in enumerate(image_files[2:], start=2):
        current_frame = cv2.imread(image_file)
        if current_frame is None:
            continue
        
        # Update trackers
        updated_boxes, tracker_ids = multi_tracker.update(current_frame)
        trajectories = multi_tracker.get_trajectories()
        motion_patterns = multi_tracker.get_motion_patterns()
        predictions = multi_tracker.predict_next_positions()
        affine_matrices = multi_tracker.get_affine_matrices()
        global_affine = multi_tracker.get_global_affine()
        
        # Draw tracking results
        result_frame = draw_tracking_boxes_with_trajectories(
            current_frame, updated_boxes, tracker_ids, trajectories, 
            motion_patterns, predictions
        )
        
        # Display frame info
        cv2.putText(result_frame, f'Frame: {i+1}/{len(image_files)}', 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(result_frame, f'Tracking: {len(updated_boxes)} targets', 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display global affine transform info
        if global_affine is not None:
            cv2.putText(result_frame, f'Global Affine Transform:', 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(result_frame, f'[{global_affine[0,0]:.2f} {global_affine[0,1]:.2f} {global_affine[0,2]:.1f}]', 
                       (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(result_frame, f'[{global_affine[1,0]:.2f} {global_affine[1,1]:.2f} {global_affine[1,2]:.1f}]', 
                       (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Display motion pattern info
        y_offset = 150
        for tracker_id in tracker_ids:
            if tracker_id in motion_patterns:
                pattern = motion_patterns[tracker_id]
                info_text = f'ID{tracker_id}: {pattern["motion_type"]} ({pattern["speed"]:.1f}px/f, {pattern["direction"]:.0f}°)'
                cv2.putText(result_frame, info_text, 
                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                y_offset += 15
        
        # Display results
        cv2.imshow('Simple Tracking with Trajectories', result_frame)
        
        # Press 'q' to exit, press any key to continue
        key = cv2.waitKey(500) & 0xFF  # Show each frame for 500ms
        if key == ord('q'):
            break
        elif key == ord('p'):  # Press 'p' to pause
            cv2.waitKey(0)
    
    cv2.destroyAllWindows()
    
    # Print tracking stats
    print(f"\nTracking completed!")
    print(f"Final number of tracking targets: {len(multi_tracker.trackers)}")
    
    final_motion_patterns = multi_tracker.get_motion_patterns()
    for tracker_id, trajectory in multi_tracker.get_trajectories().items():
        print(f"  Target {tracker_id}: Trajectory length {len(trajectory)} points")
        if tracker_id in final_motion_patterns:
            pattern = final_motion_patterns[tracker_id]
            print(f"    Motion type: {pattern['motion_type']}")
            print(f"    Average speed: {pattern['speed']:.2f} pixels/frame")
            print(f"    Motion direction: {pattern['direction']:.1f}°")
            print(f"    Velocity vector: ({pattern['velocity'][0]:.2f}, {pattern['velocity'][1]:.2f})")
    
    # Print affine transform info
    final_affine_matrices = multi_tracker.get_affine_matrices()
    if final_affine_matrices:
        print(f"\nFinal affine transform matrices:")
        for tracker_id, matrix in final_affine_matrices.items():
            print(f"  Target {tracker_id}:")
            print(f"    [{matrix[0,0]:.3f} {matrix[0,1]:.3f} {matrix[0,2]:.1f}]")
            print(f"    [{matrix[1,0]:.3f} {matrix[1,1]:.3f} {matrix[1,2]:.1f}]")


"""
Simple object tracking system based on key points
 
Features:
1. Generate tracking boxes based on key points
2. Multi-object tracking using template matching
3. Draw target motion trajectories
4. Support trajectory visualization and tracker management
5. Does not depend on external tracker libraries, uses OpenCV basic functions
"""

if __name__ == "__main__":
    raise SystemExit("RTPG_tracking.py is a library module. Run `python RTPG.py --help` for the public CLI.")
