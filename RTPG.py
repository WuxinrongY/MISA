import cv2
import numpy as np
import os
import argparse
from pathlib import Path
from tqdm import tqdm
import platform

# Apply fix only for Windows
if platform.system() == "Windows":
    os.environ["OMP_NUM_THREADS"] = "1"


import logging

from RTPG_tracking import (
    adaptive_fusion_strategy, fuse_affine_matrices, motion_Diff, 
    MultiTracker, calculate_affine_transform_from_boxes, calculate_matrix_confidence
)


def default_mask_directory(image_path):
    """Replace the last ``images`` path component with ``masks``."""
    path = Path(image_path).expanduser().resolve()
    parts = list(path.parts)
    try:
        image_index = len(parts) - 1 - parts[::-1].index("images")
    except ValueError:
        return path.parent / "masks" / path.name
    parts[image_index] = "masks"
    return Path(*parts)


def enhanced_fusion_comparison(frame1, frame2, affine_matrices, confidences, motion_patterns=None):
    """
    Enhanced fusion scheme comparison, including adaptive methods and detailed matrix information.
    The adaptive method only considers moving targets, while other methods consider all targets, used for comparing effects.
    """
    height, width = frame2.shape[:2]
    fusion_results = {}
    
    # Filter moving targets (only for adaptive methods)
    moving_matrices = {}
    moving_confidences = {}
    
    if motion_patterns:
        for tracker_id, matrix in affine_matrices.items():
            if tracker_id in motion_patterns and motion_patterns[tracker_id]['motion_type'] != "static":
                moving_matrices[tracker_id] = matrix
                if tracker_id in confidences:
                    moving_confidences[tracker_id] = confidences[tracker_id]
    else:
        for tracker_id, matrix in affine_matrices.items():
            translation_magnitude = np.sqrt(matrix[0, 2]**2 + matrix[1, 2]**2)
            scaling_change = abs(1.0 - (matrix[0, 0] + matrix[1, 1])/2.0)
            
            if translation_magnitude > 2.0 or scaling_change > 0.05:
                moving_matrices[tracker_id] = matrix
                if tracker_id in confidences:
                    moving_confidences[tracker_id] = confidences[tracker_id]
    
    if not moving_matrices:
        moving_matrices = affine_matrices
        moving_confidences = confidences
    logging.info("All target matrix information:")
    for tracker_id, matrix in affine_matrices.items():
        conf = confidences.get(tracker_id, 0)
        motion_type = motion_patterns.get(tracker_id, {}).get('motion_type', 'unknown') if motion_patterns else 'unknown'

        # Analyze matrix characteristics
        translation_mag = np.sqrt(matrix[0, 2]**2 + matrix[1, 2]**2)
        scaling_x = matrix[0, 0]
        scaling_y = matrix[1, 1]
        
        logging.info(f"Target {tracker_id} (Confidence: {conf:.3f}, Type: {motion_type}):")
        logging.info(f"  [{matrix[0,0]:.3f} {matrix[0,1]:.3f} {matrix[0,2]:.1f}]")
        logging.info(f"  [{matrix[1,0]:.3f} {matrix[1,1]:.3f} {matrix[1,2]:.1f}]")
        logging.info(f"  Translation magnitude: {translation_mag:.2f}, Scaling: ({scaling_x:.3f}, {scaling_y:.3f})")

    logging.info(f"=== Moving Target Filtering Results ===")
    logging.info(f"Total targets: {len(affine_matrices)}, Moving targets: {len(moving_matrices)}")
    logging.info(f"Moving target IDs: {list(moving_matrices.keys())}")
    logging.info(f"Static target IDs: {[tid for tid in affine_matrices.keys() if tid not in moving_matrices]}")
    
    if len(affine_matrices) == 0:
        return fusion_results
    
    # Test all fusion methods
    fusion_methods = {
        'simple_average': 'Simple Average',
        'weighted_average': 'Weighted Average', 
        'robust_median': 'Robust Median',
        'decompose_fusion': 'Decomposition Fusion',
        'adaptive': 'Adaptive Fusion'
    }
    
    
    logging.info(f"=== Fusion Method Comparison ===")
    
    for method_key, method_name in fusion_methods.items():
        try:
            # Select matrices and confidences to use
            if method_key == 'adaptive':
                # Adaptive method: only use moving targets
                use_matrices = moving_matrices
                use_confidences = moving_confidences
                fused_matrix, fusion_info = adaptive_fusion_strategy(
                    moving_matrices, moving_confidences, motion_patterns=motion_patterns
                )
                selected_method = fusion_info.get('selected_method', 'unknown')
                logging.info(f"\n{method_name} (Actual selection: {selected_method}, Only using moving targets):")
            else:
                # Other methods: use all targets
                use_matrices = affine_matrices
                use_confidences = confidences
                fused_matrix, fusion_info = fuse_affine_matrices(
                    affine_matrices, method_key, confidences
                )
                logging.info(f"\n{method_name} (Using all targets):")
            
            if fused_matrix is not None:
                # Display fused matrix
                logging.info(f"  Fused Matrix:")
                logging.info(f"    [{fused_matrix[0,0]:.3f} {fused_matrix[0,1]:.3f} {fused_matrix[0,2]:.1f}]")
                logging.info(f"    [{fused_matrix[1,0]:.3f} {fused_matrix[1,1]:.3f} {fused_matrix[1,2]:.1f}]")

                # Display used target information
                logging.info(f"  Used targets: {list(use_matrices.keys())}")
                logging.info(f"  Number of matrices used: {len(use_matrices)}")

                # Display weight information (if any)
                if 'weights' in fusion_info:
                    weights = fusion_info['weights']
                    logging.info(f"  Weights: {[f'{w:.3f}' for w in weights]}")

                # Calculate motion compensation and mask
                if fused_matrix.shape == (2, 3):
                    homography_matrix = np.vstack([fused_matrix, [0, 0, 1]])
                else:
                    homography_matrix = fused_matrix
                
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
                
                # Calculate statistics
                motion_pixels = np.sum(close_demo > 0)
                total_pixels = close_demo.shape[0] * close_demo.shape[1]
                motion_ratio = motion_pixels / total_pixels * 100
                
                logging.info(f"  Number of matrices used: {fusion_info.get('num_matrices', len(moving_matrices))}")
                logging.info(f"  Motion pixel ratio: {motion_ratio:.2f}%")
                logging.info(f"  Total motion pixels: {motion_pixels}")

                # Store results
                fusion_results[method_key] = {
                    'mask': close_demo,
                    'compensated': compensated,
                    'frame_diff': frameDiff,
                    'fusion_info': fusion_info,
                    'homography': homography_matrix,
                    'fused_matrix': fused_matrix,
                    'motion_ratio': motion_ratio,
                    'motion_pixels': motion_pixels
                }
                
        except Exception as e:
            print(f"  Error: {e}")
            continue
    
    return fusion_results

def enhanced_fusion_with_adaptive(frame1, frame2, affine_matrices, confidences, motion_patterns=None, log = True):
    """
    Adaptive fusion scheme, including detailed matrix information, used for dataset preprocessing.
    """
    height, width = frame2.shape[:2]
    close_demo = np.zeros((height, width), dtype=np.uint8)
    fusion_results = {}
    
    # Filter moving targets (only for adaptive methods)
    moving_matrices = {}
    moving_confidences = {}
    
    if motion_patterns:
        for tracker_id, matrix in affine_matrices.items():
            if tracker_id in motion_patterns and motion_patterns[tracker_id]['motion_type'] != "static":
                moving_matrices[tracker_id] = matrix
                if tracker_id in confidences:
                    moving_confidences[tracker_id] = confidences[tracker_id]
    else:
        for tracker_id, matrix in affine_matrices.items():
            translation_magnitude = np.sqrt(matrix[0, 2]**2 + matrix[1, 2]**2)
            scaling_change = abs(1.0 - (matrix[0, 0] + matrix[1, 1])/2.0)
            
            if translation_magnitude > 2.0 or scaling_change > 0.05:
                moving_matrices[tracker_id] = matrix
                if tracker_id in confidences:
                    moving_confidences[tracker_id] = confidences[tracker_id]
    
    if not moving_matrices:
        moving_matrices = affine_matrices
        moving_confidences = confidences
    
    
    for tracker_id, matrix in affine_matrices.items():
        conf = confidences.get(tracker_id, 0)
        motion_type = motion_patterns.get(tracker_id, {}).get('motion_type', 'unknown') if motion_patterns else 'unknown'

        # Analyze matrix characteristics
        translation_mag = np.sqrt(matrix[0, 2]**2 + matrix[1, 2]**2)
        scaling_x = matrix[0, 0]
        scaling_y = matrix[1, 1]
        
        logging.info(f"Target {tracker_id} (Confidence: {conf:.3f}, Type: {motion_type}):")
        logging.info(f"  [{matrix[0,0]:.3f} {matrix[0,1]:.3f} {matrix[0,2]:.1f}]")
        logging.info(f"  [{matrix[1,0]:.3f} {matrix[1,1]:.3f} {matrix[1,2]:.1f}]")
        logging.info(f"  Translation magnitude: {translation_mag:.2f}, Scaling: ({scaling_x:.3f}, {scaling_y:.3f})")
    
    logging.info(f"\n=== Moving Target Filtering Results ===")
    logging.info(f"Total targets: {len(affine_matrices)}, Moving targets: {len(moving_matrices)}")
    logging.info(f"Moving target IDs: {list(moving_matrices.keys())}")
    logging.info(f"Static target IDs: {[tid for tid in affine_matrices.keys() if tid not in moving_matrices]}")

    """
    If there are no targets, return an empty mask directly.
    """
    if len(affine_matrices) == 0:
        return np.zeros((height, width), dtype=np.uint8)
        
    
    # Test all fusion methods
    fusion_methods = {
        'adaptive': 'Adaptive Fusion'
    }
    
    method_key = 'adaptive'
    method_name = fusion_methods[method_key]

    
    try:
        # Adaptive method: only use moving targets
        use_matrices = moving_matrices
        use_confidences = moving_confidences
        fused_matrix, fusion_info = adaptive_fusion_strategy(
            moving_matrices, moving_confidences, motion_patterns=motion_patterns
        )
        selected_method = fusion_info.get('selected_method', 'unknown')
        logging.info(f"\n{method_name} (Actual selection: {selected_method}, Only using moving targets):")
        
        if fused_matrix is not None:
            # Display fused matrix
            logging.info(f"  Fused Matrix:")
            logging.info(f"    [{fused_matrix[0,0]:.3f} {fused_matrix[0,1]:.3f} {fused_matrix[0,2]:.1f}]")
            logging.info(f"    [{fused_matrix[1,0]:.3f} {fused_matrix[1,1]:.3f} {fused_matrix[1,2]:.1f}]")

            # Calculate motion compensation and mask
            if fused_matrix.shape == (2, 3):
                homography_matrix = np.vstack([fused_matrix, [0, 0, 1]])
            else:
                homography_matrix = fused_matrix
            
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
            
            # Calculate statistics
            motion_pixels = np.sum(close_demo > 0)
            total_pixels = close_demo.shape[0] * close_demo.shape[1]
            motion_ratio = motion_pixels / total_pixels * 100

            logging.info(f"  Number of matrices used: {fusion_info.get('num_matrices', len(moving_matrices))}")
            logging.info(f"  Motion pixel ratio: {motion_ratio:.2f}%")
            logging.info(f"  Total motion pixels: {motion_pixels}")  
    except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
        logging.error("Adaptive fusion failed; returning an empty mask: %s", error)
    
    return close_demo

def calculate_adaptive_affine_transform(image_dir, gap=1, output_dir=None):
    """
    Calculate adaptive affine transform between all consecutive frames in the image directory.
    image_dir: Directory containing one consecutive image sequence.
    gap: Interval between adjacent frames. Must be a positive integer.
    output_dir: Directory for generated masks. Defaults to ``image_dir.parent.parent / masks / image_dir.name``.
    """
    image_dir = Path(image_dir).expanduser().resolve()
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Sequence directory does not exist: {image_dir}")
    if gap < 1:
        raise ValueError("gap must be a positive integer")

    if output_dir is None:
        output_dir = default_mask_directory(image_dir)
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    image_list = list(image_dir.iterdir())
    supported_extensions = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    image_list = [path for path in image_list if path.is_file() and path.suffix.lower() in supported_extensions]
    # sort the image name 1.bmp 2.bmp ...
    try:
        image_list = sorted(image_list, key=lambda path: int(path.stem))
    except ValueError:
        image_list = sorted(image_list, key=lambda path: path.name)

    if len(image_list) <= gap:
        raise ValueError(f"{image_dir} contains {len(image_list)} supported images; gap={gap} requires at least {gap + 1}")
    
    # Initialize tracker
    multi_tracker = MultiTracker(max_disappeared=10)
    pre_frame_boxes = None

    for i in tqdm(range(len(image_list) - gap), desc="Processing images"):
        # Read two consecutive frames
        frame1 = cv2.imread(str(image_list[i]))
        frame2 = cv2.imread(str(image_list[i + gap]))
        """
        Since some frames in the dataset may be deleted, there may be cases where the difference between frames is too large.
        """
        if frame1 is None or frame2 is None:
            logging.warning(f"Could not read images {image_list[i]} or {image_list[i + gap]}. Skipping.")
            continue

        showframe = frame2.copy()
        open_demo, close_demo, initial_boxes = motion_Diff(frame1, frame2)

        if len(initial_boxes) == 0:
            """
            If no box is detected in the current frame, use the box from the previous frame for tracking.
            This prevents the tracker from losing all information when there are no targets.
            """
            if pre_frame_boxes is not None and len(pre_frame_boxes) > 0:
                initial_boxes = pre_frame_boxes
                logging.warning(f"No boxes detected in frame {i+gap}. Using previous frame boxes.")
            else:
                # save mask
                """
                If the previous frame also has no box, it means there is no texture information currently.
                When no box can be detected, degrade to simple frame difference method.
                """
                mask_path = output_dir / f"{image_list[i + gap].stem}_mask{image_list[i + gap].suffix}"
                cv2.imwrite(str(mask_path), close_demo)
                logging.warning(f"No boxes detected in frame {i+gap} and no previous boxes available. ")
                logging.info(f"No moving : save to {mask_path}. Skipping.")
                continue
        else:
            pre_frame_boxes = initial_boxes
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
        for k, tracker_id in enumerate(tracker_ids):
            if k < len(initial_boxes):
                prev_box = initial_boxes[k]
                curr_box = updated_boxes[k]
                confidence = calculate_matrix_confidence(prev_box, curr_box)
                confidences[tracker_id] = confidence
        
        # Get motion patterns
        motion_patterns = multi_tracker.get_motion_patterns()

        # Perform enhanced fusion comparison
        close_demo = enhanced_fusion_with_adaptive(frame1, frame2, affine_matrices, confidences, motion_patterns)
    

        thresh_mask = np.zeros_like(showframe)
        thresh_mask[close_demo > 0] = [0, 255, 0]
        showframe = cv2.addWeighted(showframe, 0.7, thresh_mask, 0.3, 0)

        # save mask
        mask_path = output_dir / f"{image_list[i + gap].stem}_mask{image_list[i + gap].suffix}"
        cv2.imwrite(str(mask_path), close_demo)
        logging.info(f"save to {mask_path}. Skipping.")

def parse_args():
    parser = argparse.ArgumentParser(description="Generate RTPG temporal-prior masks for image sequences.")
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Directory containing sequence subdirectories, or one sequence with --single-sequence.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output root. Default: a masks directory next to the input images directory.")
    parser.add_argument("--gap", type=int, default=1, help="Frame interval (default: 1).")
    parser.add_argument("--single-sequence", action="store_true",
                        help="Treat --input-dir itself as one sequence instead of a sequence root.")
    parser.add_argument("--log-file", type=Path, default=None,
                        help="Optional log file. Logs are written to stderr by default.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.log_file:
        args.log_file = args.log_file.expanduser().resolve()
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=str(args.log_file) if args.log_file else None,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    input_dir = args.input_dir.expanduser().resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")
    if args.gap < 1:
        raise ValueError("--gap must be a positive integer")

    output_root = (args.output_dir.expanduser().resolve() if args.output_dir else
                   default_mask_directory(input_dir))
    sequence_dirs = [input_dir] if args.single_sequence else sorted(
        path for path in input_dir.iterdir() if path.is_dir()
    )
    if not sequence_dirs:
        raise ValueError(f"No sequence directories found under {input_dir}; use --single-sequence for one sequence")

    for sequence_dir in sequence_dirs:
        sequence_output = output_root if args.single_sequence else output_root / sequence_dir.name
        logging.warning(f"Processing directory: {sequence_dir}")
        calculate_adaptive_affine_transform(sequence_dir, args.gap, sequence_output)


if __name__ == "__main__":
    main()
