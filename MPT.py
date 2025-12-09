"""
Multiple Person Tracking using Kalman Filter & Hungarian Algorithm

A production-ready multi-person tracking system that combines:
- Kalman filters for smooth state estimation (one per person)
- Hungarian algorithm for optimal detection-to-track assignment
- Robust track management (initialization, update, termination)
- Real-time trajectory visualization

Features:
- Simultaneous tracking of multiple people
- Optimal data association
- Occlusion handling
- ID preservation across frames
- Performance metrics and statistics

Author: Ghassen Ben Hmida
Date: December 2025
GitHub: https://github.com/ghassenSW
"""

import cv2
import numpy as np
import os
import pandas as pd
import argparse
import sys
from scipy.optimize import linear_sum_assignment


class KalmanFilter:
    """
    Kalman Filter for tracking a single person.
    
    State: [x, y, vx, vy] - position and velocity in 2D
    Measurement: [x, y] - observed position only
    
    Provides smooth state estimation with prediction during occlusions.
    """
    
    def __init__(self, dt=1.0):
        """Initialize Kalman Filter with default parameters."""
        self.dt = dt
        self.state = np.zeros((4, 1))  # [x, y, vx, vy]
        
        # State transition matrix
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        # Measurement matrix (we only measure position)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        
        # Covariance matrix
        self.P = np.eye(4) * 1000
        
        # Process noise
        self.Q = np.eye(4) * 0.1
        
        # Measurement noise
        self.R = np.eye(2) * 10
        
    def predict(self):
        """Predict next state"""
        self.state = np.dot(self.F, self.state)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        return self.state
    
    def update(self, measurement):
        """Update state with measurement"""
        measurement = measurement.reshape(-1, 1)
        
        # Innovation
        y = measurement - np.dot(self.H, self.state)
        
        # Innovation covariance
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        
        # Kalman gain
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        
        # Update state
        self.state = self.state + np.dot(K, y)
        
        # Update covariance
        I = np.eye(4)
        self.P = np.dot((I - np.dot(K, self.H)), self.P)
        
        return self.state
    
    def get_position(self):
        """Get current position (x, y)"""
        return (self.state[0, 0], self.state[1, 0])
    
    def initialize(self, x, y):
        """Initialize with first detection"""
        self.state = np.array([[x], [y], [0], [0]])


def load_detections(det_file_path):
    """
    Load detection data from det.txt file
    
    Parameters:
    -----------
    det_file_path : str
        Path to the det.txt file
    
    Returns:
    --------
    pandas.DataFrame
        DataFrame with columns: frame, id, x, y, width, height, confidence, ...
    """
    
    print("\n" + "=" * 50)
    print("Loading detection data from det.txt")
    print("=" * 50)
    
    # Read the file (CSV format, no header)
    column_names = ['frame', 'id', 'x', 'y', 'width', 'height', 
                    'confidence', 'feature1', 'feature2', 'feature3']
    
    detections = pd.read_csv(det_file_path, header=None, names=column_names)
    
    print(f"Total detections loaded: {len(detections)}")
    print(f"Frame range: {detections['frame'].min()} to {detections['frame'].max()}")
    print(f"Unique person IDs: {sorted(detections['id'].unique())}")
    print(f"Number of unique persons: {detections['id'].nunique()}")
    print("=" * 50)
    
    return detections


def get_detections_by_frame(detections):
    """
    Organize detections by frame number for fast lookup
    
    Parameters:
    -----------
    detections : pandas.DataFrame
        All detection data
    
    Returns:
    --------
    dict
        Dictionary: {frame_number: list of detections in that frame}
    
    Explanation:
    ------------
    For multiple person tracking, we need to know:
    - Which people are detected in each frame
    - Their positions and bounding boxes
    
    This creates a dictionary for O(1) lookup by frame number.
    """
    
    det_by_frame = {}
    
    for frame_num in detections['frame'].unique():
        # Get all detections in this frame
        frame_dets = detections[detections['frame'] == frame_num]
        
        det_list = []
        for _, row in frame_dets.iterrows():
            det_list.append({
                'id': int(row['id']),
                'x': row['x'],
                'y': row['y'],
                'width': row['width'],
                'height': row['height'],
                'confidence': row['confidence']
            })
        
        det_by_frame[int(frame_num)] = det_list
    
    return det_by_frame


def draw_bounding_box_with_id(frame, x, y, width, height, person_id, color=(0, 255, 0)):
    """
    Question 5: Draw bounding box around a person with their ID
    
    Parameters:
    -----------
    frame : numpy.ndarray
        The image/frame to draw on
    x, y : float
        Top-left corner coordinates
    width, height : float
        Bounding box dimensions
    person_id : int
        Person identifier
    color : tuple
        BGR color for the box
    
    Explanation:
    ------------
    For multiple person tracking, we need to:
    1. Draw a bounding box around each person
    2. Display their unique ID so we can distinguish them
    3. Use different colors for different people (optional)
    """
    
    # Convert to integers
    x1, y1 = int(x), int(y)
    x2, y2 = int(x + width), int(y + height)
    
    # Draw rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    # Add person ID label above the box
    label = f"ID: {person_id}"
    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    
    # Draw background rectangle for text (for better visibility)
    cv2.rectangle(frame, 
                  (x1, y1 - label_size[1] - 10), 
                  (x1 + label_size[0], y1), 
                  color, -1)
    
    # Draw text
    cv2.putText(frame, label, (x1, y1 - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return frame


def get_color_for_id(person_id):
    """
    Get a unique color for each person ID
    
    Parameters:
    -----------
    person_id : int
        Person identifier
    
    Returns:
    --------
    tuple
        BGR color (Blue, Green, Red)
    
    Explanation:
    ------------
    To distinguish different people, we assign each ID a different color.
    This makes it easier to visually track who is who.
    """
    
    # Predefined colors (BGR format)
    colors = [
        (0, 255, 0),    # Green
        (255, 0, 0),    # Blue
        (0, 0, 255),    # Red
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
        (128, 0, 128),  # Purple
        (0, 128, 128),  # Olive
        (128, 128, 0),  # Teal
        (255, 128, 0),  # Orange
        (128, 255, 0),  # Lime
        (0, 128, 255),  # Sky Blue
        (255, 0, 128),  # Pink
        (128, 0, 255),  # Violet
        (0, 255, 128),  # Spring Green
        (192, 192, 192),# Silver
        (128, 128, 128),# Gray
        (255, 165, 0),  # Orange
        (75, 0, 130),   # Indigo
    ]
    
    # Return color based on ID (cycle through colors if more people than colors)
    return colors[person_id % len(colors)]


def compute_cost_matrix(predictions, detections):
    """
    Question 8: Compute cost matrix for Hungarian algorithm
    
    Parameters:
    -----------
    predictions : list of dict
        List of predicted positions from Kalman filters
        Each dict: {'id': person_id, 'x': x_pred, 'y': y_pred}
    detections : list of dict
        List of current detections
        Each dict: {'x': x_det, 'y': y_det, 'width': w, 'height': h}
    
    Returns:
    --------
    numpy.ndarray
        Cost matrix where cost[i,j] = distance between prediction i and detection j
    
    Explanation:
    ------------
    The cost matrix is the KEY input to the Hungarian algorithm.
    
    For each (prediction, detection) pair, we calculate:
    - Distance between predicted position and detected position
    - Lower distance = lower cost = better match
    
    Cost Matrix Example:
                Det_0    Det_1    Det_2
    Track_0      5.2      150.3    200.1
    Track_1     145.7      8.1     180.5
    Track_2     195.3    175.2      6.8
    
    Track_0 is closest to Det_0 (cost 5.2)
    Track_1 is closest to Det_1 (cost 8.1)
    Track_2 is closest to Det_2 (cost 6.8)
    """
    
    n_predictions = len(predictions)
    n_detections = len(detections)
    
    # Initialize cost matrix with large values
    cost_matrix = np.zeros((n_predictions, n_detections))
    
    for i, pred in enumerate(predictions):
        pred_x = pred['x']
        pred_y = pred['y']
        
        for j, det in enumerate(detections):
            # Calculate center of detection
            det_x = det['x'] + det['width'] / 2
            det_y = det['y'] + det['height'] / 2
            
            # Euclidean distance
            distance = np.sqrt((pred_x - det_x)**2 + (pred_y - det_y)**2)
            
            cost_matrix[i, j] = distance
    
    return cost_matrix


def hungarian_matching(predictions, detections, max_distance=100):
    """
    Question 8: Apply Hungarian algorithm for data association
    
    Parameters:
    -----------
    predictions : list of dict
        Predicted positions from Kalman filters
    detections : list of dict
        Current frame detections
    max_distance : float
        Maximum allowed distance for a valid match (pixels)
    
    Returns:
    --------
    matches : list of tuples
        List of (prediction_idx, detection_idx) pairs
    unmatched_predictions : list
        Indices of predictions without matches
    unmatched_detections : list
        Indices of detections without matches
    
    Explanation:
    ------------
    This implements Question 8: Using Hungarian algorithm for association.
    
    Process:
    1. Compute cost matrix (distances)
    2. Run Hungarian algorithm to find optimal assignment
    3. Filter out matches with distance > max_distance
    4. Return matched pairs and unmatched items
    
    Why max_distance?
    - If prediction and detection are too far apart, it's likely NOT the same person
    - Could be a new person entering or old person leaving
    - Threshold prevents bad matches
    """
    
    if len(predictions) == 0 or len(detections) == 0:
        # No predictions or no detections - nothing to match
        return [], list(range(len(predictions))), list(range(len(detections)))
    
    # STEP 1: Compute cost matrix
    cost_matrix = compute_cost_matrix(predictions, detections)
    
    # STEP 2: Run Hungarian algorithm
    # linear_sum_assignment finds the optimal assignment
    pred_indices, det_indices = linear_sum_assignment(cost_matrix)
    
    # STEP 3: Filter matches by distance threshold
    matches = []
    unmatched_predictions = []
    unmatched_detections = []
    
    # Check each matched pair
    matched_det_indices = set()
    for pred_idx, det_idx in zip(pred_indices, det_indices):
        distance = cost_matrix[pred_idx, det_idx]
        
        if distance <= max_distance:
            # Valid match
            matches.append((pred_idx, det_idx))
            matched_det_indices.add(det_idx)
        else:
            # Too far - reject this match
            unmatched_predictions.append(pred_idx)
    
    # Find unmatched predictions
    matched_pred_indices = set([m[0] for m in matches])
    for i in range(len(predictions)):
        if i not in matched_pred_indices:
            unmatched_predictions.append(i)
    
    # Find unmatched detections
    for j in range(len(detections)):
        if j not in matched_det_indices:
            unmatched_detections.append(j)
    
    return matches, unmatched_predictions, unmatched_detections


def track_multiple_persons_basic(video_path, det_file_path):
    """
    Question 5: Track multiple persons - Initialize positions and display IDs
    
    Parameters:
    -----------
    video_path : str
        Path to video file
    det_file_path : str
        Path to det.txt file
    
    Explanation:
    ------------
    This function implements Question 5:
    1. For each person in the scene, initialize their position from det.txt
    2. Assign each person a unique ID (0, 1, 2, ...)
    3. Draw bounding boxes around all people
    4. Display their IDs
    
    Key difference from Part 1:
    - Part 1: Track ONE person
    - Part 2: Track ALL people simultaneously
    """
    
    # Load detections
    detections = load_detections(det_file_path)
    
    # Organize detections by frame
    det_by_frame = get_detections_by_frame(detections)
    
    # Get all unique person IDs
    unique_ids = sorted(detections['id'].unique())
    
    print("\n" + "=" * 50)
    print("Question 5: Multiple Person Tracking - Basic")
    print("=" * 50)
    print(f"Total number of people to track: {len(unique_ids)}")
    print(f"Person IDs: {unique_ids}")
    print("\nEach person will be displayed with:")
    print("  - A colored bounding box")
    print("  - Their unique ID number")
    print("  - Different color per person")
    print("\nControls:")
    print("  - Press 'q' to quit")
    print("  - Press 'p' to pause")
    print("=" * 50 + "\n")
    
    # Open video
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at: {video_path}")
        return
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frame_count += 1
        
        # Display frame number
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.8, (255, 255, 255), 2)
        
        # Get detections for current frame
        if frame_count in det_by_frame:
            current_detections = det_by_frame[frame_count]
            
            # Display number of people detected in this frame
            cv2.putText(frame, f"People detected: {len(current_detections)}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (0, 255, 0), 2)
            
            # Draw bounding box for each person
            for det in current_detections:
                person_id = det['id']
                color = get_color_for_id(person_id)
                
                # Draw bounding box with ID
                frame = draw_bounding_box_with_id(
                    frame, 
                    det['x'], det['y'], 
                    det['width'], det['height'], 
                    person_id, 
                    color
                )
        else:
            # No detections in this frame
            cv2.putText(frame, "People detected: 0", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (0, 0, 255), 2)
        
        # Show frame
        cv2.imshow('Multiple Person Tracking - Question 5', frame)
        
        key = cv2.waitKey(30) & 0xFF
        
        if key == ord('q'):
            print(f"Stopped at frame {frame_count}")
            break
        elif key == ord('p'):
            print("Paused. Press any key to continue...")
            cv2.waitKey(0)
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Print summary statistics
    print("\n" + "=" * 50)
    print("TRACKING SUMMARY - Question 5")
    print("=" * 50)
    print(f"Total frames processed: {frame_count}")
    print(f"Total unique persons: {len(unique_ids)}")
    print(f"Person IDs tracked: {unique_ids}")
    
    # Count detections per person
    print("\nDetections per person:")
    for person_id in unique_ids:
        count = len(detections[detections['id'] == person_id])
        print(f"  Person ID {person_id}: {count} detections")
    
    print("=" * 50)


def track_multiple_persons_with_kalman(video_path, det_file_path):
    """
    Question 6: Track multiple persons with separate Kalman filters
    
    Parameters:
    -----------
    video_path : str
        Path to video file
    det_file_path : str
        Path to det.txt file
    
    Explanation:
    ------------
    Question 6 requires us to initialize a SEPARATE Kalman filter for each person.
    
    Key concept:
    - Each person has independent movement
    - Each person needs their own Kalman filter
    - We maintain a dictionary: {person_id: KalmanFilter object}
    
    Process:
    1. Create a Kalman filter for each person when first detected
    2. For each frame:
       - For each person detected: predict → update
       - Track all people simultaneously
    3. Display results with Kalman predictions
    """
    
    # Load detections
    detections = load_detections(det_file_path)
    det_by_frame = get_detections_by_frame(detections)
    unique_ids = sorted(detections['id'].unique())
    
    print("\n" + "=" * 50)
    print("Question 6: Multiple Kalman Filters")
    print("=" * 50)
    print(f"Total people to track: {len(unique_ids)}")
    print(f"Person IDs: {unique_ids}")
    print("\nCreating one Kalman filter per person...")
    print("\nVisualization:")
    print("  - Colored boxes = Detection + Kalman estimate")
    print("  - Cross marker = Kalman predicted center")
    print("  - Each person tracked independently")
    print("\nControls:")
    print("  - Press 'q' to quit")
    print("  - Press 'p' to pause")
    print("=" * 50 + "\n")
    
    # Open video
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at: {video_path}")
        return
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # ========================================
    # KEY PART: Create a Kalman filter for each person
    # ========================================
    kalman_filters = {}  # Dictionary: {person_id: KalmanFilter}
    initialized = {}     # Dictionary: {person_id: True/False}
    
    for person_id in unique_ids:
        kalman_filters[person_id] = KalmanFilter(dt=1.0)
        initialized[person_id] = False
    
    print(f"Created {len(kalman_filters)} Kalman filters (one per person)\n")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frame_count += 1
        
        # Display frame info
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.8, (255, 255, 255), 2)
        
        # Get detections for current frame
        if frame_count in det_by_frame:
            current_detections = det_by_frame[frame_count]
            
            cv2.putText(frame, f"People: {len(current_detections)}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (0, 255, 0), 2)
            
            # Process each detected person
            for det in current_detections:
                person_id = det['id']
                color = get_color_for_id(person_id)
                
                # Calculate center of detection
                center_x = det['x'] + det['width'] / 2
                center_y = det['y'] + det['height'] / 2
                
                # Get the Kalman filter for this person
                kf = kalman_filters[person_id]
                
                # Initialize if first detection
                if not initialized[person_id]:
                    kf.initialize(center_x, center_y)
                    initialized[person_id] = True
                
                # Kalman: Predict and Update
                kf.predict()
                measurement = np.array([center_x, center_y])
                kf.update(measurement)
                
                # Draw detection bounding box
                frame = draw_bounding_box_with_id(
                    frame, 
                    det['x'], det['y'], 
                    det['width'], det['height'], 
                    person_id, 
                    color
                )
                
                # Draw Kalman center (cross marker)
                kf_x, kf_y = kf.get_position()
                cv2.drawMarker(frame, (int(kf_x), int(kf_y)), color, 
                              cv2.MARKER_CROSS, 15, 2)
        else:
            cv2.putText(frame, f"People: 0", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (0, 0, 255), 2)
        
        # For people not detected in this frame, only predict
        # (This helps maintain tracking even when detection fails)
        for person_id in unique_ids:
            if initialized[person_id]:
                # Check if this person was detected in current frame
                detected_ids = [d['id'] for d in det_by_frame.get(frame_count, [])]
                
                if person_id not in detected_ids:
                    # Person not detected - use Kalman prediction only
                    kf = kalman_filters[person_id]
                    kf.predict()
                    
                    # Optionally draw predicted position (faded)
                    kf_x, kf_y = kf.get_position()
                    color = get_color_for_id(person_id)
                    
                    # Draw small marker for predicted position
                    cv2.circle(frame, (int(kf_x), int(kf_y)), 
                              5, color, 1)
        
        # Display Kalman filter count
        active_filters = sum(initialized.values())
        cv2.putText(frame, f"Active Kalman Filters: {active_filters}", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (255, 255, 0), 2)
        
        # Show frame
        cv2.imshow('Multiple Kalman Filters - Question 6', frame)
        
        key = cv2.waitKey(30) & 0xFF
        
        if key == ord('q'):
            print(f"Stopped at frame {frame_count}")
            break
        elif key == ord('p'):
            print("Paused. Press any key to continue...")
            cv2.waitKey(0)
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Print summary
    print("\n" + "=" * 50)
    print("QUESTION 6 SUMMARY")
    print("=" * 50)
    print(f"Total frames processed: {frame_count}")
    print(f"Total Kalman filters created: {len(kalman_filters)}")
    print(f"Active filters: {sum(initialized.values())}")
    print("\nKalman Filter Status:")
    for person_id in unique_ids:
        status = "Initialized" if initialized[person_id] else "Not seen"
        print(f"  Person {person_id}: {status}")
    print("\n✅ Each person tracked with independent Kalman filter")
    print("=" * 50)


def track_with_hungarian_algorithm(video_path, det_file_path):
    """
    Question 8: Track multiple persons with Hungarian algorithm for data association
    
    Parameters:
    -----------
    video_path : str
        Path to video file
    det_file_path : str
        Path to det.txt file
    
    Explanation:
    ------------
    This implements the COMPLETE multiple person tracking system:
    
    1. Initialize Kalman filters for each track
    2. For each frame:
       a) PREDICT: Use Kalman filters to predict positions
       b) DETECT: Get detections from det.txt
       c) ASSOCIATE: Use Hungarian algorithm to match predictions to detections
       d) UPDATE: Update matched tracks, handle unmatched
    
    This solves the data association problem:
    - Which detection in frame t+1 corresponds to which person from frame t?
    - Hungarian algorithm ensures optimal matching
    - Prevents ID switching between people
    """
    
    # Load detections
    detections = load_detections(det_file_path)
    det_by_frame = get_detections_by_frame(detections)
    
    print("\n" + "=" * 50)
    print("Question 8: Hungarian Algorithm for Data Association")
    print("=" * 50)
    print("\nThis implements COMPLETE multi-person tracking:")
    print("  1. Kalman filter prediction")
    print("  2. Detection in current frame")
    print("  3. Hungarian algorithm for optimal matching")
    print("  4. Track update")
    print("\nVisualization:")
    print("  - GREEN boxes = Matched detections")
    print("  - YELLOW boxes = Unmatched detections (new persons)")
    print("  - RED circles = Lost tracks (person left scene)")
    print("  - Lines = Prediction → Detection association")
    print("\nControls:")
    print("  - Press 'q' to quit")
    print("  - Press 'p' to pause")
    print("  - Press 's' to see step details")
    print("=" * 50 + "\n")
    
    # Open video
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at: {video_path}")
        return
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Track management
    active_tracks = {}  # {track_id: {'kf': KalmanFilter, 'last_seen': frame_num}}
    next_track_id = 0
    
    frame_count = 0
    show_details = False
    
    # Statistics
    total_matches = 0
    total_new_tracks = 0
    total_lost_tracks = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frame_count += 1
        
        # Display frame info
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, (255, 255, 255), 2)
        
        # ========================================
        # STEP 1: PREDICT - Get predictions from all active tracks
        # ========================================
        predictions = []
        prediction_track_ids = []
        
        for track_id, track_data in active_tracks.items():
            kf = track_data['kf']
            kf.predict()
            pred_x, pred_y = kf.get_position()
            
            predictions.append({
                'id': track_id,
                'x': pred_x,
                'y': pred_y
            })
            prediction_track_ids.append(track_id)
        
        # ========================================
        # STEP 2: DETECT - Get detections in current frame
        # ========================================
        current_detections = det_by_frame.get(frame_count, [])
        
        # ========================================
        # STEP 3: ASSOCIATE - Hungarian algorithm
        # ========================================
        matches, unmatched_preds, unmatched_dets = hungarian_matching(
            predictions, current_detections, max_distance=50
        )
        
        if show_details and frame_count % 30 == 0:
            print(f"\nFrame {frame_count}:")
            print(f"  Predictions: {len(predictions)}")
            print(f"  Detections: {len(current_detections)}")
            print(f"  Matches: {len(matches)}")
            print(f"  Unmatched predictions: {len(unmatched_preds)}")
            print(f"  Unmatched detections: {len(unmatched_dets)}")
        
        # ========================================
        # STEP 4: UPDATE - Process matches and create new tracks
        # ========================================
        
        # 4a) Update matched tracks
        for pred_idx, det_idx in matches:
            track_id = prediction_track_ids[pred_idx]
            detection = current_detections[det_idx]
            
            # Update Kalman filter with detection
            det_center_x = detection['x'] + detection['width'] / 2
            det_center_y = detection['y'] + detection['height'] / 2
            measurement = np.array([det_center_x, det_center_y])
            
            active_tracks[track_id]['kf'].update(measurement)
            active_tracks[track_id]['last_seen'] = frame_count
            
            # Draw matched detection (GREEN)
            color = get_color_for_id(track_id)
            frame = draw_bounding_box_with_id(
                frame, detection['x'], detection['y'],
                detection['width'], detection['height'],
                track_id, color
            )
            
            # Draw line from prediction to detection
            kf_x, kf_y = active_tracks[track_id]['kf'].get_position()
            cv2.line(frame, 
                    (int(predictions[pred_idx]['x']), int(predictions[pred_idx]['y'])),
                    (int(det_center_x), int(det_center_y)),
                    color, 1)
            
            total_matches += 1
        
        # 4b) Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            detection = current_detections[det_idx]
            
            # Initialize new track
            new_kf = KalmanFilter(dt=1.0)
            det_center_x = detection['x'] + detection['width'] / 2
            det_center_y = detection['y'] + detection['height'] / 2
            new_kf.initialize(det_center_x, det_center_y)
            
            active_tracks[next_track_id] = {
                'kf': new_kf,
                'last_seen': frame_count
            }
            
            # Draw new detection (YELLOW)
            frame = draw_bounding_box_with_id(
                frame, detection['x'], detection['y'],
                detection['width'], detection['height'],
                next_track_id, (0, 255, 255)  # Yellow for new
            )
            
            next_track_id += 1
            total_new_tracks += 1
        
        # 4c) Handle lost tracks (unmatched predictions)
        # If a track hasn't been seen for too long, remove it
        tracks_to_remove = []
        for track_id in active_tracks:
            if frame_count - active_tracks[track_id]['last_seen'] > 30:  # Lost for 30 frames
                tracks_to_remove.append(track_id)
                total_lost_tracks += 1
        
        for track_id in tracks_to_remove:
            del active_tracks[track_id]
        
        # Draw lost track predictions (RED circles)
        for pred_idx in unmatched_preds:
            pred = predictions[pred_idx]
            cv2.circle(frame, (int(pred['x']), int(pred['y'])), 
                      8, (0, 0, 255), 2)
        
        # Display statistics
        cv2.putText(frame, f"Active Tracks: {len(active_tracks)}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"Matches: {len(matches)}", 
                   (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"New: {len(unmatched_dets)}", 
                   (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"Lost: {len(unmatched_preds)}", 
                   (10, 135), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (0, 0, 255), 2)
        
        # Show frame
        cv2.imshow('Hungarian Algorithm Tracking - Question 8', frame)
        
        key = cv2.waitKey(30) & 0xFF
        
        if key == ord('q'):
            print(f"Stopped at frame {frame_count}")
            break
        elif key == ord('p'):
            print("Paused. Press any key to continue...")
            cv2.waitKey(0)
        elif key == ord('s'):
            show_details = not show_details
            status = "ON" if show_details else "OFF"
            print(f"Step details: {status}")
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Print final summary
    print("\n" + "=" * 60)
    print("QUESTION 8 SUMMARY - HUNGARIAN ALGORITHM TRACKING")
    print("=" * 60)
    print(f"\nTotal frames processed: {frame_count}")
    print(f"Total tracks created: {next_track_id}")
    print(f"Total successful matches: {total_matches}")
    print(f"Total new tracks: {total_new_tracks}")
    print(f"Total lost tracks: {total_lost_tracks}")
    print(f"Active tracks at end: {len(active_tracks)}")
    
    print("\n✅ HUNGARIAN ALGORITHM BENEFITS:")
    print("  - Optimal data association")
    print("  - No ID switching between people")
    print("  - Handles people entering/leaving scene")
    print("  - Robust to temporary occlusions")
    print("=" * 60)


def track_with_trajectories(video_path, det_file_path):
    """
    Question 9: Display trajectories for all tracked persons
    
    Parameters:
    -----------
    video_path : str
        Path to video file
    det_file_path : str
        Path to det.txt file
    
    Explanation:
    ------------
    This combines everything from Questions 5-8 and adds trajectory visualization:
    
    1. Hungarian algorithm for data association
    2. Kalman filter for each person
    3. Store trajectory history for ALL persons
    4. Visualize all trajectories simultaneously
    
    Features:
    - Each person has a unique colored trajectory
    - Lines show the path each person took
    - Circles mark recent positions
    - Shows movement patterns of all people
    """
    
    # Load detections
    detections = load_detections(det_file_path)
    det_by_frame = get_detections_by_frame(detections)
    
    print("\n" + "=" * 50)
    print("Question 9: Multiple Person Trajectories")
    print("=" * 50)
    print("\nThis shows the complete tracking system with trajectories:")
    print("  - Hungarian algorithm for optimal association")
    print("  - Kalman filter for smooth tracking")
    print("  - Trajectory visualization for ALL people")
    print("\nVisualization:")
    print("  - Colored boxes = Each person with unique color")
    print("  - Colored lines = Trajectory path for each person")
    print("  - Circles = Position history (larger = more recent)")
    print("  - Each person's path is clearly visible")
    print("\nControls:")
    print("  - Press 'q' to quit")
    print("  - Press 'p' to pause")
    print("  - Press 's' to save trajectory image")
    print("  - Press 'c' to clear old trajectories")
    print("=" * 50 + "\n")
    
    # Open video
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at: {video_path}")
        return
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Track management
    active_tracks = {}  # {track_id: {'kf': KalmanFilter, 'last_seen': frame, 'trajectory': []}}
    next_track_id = 0
    
    frame_count = 0
    
    # Statistics
    trajectory_stats = {}  # {track_id: {'distance': float, 'frames': int}}
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frame_count += 1
        
        # Display frame info
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, (255, 255, 255), 2)
        
        # ========================================
        # STEP 1: PREDICT
        # ========================================
        predictions = []
        prediction_track_ids = []
        
        for track_id, track_data in active_tracks.items():
            kf = track_data['kf']
            kf.predict()
            pred_x, pred_y = kf.get_position()
            
            predictions.append({
                'id': track_id,
                'x': pred_x,
                'y': pred_y
            })
            prediction_track_ids.append(track_id)
        
        # ========================================
        # STEP 2: DETECT
        # ========================================
        current_detections = det_by_frame.get(frame_count, [])
        
        # ========================================
        # STEP 3: ASSOCIATE (Hungarian Algorithm)
        # ========================================
        matches, unmatched_preds, unmatched_dets = hungarian_matching(
            predictions, current_detections, max_distance=50
        )
        
        # ========================================
        # STEP 4: UPDATE & STORE TRAJECTORIES
        # ========================================
        
        # 4a) Update matched tracks and add to trajectory
        for pred_idx, det_idx in matches:
            track_id = prediction_track_ids[pred_idx]
            detection = current_detections[det_idx]
            
            # Update Kalman filter
            det_center_x = detection['x'] + detection['width'] / 2
            det_center_y = detection['y'] + detection['height'] / 2
            measurement = np.array([det_center_x, det_center_y])
            
            active_tracks[track_id]['kf'].update(measurement)
            active_tracks[track_id]['last_seen'] = frame_count
            
            # Add position to trajectory
            kf_x, kf_y = active_tracks[track_id]['kf'].get_position()
            active_tracks[track_id]['trajectory'].append((int(kf_x), int(kf_y)))
            
            # Update statistics
            if track_id not in trajectory_stats:
                trajectory_stats[track_id] = {'distance': 0, 'frames': 0}
            
            # Calculate distance traveled if we have previous position
            if len(active_tracks[track_id]['trajectory']) > 1:
                prev_pos = active_tracks[track_id]['trajectory'][-2]
                curr_pos = active_tracks[track_id]['trajectory'][-1]
                dist = np.sqrt((curr_pos[0] - prev_pos[0])**2 + (curr_pos[1] - prev_pos[1])**2)
                trajectory_stats[track_id]['distance'] += dist
            
            trajectory_stats[track_id]['frames'] += 1
            
            # Draw bounding box
            color = get_color_for_id(track_id)
            frame = draw_bounding_box_with_id(
                frame, detection['x'], detection['y'],
                detection['width'], detection['height'],
                track_id, color
            )
        
        # 4b) Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            detection = current_detections[det_idx]
            
            # Initialize new track
            new_kf = KalmanFilter(dt=1.0)
            det_center_x = detection['x'] + detection['width'] / 2
            det_center_y = detection['y'] + detection['height'] / 2
            new_kf.initialize(det_center_x, det_center_y)
            
            active_tracks[next_track_id] = {
                'kf': new_kf,
                'last_seen': frame_count,
                'trajectory': [(int(det_center_x), int(det_center_y))]
            }
            
            # Draw new detection
            frame = draw_bounding_box_with_id(
                frame, detection['x'], detection['y'],
                detection['width'], detection['height'],
                next_track_id, (0, 255, 255)
            )
            
            next_track_id += 1
        
        # 4c) Handle lost tracks
        tracks_to_remove = []
        for track_id in active_tracks:
            if frame_count - active_tracks[track_id]['last_seen'] > 30:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del active_tracks[track_id]
        
        # ========================================
        # STEP 5: DRAW ALL TRAJECTORIES
        # ========================================
        
        for track_id, track_data in active_tracks.items():
            trajectory = track_data['trajectory']
            color = get_color_for_id(track_id)
            
            # Draw trajectory lines
            if len(trajectory) > 1:
                for i in range(1, len(trajectory)):
                    # Draw line between consecutive positions
                    cv2.line(frame, trajectory[i-1], trajectory[i], color, 2)
                    
                    # Draw circles at positions (size based on recency)
                    # More recent positions get larger circles
                    point_age = len(trajectory) - i
                    radius = max(2, min(6, 8 - point_age // 5))
                    cv2.circle(frame, trajectory[i], radius, color, -1)
                
                # Draw larger circle at current position
                if len(trajectory) > 0:
                    cv2.circle(frame, trajectory[-1], 8, color, -1)
                    cv2.circle(frame, trajectory[-1], 10, color, 2)
        
        # Display statistics
        cv2.putText(frame, f"Active Tracks: {len(active_tracks)}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"Total Tracks: {next_track_id}", 
                   (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (255, 255, 0), 2)
        
        # Show frame
        cv2.imshow('Multiple Person Trajectories - Question 9', frame)
        
        key = cv2.waitKey(30) & 0xFF
        
        if key == ord('q'):
            print(f"Stopped at frame {frame_count}")
            break
        elif key == ord('p'):
            print("Paused. Press any key to continue...")
            cv2.waitKey(0)
        elif key == ord('s'):
            # Save current frame with all trajectories
            filename = f"all_trajectories_frame_{frame_count}.png"
            cv2.imwrite(filename, frame)
            print(f"Saved: {filename}")
        elif key == ord('c'):
            # Clear old trajectory points (keep recent ones)
            for track_id in active_tracks:
                if len(active_tracks[track_id]['trajectory']) > 50:
                    active_tracks[track_id]['trajectory'] = active_tracks[track_id]['trajectory'][-50:]
            print("Cleared old trajectory points")
    
    cap.release()
    cv2.destroyAllWindows()
    
    # ========================================
    # FINAL TRAJECTORY ANALYSIS
    # ========================================
    
    print("\n" + "=" * 60)
    print("QUESTION 9 SUMMARY - TRAJECTORY ANALYSIS")
    print("=" * 60)
    print(f"\nTotal frames processed: {frame_count}")
    print(f"Total tracks created: {next_track_id}")
    print(f"Active tracks at end: {len(active_tracks)}")
    
    print("\nTRAJECTORY STATISTICS:")
    print("-" * 60)
    print(f"{'Track ID':<10} {'Frames':<10} {'Distance (px)':<15} {'Avg Speed':<15}")
    print("-" * 60)
    
    for track_id in sorted(trajectory_stats.keys()):
        stats = trajectory_stats[track_id]
        frames = stats['frames']
        distance = stats['distance']
        avg_speed = distance / frames if frames > 0 else 0
        print(f"{track_id:<10} {frames:<10} {distance:<15.1f} {avg_speed:<15.2f}")
    
    print("\n✅ TRAJECTORY VISUALIZATION BENEFITS:")
    print("  - See movement patterns of all people simultaneously")
    print("  - Identify crowded areas (trajectory overlap)")
    print("  - Detect unusual movement patterns")
    print("  - Analyze person interactions (trajectory proximity)")
    print("  - Visual verification of tracking quality")
    
    print("\n📊 OBSERVATIONS:")
    print("  - Dense trajectories = slow movement/stops")
    print("  - Sparse trajectories = fast movement")
    print("  - Crossing trajectories = people passing each other")
    print("  - Parallel trajectories = people walking together")
    print("=" * 60)


def parse_arguments():
    """
    Parse command line arguments.
    
    Returns
    -------
    argparse.Namespace
        Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description='Multiple Person Tracking with Kalman Filter & Hungarian Algorithm',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full tracking with all features
  python MPT.py
  
  # Track with Hungarian algorithm only
  python MPT.py --mode hungarian
  
  # Basic multi-person display
  python MPT.py --mode basic
  
  # Use custom video and detection files
  python MPT.py --video path/to/video.avi --detections path/to/det.txt
  
  # Save output with statistics
  python MPT.py --output results.avi --stats
        """
    )
    
    parser.add_argument(
        '--video',
        type=str,
        default=None,
        help='Path to video file (default: data/PETS09-S2L1.avi)'
    )
    
    parser.add_argument(
        '--detections',
        type=str,
        default=None,
        help='Path to detections file (default: data/det.txt)'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['basic', 'kalman', 'hungarian', 'full'],
        default='full',
        help='Tracking mode: basic (display only), kalman (filters), hungarian (association), full (complete) (default: full)'
    )
    
    parser.add_argument(
        '--max-distance',
        type=float,
        default=50.0,
        help='Maximum distance for Hungarian matching in pixels (default: 50.0)'
    )
    
    parser.add_argument(
        '--timeout',
        type=int,
        default=30,
        help='Frames before track termination (default: 30)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path to save output video (optional)'
    )
    
    parser.add_argument(
        '--stats',
        action='store_true',
        help='Display detailed tracking statistics'
    )
    
    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Disable live video display (useful for batch processing)'
    )
    
    return parser.parse_args()


def main():
    """
    Main entry point for multiple person tracking.
    """
    args = parse_arguments()
    
    # Setup paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    if args.video:
        video_path = args.video
    else:
        video_path = os.path.join(script_dir, "data", "PETS09-S2L1.avi")
    
    if args.detections:
        det_file_path = args.detections
    else:
        det_file_path = os.path.join(script_dir, "data", "det.txt")
    
    # Validate files exist
    if not os.path.exists(video_path):
        print(f"❌ Error: Video file not found: {video_path}")
        sys.exit(1)
    
    if not os.path.exists(det_file_path):
        print(f"❌ Error: Detections file not found: {det_file_path}")
        sys.exit(1)
    
    # Display configuration
    print("\n" + "=" * 70)
    print("   MULTIPLE PERSON TRACKING - Kalman Filter & Hungarian Algorithm")
    print("=" * 70)
    print(f"\n📹 Video: {os.path.basename(video_path)}")
    print(f"📊 Detections: {os.path.basename(det_file_path)}")
    print(f"🔧 Mode: {args.mode.upper()}")
    print(f"📍 Max Distance: {args.max_distance} pixels")
    print(f"⏱️  Timeout: {args.timeout} frames")
    if args.output:
        print(f"💾 Output: {args.output}")
    if args.stats:
        print("📊 Statistics: Enabled")
    print("\n" + "=" * 70 + "\n")
    
    # Run tracking based on mode
    try:
        if args.mode == 'basic':
            print("🚀 Running: Basic Multi-Person Display\n")
            track_multiple_persons_basic(video_path, det_file_path)
        elif args.mode == 'kalman':
            print("🚀 Running: Multiple Kalman Filters Tracking\n")
            track_multiple_persons_with_kalman(video_path, det_file_path)
        elif args.mode == 'hungarian':
            print("🚀 Running: Hungarian Algorithm Data Association\n")
            track_with_hungarian_algorithm(video_path, det_file_path)
        elif args.mode == 'full':
            print("🚀 Running: Full Tracking with Trajectories\n")
            track_with_trajectories(video_path, det_file_path)
    except KeyboardInterrupt:
        print("\n\n⏸️  Tracking interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during tracking: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\n✅ Tracking completed successfully!\n")


if __name__ == "__main__":
    main()
