"""
Single Person Tracking using Kalman Filter

A production-ready single-person tracker that uses Kalman filtering for
robust state estimation and trajectory visualization in video sequences.

Features:
- Real-time Kalman filter tracking
- Smooth trajectory visualization
- Prediction during occlusions
- Configurable tracking parameters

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


class KalmanFilter:
    """
    Kalman Filter for robust person tracking.
    
    Implements a 4-dimensional state space model:
    - State: [x, y, vx, vy] (position and velocity)
    - Measurement: [x, y] (position only)
    
    The filter operates in two phases:
    1. PREDICT: Extrapolate state using motion model
    2. UPDATE: Refine prediction with new measurement
    
    This provides smooth tracking even with noisy detections.
    """
    
    def __init__(self, dt=1.0):
        """
        Initialize Kalman Filter for tracking.
        
        Parameters
        ----------
        dt : float
            Time step between frames (default: 1.0)
        """
        
        self.dt = dt  # Time step
        
        # State vector: [x, y, vx, vy]
        # x, y = position
        # vx, vy = velocity
        self.state = np.zeros((4, 1))  # Initial state (4x1 vector)
        
        # State transition matrix (F)
        # Describes how state evolves: new_pos = old_pos + velocity * dt
        self.F = np.array([
            [1, 0, dt, 0],   # x_new = x_old + vx * dt
            [0, 1, 0, dt],   # y_new = y_old + vy * dt
            [0, 0, 1, 0],    # vx_new = vx_old (constant velocity)
            [0, 0, 0, 1]     # vy_new = vy_old (constant velocity)
        ])
        
        # Measurement matrix (H)
        # We only measure position (x, y), not velocity
        self.H = np.array([
            [1, 0, 0, 0],    # We measure x
            [0, 1, 0, 0]     # We measure y
        ])
        
        # Covariance matrix (P) - Uncertainty in our estimate
        # High values = high uncertainty
        self.P = np.eye(4) * 1000  # Initially very uncertain
        
        # Process noise covariance (Q)
        # How much we expect the model to be wrong
        # (people don't always move at constant velocity)
        self.Q = np.eye(4) * 0.1
        
        # Measurement noise covariance (R)
        # How much we trust the detector
        # Higher = less trust in measurements
        self.R = np.eye(2) * 10
        
    def predict(self):
        """
        STEP 1: PREDICT the next state
        
        Prediction equations:
        - state = F * state (where will the person be?)
        - P = F * P * F^T + Q (how uncertain are we?)
        
        Returns:
        --------
        numpy.ndarray
            Predicted state [x, y, vx, vy]
        """
        
        # Predict next state
        self.state = np.dot(self.F, self.state)
        
        # Predict covariance (uncertainty grows)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        
        return self.state
    
    def update(self, measurement):
        """
        STEP 2: UPDATE (correct) the prediction with measurement
        
        Parameters:
        -----------
        measurement : numpy.ndarray
            Observed position [x, y] from detector
        
        Update equations:
        - y = z - H*x (innovation: difference between measurement and prediction)
        - S = H*P*H^T + R (innovation covariance)
        - K = P*H^T*S^-1 (Kalman gain: how much to trust measurement vs prediction)
        - state = state + K*y (correct the prediction)
        - P = (I - K*H)*P (reduce uncertainty)
        """
        
        measurement = measurement.reshape(-1, 1)  # Make it a column vector
        
        # Innovation (measurement residual)
        # y = what we measured - what we predicted
        y = measurement - np.dot(self.H, self.state)
        
        # Innovation covariance
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        
        # Kalman Gain
        # K tells us how much to trust the measurement vs prediction
        # High K = trust measurement more
        # Low K = trust prediction more
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        
        # Update state estimate
        self.state = self.state + np.dot(K, y)
        
        # Update covariance (uncertainty decreases)
        I = np.eye(4)
        self.P = np.dot((I - np.dot(K, self.H)), self.P)
        
        return self.state
    
    def get_position(self):
        """
        Get current estimated position (x, y)
        
        Returns:
        --------
        tuple
            (x, y) position
        """
        return (self.state[0, 0], self.state[1, 0])
    
    def initialize(self, x, y):
        """
        Initialize the filter with first detection
        
        Parameters:
        -----------
        x, y : float
            Initial position
        """
        self.state = np.array([[x], [y], [0], [0]])  # Start with zero velocity


def load_detections(det_file_path):
    """
    Question 2 (Part A): Load detection data from det.txt file
    
    Parameters:
    -----------
    det_file_path : str
        Path to the det.txt file
    
    Returns:
    --------
    pandas.DataFrame
        DataFrame with columns: frame, id, x, y, width, height, confidence, ...
    
    Explanation:
    ------------
    The det.txt file contains detection results with format:
    frame_number, person_id, x, y, width, height, confidence, ...
    
    - frame: Frame number in the video
    - id: Person identifier (multiple people have different IDs)
    - x, y: Top-left corner coordinates of bounding box
    - width, height: Size of the bounding box
    - confidence: Detection confidence score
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
    print(f"\nFirst few detections:")
    print(detections.head(10))
    print("=" * 50)
    
    return detections


def get_person_detections(detections, person_id):
    """
    Question 2 (Part B): Extract detections for a single person
    
    Parameters:
    -----------
    detections : pandas.DataFrame
        All detection data
    person_id : int
        ID of the person to track
    
    Returns:
    --------
    pandas.DataFrame
        Detection data for only the specified person
    
    Explanation:
    ------------
    Since we want to track ONE person, we filter the detections
    to keep only those belonging to the selected person ID.
    """
    
    person_det = detections[detections['id'] == person_id].copy()
    person_det = person_det.sort_values('frame').reset_index(drop=True)
    
    print(f"\n" + "=" * 50)
    print(f"Person ID {person_id} - Detection Summary")
    print("=" * 50)
    print(f"Total frames with detections: {len(person_det)}")
    print(f"First frame: {person_det['frame'].min()}")
    print(f"Last frame: {person_det['frame'].max()}")
    print("=" * 50)
    
    return person_det


def draw_bounding_box(frame, x, y, width, height, person_id, color=(0, 255, 0)):
    """
    Question 2 (Part C): Draw bounding box around a person
    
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
        BGR color for the box (default: green)
    
    Explanation:
    ------------
    A bounding box is a rectangle that surrounds the detected person.
    - (x, y) is the top-left corner
    - (x+width, y+height) is the bottom-right corner
    
    We use cv2.rectangle() to draw the box and cv2.putText() to add the ID label.
    """
    
    # Convert to integers (pixel coordinates must be integers)
    x1, y1 = int(x), int(y)
    x2, y2 = int(x + width), int(y + height)
    
    # Draw rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    # Add person ID label above the box
    label = f"ID: {person_id}"
    cv2.putText(frame, label, (x1, y1 - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return frame


def read_video_sequence(video_path):
    """
    Question 1: Read images from the PETS09-S2L1 video sequence
    
    Parameters:
    -----------
    video_path : str
        Path to the video file (PETS09-S2L1.avi)
    
    Explanation:
    ------------
    - cv2.VideoCapture() opens the video file
    - cap.read() reads one frame at a time
    - We loop through all frames until the video ends
    - Each frame is an image (numpy array) that we can process
    """
    
    # Check if file exists first
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at: {video_path}")
        print(f"Current working directory: {os.getcwd()}")
        return
    
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    
    # Check if video opened successfully
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))  # Frames per second
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # Total number of frames
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  # Frame width
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # Frame height
    
    print("=" * 50)
    print("VIDEO PROPERTIES")
    print("=" * 50)
    print(f"Video path: {video_path}")
    print(f"FPS (Frames Per Second): {fps}")
    print(f"Total frames: {total_frames}")
    print(f"Resolution: {width}x{height}")
    print("=" * 50)
    
    frame_count = 0
    
    # Read and display frames
    while True:
        # Read one frame
        ret, frame = cap.read()
        
        # ret = True if frame was read successfully
        # frame = the actual image (numpy array)
        
        if not ret:
            print("End of video or cannot read frame")
            break
        
        frame_count += 1
        
        # Display current frame number on the frame
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                    1, (0, 255, 0), 2)
        
        # Show the frame in a window
        cv2.imshow('PETS09-S2L1 Video Sequence', frame)
        
        # Wait for key press:
        # - Press 'q' to quit
        # - Press 'p' to pause
        # - Any other key to go to next frame
        key = cv2.waitKey(30) & 0xFF  # Wait 30ms (approx 33 fps)
        
        if key == ord('q'):
            print(f"Stopped at frame {frame_count}")
            break
        elif key == ord('p'):
            print("Paused. Press any key to continue...")
            cv2.waitKey(0)  # Wait indefinitely until a key is pressed
    
    # Release the video capture object and close windows
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\nTotal frames processed: {frame_count}")


def track_single_person_with_detections(video_path, det_file_path, person_id):
    """
    Question 2: Track a single person using detections from det.txt
    
    Parameters:
    -----------
    video_path : str
        Path to video file
    det_file_path : str
        Path to det.txt file
    person_id : int
        ID of person to track
    
    Explanation:
    ------------
    This function combines:
    1. Reading the video frame by frame
    2. Loading detection data for the selected person
    3. Drawing bounding boxes around the person in each frame
    """
    
    # Load all detections
    detections = load_detections(det_file_path)
    
    # Get detections for the specific person
    person_detections = get_person_detections(detections, person_id)
    
    # Create a dictionary for fast lookup: {frame_number: detection_data}
    det_dict = {}
    for _, row in person_detections.iterrows():
        det_dict[int(row['frame'])] = {
            'x': row['x'],
            'y': row['y'],
            'width': row['width'],
            'height': row['height']
        }
    
    # Open video
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at: {video_path}")
        return
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print("\n" + "=" * 50)
    print(f"Tracking Person ID: {person_id}")
    print("=" * 50)
    print("Controls:")
    print("  - Press 'q' to quit")
    print("  - Press 'p' to pause")
    print("  - Press SPACE for next frame")
    print("=" * 50 + "\n")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frame_count += 1
        
        # Display frame number
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                    1, (255, 255, 255), 2)
        
        # Check if we have a detection for this frame
        if frame_count in det_dict:
            det = det_dict[frame_count]
            frame = draw_bounding_box(frame, det['x'], det['y'], 
                                     det['width'], det['height'], 
                                     person_id, color=(0, 255, 0))
            
            # Display detection status
            cv2.putText(frame, "DETECTED", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            # No detection in this frame
            cv2.putText(frame, "NO DETECTION", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Show frame
        cv2.imshow('Single Person Tracking - Question 2', frame)
        
        # Wait for key press
        key = cv2.waitKey(30) & 0xFF
        
        if key == ord('q'):
            print(f"Stopped at frame {frame_count}")
            break
        elif key == ord('p'):
            print("Paused. Press any key to continue...")
            cv2.waitKey(0)
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\nTracking completed!")
    print(f"Total frames: {frame_count}")
    print(f"Frames with detections: {len(det_dict)}")


def track_with_kalman_filter(video_path, det_file_path, person_id):
    """
    Question 3: Track a single person using Kalman Filter
    
    Parameters:
    -----------
    video_path : str
        Path to video file
    det_file_path : str
        Path to det.txt file
    person_id : int
        ID of person to track
    
    Explanation:
    ------------
    The Kalman Filter provides:
    1. Smooth tracking by predicting movement
    2. Better handling of missing detections
    3. Noise reduction in measurements
    
    Process for each frame:
    - If detection exists: PREDICT → UPDATE with detection
    - If no detection: Only PREDICT (use prediction as position)
    """
    
    # Load detections
    detections = load_detections(det_file_path)
    person_detections = get_person_detections(detections, person_id)
    
    # Create detection dictionary
    det_dict = {}
    for _, row in person_detections.iterrows():
        det_dict[int(row['frame'])] = {
            'x': row['x'],
            'y': row['y'],
            'width': row['width'],
            'height': row['height']
        }
    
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
    
    print("\n" + "=" * 50)
    print(f"Tracking Person ID {person_id} with Kalman Filter")
    print("=" * 50)
    print("Legend:")
    print("  GREEN box = Detection from det.txt")
    print("  BLUE box = Kalman Filter prediction")
    print("  RED cross = Kalman Filter estimated position")
    print("\nControls:")
    print("  - Press 'q' to quit")
    print("  - Press 'p' to pause")
    print("=" * 50 + "\n")
    
    # Initialize Kalman Filter
    kf = KalmanFilter(dt=1.0)
    initialized = False
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frame_count += 1
        
        # Display frame number
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, (255, 255, 255), 2)
        
        # Check if we have a detection
        if frame_count in det_dict:
            det = det_dict[frame_count]
            
            # Calculate center of bounding box
            center_x = det['x'] + det['width'] / 2
            center_y = det['y'] + det['height'] / 2
            
            # Initialize Kalman filter with first detection
            if not initialized:
                kf.initialize(center_x, center_y)
                initialized = True
                print(f"Kalman Filter initialized at frame {frame_count}")
                print(f"Initial position: ({center_x:.1f}, {center_y:.1f})")
            
            # STEP 1: PREDICT
            kf.predict()
            
            # STEP 2: UPDATE with measurement
            measurement = np.array([center_x, center_y])
            kf.update(measurement)
            
            # Draw detection bounding box (GREEN)
            draw_bounding_box(frame, det['x'], det['y'], 
                            det['width'], det['height'], 
                            person_id, color=(0, 255, 0))
            
            cv2.putText(frame, "DETECTED + KALMAN", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
        else:
            # No detection - only use Kalman prediction
            if initialized:
                # PREDICT only
                kf.predict()
                
                cv2.putText(frame, "KALMAN PREDICTION ONLY", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            else:
                cv2.putText(frame, "WAITING FOR FIRST DETECTION", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Draw Kalman filter estimated position (RED cross)
        if initialized:
            kf_x, kf_y = kf.get_position()
            kf_x, kf_y = int(kf_x), int(kf_y)
            
            # Draw cross marker
            cv2.drawMarker(frame, (kf_x, kf_y), (0, 0, 255), 
                          cv2.MARKER_CROSS, 20, 2)
            
            # Draw predicted bounding box (BLUE)
            # Use same size as detection or default size
            if frame_count in det_dict:
                pred_width = det_dict[frame_count]['width']
                pred_height = det_dict[frame_count]['height']
            else:
                pred_width, pred_height = 30, 75  # Default size
            
            pred_x = kf_x - pred_width / 2
            pred_y = kf_y - pred_height / 2
            
            cv2.rectangle(frame, 
                         (int(pred_x), int(pred_y)), 
                         (int(pred_x + pred_width), int(pred_y + pred_height)), 
                         (255, 0, 0), 2)
            
            cv2.putText(frame, f"Kalman: ({kf_x}, {kf_y})", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (0, 0, 255), 1)
        
        # Show frame
        cv2.imshow('Kalman Filter Tracking - Question 3', frame)
        
        key = cv2.waitKey(30) & 0xFF
        
        if key == ord('q'):
            print(f"Stopped at frame {frame_count}")
            break
        elif key == ord('p'):
            print("Paused. Press any key to continue...")
            cv2.waitKey(0)
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\nKalman Filter Tracking completed!")
    print(f"Total frames processed: {frame_count}")


def track_with_trajectory(video_path, det_file_path, person_id):
    """
    Question 4: Track person with Kalman Filter and draw trajectory
    
    Parameters:
    -----------
    video_path : str
        Path to video file
    det_file_path : str
        Path to det.txt file
    person_id : int
        ID of person to track
    
    Explanation:
    ------------
    Trajectory = The complete path the person takes through the scene
    
    We store all positions over time and:
    1. Draw lines connecting consecutive positions (the path)
    2. Show both detection trajectory (green) and Kalman trajectory (blue)
    3. Visualize movement patterns
    
    This helps us understand:
    - How the person moved through the scene
    - How smooth the Kalman filter makes the tracking
    - Where the person spent more time (trajectory density)
    """
    
    # Load detections
    detections = load_detections(det_file_path)
    person_detections = get_person_detections(detections, person_id)
    
    # Create detection dictionary
    det_dict = {}
    for _, row in person_detections.iterrows():
        det_dict[int(row['frame'])] = {
            'x': row['x'],
            'y': row['y'],
            'width': row['width'],
            'height': row['height']
        }
    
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
    
    print("\n" + "=" * 50)
    print(f"Question 4: Trajectory Tracking - Person ID {person_id}")
    print("=" * 50)
    print("Legend:")
    print("  GREEN line = Detection trajectory (from det.txt)")
    print("  BLUE line = Kalman Filter trajectory (smooth)")
    print("  GREEN box = Current detection")
    print("  BLUE box = Kalman prediction")
    print("  Circles = Past positions (larger = more recent)")
    print("\nControls:")
    print("  - Press 'q' to quit")
    print("  - Press 'p' to pause")
    print("  - Press 's' to save trajectory image")
    print("=" * 50 + "\n")
    
    # Initialize Kalman Filter
    kf = KalmanFilter(dt=1.0)
    initialized = False
    
    # Store trajectories
    detection_trajectory = []  # List of (x, y) from detections
    kalman_trajectory = []     # List of (x, y) from Kalman filter
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frame_count += 1
        
        # Display frame info
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, (255, 255, 255), 2)
        
        # Check if we have a detection
        if frame_count in det_dict:
            det = det_dict[frame_count]
            
            # Calculate center of bounding box
            center_x = det['x'] + det['width'] / 2
            center_y = det['y'] + det['height'] / 2
            
            # Add to detection trajectory
            detection_trajectory.append((int(center_x), int(center_y)))
            
            # Initialize Kalman filter with first detection
            if not initialized:
                kf.initialize(center_x, center_y)
                initialized = True
                print(f"Tracking started at frame {frame_count}")
            
            # Kalman: Predict and Update
            kf.predict()
            measurement = np.array([center_x, center_y])
            kf.update(measurement)
            
            # Draw detection box (GREEN)
            draw_bounding_box(frame, det['x'], det['y'], 
                            det['width'], det['height'], 
                            person_id, color=(0, 255, 0))
            
        else:
            # No detection - only predict with Kalman
            if initialized:
                kf.predict()
        
        # Get Kalman position and add to trajectory
        if initialized:
            kf_x, kf_y = kf.get_position()
            kalman_trajectory.append((int(kf_x), int(kf_y)))
            
            # Draw Kalman box (BLUE)
            pred_width, pred_height = 30, 75
            pred_x = int(kf_x - pred_width / 2)
            pred_y = int(kf_y - pred_height / 2)
            
            cv2.rectangle(frame, 
                         (pred_x, pred_y), 
                         (pred_x + pred_width, pred_y + pred_height), 
                         (255, 0, 0), 2)
            
            # Draw Kalman center
            cv2.drawMarker(frame, (int(kf_x), int(kf_y)), (0, 0, 255), 
                          cv2.MARKER_CROSS, 15, 2)
        
        # ========================================
        # DRAW TRAJECTORIES
        # ========================================
        
        # Draw detection trajectory (GREEN line)
        if len(detection_trajectory) > 1:
            for i in range(1, len(detection_trajectory)):
                # Draw line between consecutive positions
                cv2.line(frame, 
                        detection_trajectory[i-1], 
                        detection_trajectory[i], 
                        (0, 255, 0), 2)
                
                # Draw circles at positions (size decreases for older positions)
                # More recent = larger circle
                point_age = len(detection_trajectory) - i
                radius = max(2, 8 - point_age // 10)
                cv2.circle(frame, detection_trajectory[i], 
                          radius, (0, 255, 0), -1)
        
        # Draw Kalman trajectory (BLUE line)
        if len(kalman_trajectory) > 1:
            for i in range(1, len(kalman_trajectory)):
                cv2.line(frame, 
                        kalman_trajectory[i-1], 
                        kalman_trajectory[i], 
                        (255, 0, 0), 2)
                
                # Draw circles
                point_age = len(kalman_trajectory) - i
                radius = max(2, 8 - point_age // 10)
                cv2.circle(frame, kalman_trajectory[i], 
                          radius, (255, 0, 0), -1)
        
        # Display trajectory statistics
        cv2.putText(frame, f"Detection points: {len(detection_trajectory)}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, (0, 255, 0), 1)
        cv2.putText(frame, f"Kalman points: {len(kalman_trajectory)}", 
                   (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, (255, 0, 0), 1)
        
        # Show frame
        cv2.imshow('Trajectory Tracking - Question 4', frame)
        
        key = cv2.waitKey(30) & 0xFF
        
        if key == ord('q'):
            print(f"Stopped at frame {frame_count}")
            break
        elif key == ord('p'):
            print("Paused. Press any key to continue...")
            cv2.waitKey(0)
        elif key == ord('s'):
            # Save current frame with trajectories
            filename = f"trajectory_person_{person_id}_frame_{frame_count}.png"
            cv2.imwrite(filename, frame)
            print(f"Saved trajectory image: {filename}")
    
    cap.release()
    cv2.destroyAllWindows()
    
    # ========================================
    # FINAL TRAJECTORY ANALYSIS & COMMENTS
    # ========================================
    
    print("\n" + "=" * 60)
    print("TRAJECTORY ANALYSIS - COMMENTS")
    print("=" * 60)
    
    print(f"\n1. TRACKING STATISTICS:")
    print(f"   - Total frames processed: {frame_count}")
    print(f"   - Detection trajectory points: {len(detection_trajectory)}")
    print(f"   - Kalman trajectory points: {len(kalman_trajectory)}")
    print(f"   - Detection rate: {len(detection_trajectory)/frame_count*100:.1f}%")
    
    if len(detection_trajectory) > 1:
        # Calculate total distance traveled
        det_distance = 0
        for i in range(1, len(detection_trajectory)):
            dx = detection_trajectory[i][0] - detection_trajectory[i-1][0]
            dy = detection_trajectory[i][1] - detection_trajectory[i-1][1]
            det_distance += np.sqrt(dx**2 + dy**2)
        
        print(f"\n2. MOVEMENT ANALYSIS:")
        print(f"   - Total distance (detection): {det_distance:.1f} pixels")
        print(f"   - Average speed: {det_distance/len(detection_trajectory):.2f} pixels/frame")
        
        # Start and end positions
        start_pos = detection_trajectory[0]
        end_pos = detection_trajectory[-1]
        print(f"\n3. POSITION:")
        print(f"   - Start: {start_pos}")
        print(f"   - End: {end_pos}")
        print(f"   - Net displacement: {np.sqrt((end_pos[0]-start_pos[0])**2 + (end_pos[1]-start_pos[1])**2):.1f} pixels")
    
    print(f"\n4. KALMAN FILTER PERFORMANCE:")
    print(f"   - The Kalman filter provides smooth trajectory estimation")
    print(f"   - It continues tracking even when detections are missing")
    print(f"   - Blue trajectory (Kalman) is smoother than green (raw detections)")
    
    print(f"\n5. OBSERVATIONS:")
    print(f"   - The person's movement pattern can be clearly visualized")
    print(f"   - Trajectory shows the path taken through the scene")
    print(f"   - Dense trajectory areas indicate slower movement or stops")
    print(f"   - Sparse areas indicate faster movement")
    
    print("\n" + "=" * 60)


def parse_arguments():
    """
    Parse command line arguments.
    
    Returns
    -------
    argparse.Namespace
        Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description='Single Person Tracking with Kalman Filter',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Track person ID 9 with full trajectory
  python SPT.py --person-id 9
  
  # Track with basic display only
  python SPT.py --person-id 5 --mode basic
  
  # Use custom video and detection files
  python SPT.py --video path/to/video.avi --detections path/to/det.txt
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
        '--person-id',
        type=int,
        default=9,
        help='ID of person to track (default: 9)'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['basic', 'detect', 'kalman', 'trajectory'],
        default='trajectory',
        help='Tracking mode: basic (video only), detect (with boxes), kalman (filter), trajectory (full) (default: trajectory)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path to save output video (optional)'
    )
    
    return parser.parse_args()


def main():
    """
    Main entry point for single person tracking.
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
    print("\n" + "=" * 60)
    print("   SINGLE PERSON TRACKING - Kalman Filter")
    print("=" * 60)
    print(f"\n📹 Video: {os.path.basename(video_path)}")
    print(f"📊 Detections: {os.path.basename(det_file_path)}")
    print(f"🎯 Target Person ID: {args.person_id}")
    print(f"🔧 Mode: {args.mode.upper()}")
    if args.output:
        print(f"💾 Output: {args.output}")
    print("\n" + "=" * 60 + "\n")
    
    # Run tracking based on mode
    try:
        if args.mode == 'basic':
            read_video_sequence(video_path)
        elif args.mode == 'detect':
            track_single_person_with_detections(video_path, det_file_path, args.person_id)
        elif args.mode == 'kalman':
            track_with_kalman_filter(video_path, det_file_path, args.person_id)
        elif args.mode == 'trajectory':
            track_with_trajectory(video_path, det_file_path, args.person_id)
    except KeyboardInterrupt:
        print("\n\n⏸️  Tracking interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during tracking: {e}")
        sys.exit(1)
    
    print("\n✅ Tracking completed successfully!\n")


if __name__ == "__main__":
    main()
