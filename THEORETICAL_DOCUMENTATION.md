# ATELIER 6 - THEORETICAL DOCUMENTATION
## Multiple Person Tracking using Kalman Filter

**Student:** Ghassen Ben Hmida  
**Course:** INDP3-SIA - Smart Image Applications  
**Institution:** SUP'COM  
**Date:** December 5, 2025

---

## TABLE OF CONTENTS

1. [Kalman Filter Theory](#1-kalman-filter-theory)
2. [Hungarian Algorithm](#2-hungarian-algorithm)
3. [Multi-Object Tracking](#3-multi-object-tracking)
4. [Occlusion Handling](#4-occlusion-handling)
5. [Implementation Details](#5-implementation-details)

---

## 1. KALMAN FILTER THEORY

### 1.1 Introduction

The Kalman filter is an optimal recursive algorithm for estimating the state of a dynamic system from noisy measurements. It is widely used in tracking applications to smooth trajectories and predict future positions.

### 1.2 State Vector

For 2D position tracking, we use a 4-dimensional state vector:

```
x = [x, y, vx, vy]ᵀ
```

Where:
- `x, y` = Position coordinates (pixels)
- `vx, vy` = Velocity components (pixels/frame)

### 1.3 Motion Model (Constant Velocity)

The state transition matrix F implements a constant velocity model:

```
F = | 1  0  dt  0 |
    | 0  1  0  dt |
    | 0  0  1   0 |
    | 0  0  0   1 |
```

State prediction: `x̂(k) = F · x(k-1)`

This assumes:
- Position changes according to velocity: x(k) = x(k-1) + vx·dt
- Velocity remains constant: vx(k) = vx(k-1)

### 1.4 The Two-Step Process

#### Step 1: PREDICT
```
x̂(k|k-1) = F · x(k-1|k-1)
P̂(k|k-1) = F · P(k-1|k-1) · Fᵀ + Q
```

- Estimates next state based on motion model
- Increases uncertainty (P grows)
- **Does NOT require measurement**

#### Step 2: UPDATE
```
K(k) = P̂(k|k-1) · Hᵀ · (H · P̂(k|k-1) · Hᵀ + R)⁻¹
x(k|k) = x̂(k|k-1) + K(k) · (z(k) - H · x̂(k|k-1))
P(k|k) = (I - K(k) · H) · P̂(k|k-1)
```

- Corrects prediction using measurement
- Reduces uncertainty (P shrinks)
- **Requires measurement**

### 1.5 Key Matrices

**Q - Process Noise Covariance:**
- Represents uncertainty in motion model
- Higher Q = trust motion model less
- Typical value: Small diagonal matrix

**R - Measurement Noise Covariance:**
- Represents uncertainty in detections
- Higher R = trust measurements less
- Typical value: Based on detector accuracy

**P - State Covariance:**
- Represents current uncertainty
- Updated at each step
- Used to compute Kalman gain K

**H - Measurement Matrix:**
```
H = | 1  0  0  0 |
    | 0  1  0  0 |
```
Maps state to measurement space (we only measure x, y, not velocities)

### 1.6 Why Kalman Filter?

✅ **Advantages:**
- Optimal for linear systems with Gaussian noise
- Handles noisy measurements
- Provides smooth trajectories
- Predicts future positions
- Quantifies uncertainty

⚠️ **Limitations:**
- Assumes linear motion
- Assumes Gaussian noise
- Can't handle abrupt direction changes
- Requires tuning (Q, R matrices)

---

## 2. HUNGARIAN ALGORITHM

### 2.1 The Assignment Problem

**Problem:** Given N predictions and M detections, find the optimal assignment that minimizes total cost.

**Application in Tracking:**
- Predictions = Where we expect people to be (from Kalman)
- Detections = Where detector says people are
- Cost = Distance between prediction and detection
- Goal = Match predictions to detections optimally

### 2.2 Mathematical Formulation

Given a cost matrix C of size N×M:

```
C = | c₁₁  c₁₂  ...  c₁ₘ |
    | c₂₁  c₂₂  ...  c₂ₘ |
    | ...  ...  ...  ... |
    | cₙ₁  cₙ₂  ...  cₙₘ |
```

Find assignment matrix X where:
- X[i,j] = 1 if prediction i matched to detection j
- X[i,j] = 0 otherwise

Minimize: `Σᵢ Σⱼ C[i,j] · X[i,j]`

Subject to:
- Each prediction matched to at most one detection
- Each detection matched to at most one prediction

### 2.3 Algorithm Steps

**Step 1: Row Reduction**
- Subtract minimum value of each row from all elements in that row

**Step 2: Column Reduction**
- Subtract minimum value of each column from all elements in that column

**Step 3: Cover Zeros**
- Draw minimum number of lines to cover all zeros
- If number of lines = matrix size, go to Step 5
- Otherwise, go to Step 4

**Step 4: Create More Zeros**
- Find smallest uncovered element
- Subtract it from all uncovered elements
- Add it to all elements covered by two lines
- Return to Step 3

**Step 5: Optimal Assignment**
- Select zeros such that each row and column has exactly one selected zero
- This gives the optimal assignment

### 2.4 Example: 3×3 Cost Matrix

```
Original Cost Matrix:
     D1   D2   D3
P1 [ 10   19   8  ]
P2 [ 15   12   7  ]
P3 [ 12   9    11 ]

Step 1 - Row Reduction (subtract row minimum):
     D1   D2   D3
P1 [ 2    11   0  ]  (subtracted 8)
P2 [ 8    5    0  ]  (subtracted 7)
P3 [ 3    0    2  ]  (subtracted 9)

Step 2 - Column Reduction (subtract column minimum):
     D1   D2   D3
P1 [ 0    11   0  ]  (subtracted 2)
P2 [ 6    5    0  ]  (subtracted 0)
P3 [ 1    0    2  ]  (subtracted 0)

Optimal Assignment (select independent zeros):
P1 → D1 (cost = 10)
P2 → D3 (cost = 7)
P3 → D2 (cost = 9)
Total cost = 26 ✅ (minimum possible)
```

### 2.5 Implementation

In Python, we use: `scipy.optimize.linear_sum_assignment(cost_matrix)`

This returns:
- `row_indices`: Array of prediction indices
- `col_indices`: Array of matched detection indices

### 2.6 Cost Matrix Construction for Tracking

```python
def compute_cost_matrix(predictions, detections):
    N = len(predictions)
    M = len(detections)
    
    cost_matrix = np.zeros((N, M))
    
    for i, pred in enumerate(predictions):
        for j, det in enumerate(detections):
            # Euclidean distance
            dx = pred['x'] - (det['x'] + det['width']/2)
            dy = pred['y'] - (det['y'] + det['height']/2)
            cost_matrix[i, j] = np.sqrt(dx**2 + dy**2)
    
    return cost_matrix
```

### 2.7 Gating (Distance Threshold)

Not all matches are valid. We use a **maximum distance threshold**:

```python
if distance > max_distance:
    # Reject this match
    # Prediction becomes "unmatched"
    # Detection becomes "unmatched"
```

Typical threshold: 50-100 pixels (depends on video resolution and motion speed)

---

## 3. MULTI-OBJECT TRACKING

### 3.1 Tracking System Architecture

```
┌─────────────┐
│   Frame k   │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│ STEP 1: PREDICT │  (Kalman filter for all active tracks)
└────────┬────────┘
         │
         ▼
┌──────────────────┐
│ STEP 2: DETECT   │  (Get detections from det.txt)
└────────┬─────────┘
         │
         ▼
┌────────────────────────┐
│ STEP 3: ASSOCIATE      │  (Hungarian algorithm)
└────────┬───────────────┘
         │
         ├─── Matches ───────┐
         ├─── Unmatched Pred │
         └─── Unmatched Det ─┘
                │
                ▼
┌────────────────────────────────┐
│ STEP 4: UPDATE                 │
│  - Update matched tracks       │
│  - Create new tracks           │
│  - Terminate lost tracks       │
└────────────────────────────────┘
```

### 3.2 Track Management

**Track Structure:**
```python
track = {
    'id': unique_identifier,
    'kf': KalmanFilter(),
    'last_seen': frame_number,
    'trajectory': [(x1,y1), (x2,y2), ...],
    'color': (B, G, R)
}
```

**Track Lifecycle:**

1. **Initialization** (unmatched detection)
   - Create new track with unique ID
   - Initialize Kalman filter at detection position
   - Set last_seen = current frame

2. **Update** (successful match)
   - Kalman predict + update
   - Store position in trajectory
   - Update last_seen = current frame

3. **Prediction Only** (unmatched prediction)
   - Kalman predict only (no update)
   - Keep last_seen unchanged
   - Maintain track (hoping for future match)

4. **Termination** (too long without match)
   - If (current_frame - last_seen) > threshold
   - Delete track from active tracks
   - Typical threshold: 30 frames

### 3.3 Data Association Strategy

```python
# 1. Compute cost matrix
cost_matrix = compute_cost_matrix(predictions, detections)

# 2. Hungarian algorithm
row_ind, col_ind = linear_sum_assignment(cost_matrix)

# 3. Apply distance threshold (gating)
matches = []
unmatched_predictions = set(range(len(predictions)))
unmatched_detections = set(range(len(detections)))

for i, j in zip(row_ind, col_ind):
    if cost_matrix[i, j] < max_distance:
        matches.append((i, j))
        unmatched_predictions.discard(i)
        unmatched_detections.discard(j)

# 4. Handle results
for pred_idx, det_idx in matches:
    # Update track
    
for pred_idx in unmatched_predictions:
    # Predict only (possible occlusion)
    
for det_idx in unmatched_detections:
    # Create new track
```

---

## 4. OCCLUSION HANDLING

### 4.1 What is an Occlusion?

An **occlusion** occurs when:
- One person walks in front of another
- People overlap from camera's perspective
- A person is temporarily hidden by objects
- Detection algorithm fails to identify a person

**Result:** Missing detections in det.txt file

### 4.2 How Kalman Filter Handles Occlusions

During occlusion (no detection available):

1. **PREDICT step continues** normally
   - x̂(k) = F · x(k-1)
   - Estimates position based on velocity

2. **UPDATE step is skipped**
   - No measurement z(k) available
   - No correction to prediction

3. **Uncertainty increases**
   - P(k) = F · P(k-1) · Fᵀ + Q
   - Covariance grows over time

4. **Track maintained**
   - Track stays alive (not terminated immediately)
   - Gives time for detection to recover

### 4.3 Mathematical Behavior During Occlusion

**Normal Tracking (with detection):**
```
x(k) = F·x(k-1) + K·(z(k) - F·x(k-1))
      ↑           ↑
   Predict    Correction
```

**During Occlusion (without detection):**
```
x(k) = F·x(k-1)
      ↑
   Predict only
```

**Effect over time:**
- Frame 1 of occlusion: Small prediction error
- Frame 5 of occlusion: Growing error
- Frame 10 of occlusion: Large error (drift)
- Detection returns: Large correction via UPDATE step

### 4.4 Strengths of Kalman for Occlusions

✅ **1. Maintains Tracking During Short Occlusions**
- Prediction keeps track alive (1-10 frames)
- Works well for brief occlusions
- Example: Person walks behind pole momentarily

✅ **2. Smooth Trajectory Estimation**
- Uses velocity to predict future position
- Maintains reasonable estimates
- No jumps when detection returns

✅ **3. Graceful Degradation**
- Doesn't fail immediately
- Provides "best guess" based on motion history
- Gives time for detection to recover

✅ **4. Automatic Recovery**
- When detection returns, UPDATE re-engages
- Kalman gain adjusts prediction toward measurement
- Quickly converges back to accurate tracking

✅ **5. Probabilistic Framework**
- Covariance P tracks uncertainty
- Large P = low confidence (long occlusion)
- Can use P to decide when to terminate

### 4.5 Limitations of Kalman for Occlusions

❌ **1. Assumes Constant Velocity**
- Motion model: position += velocity × dt
- Fails if person changes direction during occlusion
- Can't predict sudden stops or turns

❌ **2. Accumulating Drift**
- Without updates, prediction error accumulates
- After long occlusion, position may be far from truth
- Linear motion assumption doesn't match real behavior

❌ **3. No Detection = No Correction**
- Can't learn about actual position during occlusion
- Prediction becomes less accurate over time
- Uncertainty grows unbounded (P → ∞)

❌ **4. Identity Switching Risk**
- When person re-appears, might match to wrong track
- Hungarian algorithm may associate incorrectly
- Especially if predicted position drifted far

❌ **5. Track Termination Needed**
- Can't maintain tracks indefinitely
- Need timeout threshold (e.g., 30 frames)
- Too short: lose valid tracks
- Too long: ghost tracks

### 4.6 Practical Example

**Scenario:** Person walking right at 5 px/frame, then changes direction during occlusion

```
Frames 1-10: Normal Tracking
  Predicted: (105, 100), (110, 100), (115, 100), ...
  Actual:    (105, 100), (110, 100), (115, 100), ...
  Error:     0 px ✅

Frames 11-15: OCCLUSION (person changes to velocity (3, 2))
  Frame 11:
    Predicted: (155, 100)  [Still assumes old velocity]
    Actual:    (153, 102)  [New velocity]
    Error:     2.8 px

  Frame 15:
    Predicted: (175, 100)
    Actual:    (165, 110)
    Error:     14.1 px ⚠️

Frame 16: Detection Returns
  Before UPDATE: (180, 100)
  After UPDATE:  (165, 110)  ✅ Corrected!
```

### 4.7 Occlusion Scenarios in PETS09-S2L1

**Scenario A: People Passing Each Other**
- One person in front of another
- Rear person occluded 1-5 frames
- **Kalman filter:** ✅ HANDLES WELL
- Prediction maintains position, quick recovery

**Scenario B: Group Walking Together**
- Multiple people overlapping
- Detection may miss some
- **Kalman filter:** ⚠️ PARTIAL SUCCESS
- Works if brief, struggles if prolonged

**Scenario C: Person Stops While Occluded**
- Occluded and changes motion
- Kalman predicts constant velocity
- **Kalman filter:** ❌ STRUGGLES
- Predicted position diverges

**Scenario D: Entering/Exiting Scene**
- Person leaves frame
- Kalman predicts outside frame
- **Kalman filter:** ⚠️ NEEDS TERMINATION
- Must detect out-of-bounds tracks

### 4.8 Performance Metrics

**Track Continuity:**
- % tracks maintained through short occlusions
- Higher = better

**Position Error:**
- Distance between predicted and actual
- Lower = better

**Identity Preservation:**
- % tracks maintaining correct ID
- Higher = better

**Recovery Time:**
- Frames needed to converge after occlusion
- Lower = faster recovery

### 4.9 Improvements for Better Occlusion Handling

1. **Adaptive Motion Models**
   - Different models for different behaviors
   - Detect velocity changes and adapt

2. **Appearance Features**
   - Add color histograms to state
   - Better re-identification

3. **Multi-Hypothesis Tracking**
   - Maintain multiple hypotheses per track
   - Hedge against uncertainty

4. **Interaction Models**
   - Model social forces (collision avoidance)
   - Predict based on nearby people

5. **Deep Learning**
   - Neural networks for motion prediction
   - Learn complex patterns from data

---

## 5. IMPLEMENTATION DETAILS

### 5.1 Kalman Filter Class

```python
class KalmanFilter:
    def __init__(self, dt=1.0):
        # State: [x, y, vx, vy]
        self.x = np.zeros(4)
        
        # State transition matrix
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        # Measurement matrix (observe only position)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        
        # Process noise
        self.Q = np.eye(4) * 0.1
        
        # Measurement noise
        self.R = np.eye(2) * 1.0
        
        # State covariance
        self.P = np.eye(4) * 1.0
    
    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
    
    def update(self, measurement):
        y = measurement - self.H @ self.x  # Innovation
        S = self.H @ self.P @ self.H.T + self.R  # Innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)  # Kalman gain
        
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
```

### 5.2 Hungarian Matching

```python
from scipy.optimize import linear_sum_assignment

def hungarian_matching(predictions, detections, max_distance=50):
    if len(predictions) == 0 or len(detections) == 0:
        return [], list(range(len(predictions))), list(range(len(detections)))
    
    # Build cost matrix
    cost_matrix = np.zeros((len(predictions), len(detections)))
    for i, pred in enumerate(predictions):
        for j, det in enumerate(detections):
            dx = pred['x'] - (det['x'] + det['width']/2)
            dy = pred['y'] - (det['y'] + det['height']/2)
            cost_matrix[i, j] = np.sqrt(dx**2 + dy**2)
    
    # Solve assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Apply gating
    matches = []
    unmatched_preds = set(range(len(predictions)))
    unmatched_dets = set(range(len(detections)))
    
    for i, j in zip(row_ind, col_ind):
        if cost_matrix[i, j] < max_distance:
            matches.append((i, j))
            unmatched_preds.discard(i)
            unmatched_dets.discard(j)
    
    return matches, list(unmatched_preds), list(unmatched_dets)
```

### 5.3 Complete Tracking Loop

```python
active_tracks = {}
next_track_id = 0

for frame_count in range(1, total_frames + 1):
    # PREDICT
    predictions = []
    for track_id, track in active_tracks.items():
        track['kf'].predict()
        x, y = track['kf'].get_position()
        predictions.append({'id': track_id, 'x': x, 'y': y})
    
    # DETECT
    detections = get_detections_for_frame(frame_count)
    
    # ASSOCIATE
    matches, unmatched_preds, unmatched_dets = hungarian_matching(
        predictions, detections, max_distance=50
    )
    
    # UPDATE
    # 1. Update matched tracks
    for pred_idx, det_idx in matches:
        track_id = predictions[pred_idx]['id']
        det = detections[det_idx]
        
        measurement = np.array([det['x'] + det['width']/2, 
                               det['y'] + det['height']/2])
        active_tracks[track_id]['kf'].update(measurement)
        active_tracks[track_id]['last_seen'] = frame_count
    
    # 2. Create new tracks
    for det_idx in unmatched_dets:
        det = detections[det_idx]
        new_kf = KalmanFilter()
        new_kf.initialize(det['x'] + det['width']/2, 
                         det['y'] + det['height']/2)
        
        active_tracks[next_track_id] = {
            'kf': new_kf,
            'last_seen': frame_count,
            'trajectory': []
        }
        next_track_id += 1
    
    # 3. Remove lost tracks
    to_remove = [tid for tid, track in active_tracks.items()
                 if frame_count - track['last_seen'] > 30]
    for tid in to_remove:
        del active_tracks[tid]
```

---

## CONCLUSION

This implementation combines three key components:

1. **Kalman Filter** - Handles noisy measurements and predictions
2. **Hungarian Algorithm** - Optimal data association
3. **Track Management** - Lifecycle handling

The system successfully tracks multiple people through:
- ✅ Short occlusions (1-10 frames)
- ✅ Entering/exiting scenes
- ✅ People passing each other
- ✅ Noisy detections

Challenges remain for:
- ⚠️ Long occlusions (>10 frames)
- ⚠️ Non-linear motion during occlusion
- ⚠️ Dense crowds with frequent overlaps

For improved performance, consider adding appearance models or deep learning-based tracking.

---

**Author:** Ghassen Ben Hmida  
**Date:** December 5, 2025  
**Course:** INDP3-SIA - SUP'COM
