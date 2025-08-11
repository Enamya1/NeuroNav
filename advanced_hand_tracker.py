import cv2
import numpy as np
import math
import time
import json
from datetime import datetime
from mouse_controller import MouseController

class AdvancedHandTracker:
    def __init__(self):
        # Hand detection parameters
        self.min_contour_area = 2000
        self.max_contour_area = 100000
        
        # Skin color detection parameters (HSV)
        self.lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        self.upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        
        # Alternative skin range for different lighting
        self.lower_skin2 = np.array([0, 40, 60], dtype=np.uint8)
        self.upper_skin2 = np.array([25, 255, 255], dtype=np.uint8)
        
        # Finger detection parameters
        self.finger_angle_threshold = 60  # degrees
        self.finger_length_ratio = 0.6
        
        # Tracking history
        self.hand_positions = []
        self.finger_positions = []
        self.max_history = 15
        
        # Gesture detection
        self.gesture_history = []
        self.gesture_buffer_size = 8
        
        # Data logging
        self.log_data = []
        self.enable_logging = False
        
        # Calibration
        self.calibration_frames = 0
        self.background_frames = []
        self.is_calibrated = False
        
        # Face detection parameters
        self.face_detection_enabled = True
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.face_regions = []
        self.face_scale_factor = 1.1
        self.face_min_neighbors = 5
        self.face_min_size = (30, 30)
        
        # Mouse controller
        self.mouse_controller = MouseController(smoothing_factor=0.3)
        self.mouse_control_enabled = False
        
    def calibrate_background(self, frame, num_frames=30):
        """Calibrate background for better hand detection"""
        if self.calibration_frames < num_frames:
            self.background_frames.append(frame.copy())
            self.calibration_frames += 1
            return False
        
        if not self.is_calibrated:
            # Calculate average background
            self.background = np.mean(self.background_frames, axis=0).astype(np.uint8)
            self.is_calibrated = True
            print("Background calibration complete!")
        
        return True
    
    def detect_faces(self, frame):
        """Detect faces in the frame to avoid false hand detection"""
        if not self.face_detection_enabled:
            self.face_regions = []
            return
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.face_scale_factor,
            minNeighbors=self.face_min_neighbors,
            minSize=self.face_min_size
        )
        
        # Store face regions with some padding
        self.face_regions = []
        for (x, y, w, h) in faces:
            # Add padding around face region
            padding = 20
            x_pad = max(0, x - padding)
            y_pad = max(0, y - padding)
            w_pad = min(frame.shape[1] - x_pad, w + 2 * padding)
            h_pad = min(frame.shape[0] - y_pad, h + 2 * padding)
            self.face_regions.append((x_pad, y_pad, w_pad, h_pad))
    
    def is_in_face_region(self, contour):
        """Check if a contour overlaps with any face region"""
        if not self.face_detection_enabled or not self.face_regions:
            return False
            
        # Get bounding box of contour
        x, y, w, h = cv2.boundingRect(contour)
        contour_center = (x + w // 2, y + h // 2)
        
        # Check if contour center is in any face region
        for (fx, fy, fw, fh) in self.face_regions:
            if (fx <= contour_center[0] <= fx + fw and 
                fy <= contour_center[1] <= fy + fh):
                return True
        return False
    
    def detect_skin_advanced(self, frame):
        """Advanced skin detection with multiple methods"""
        # Convert to different color spaces
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        
        # HSV-based skin detection
        mask1 = cv2.inRange(hsv, self.lower_skin, self.upper_skin)
        mask2 = cv2.inRange(hsv, self.lower_skin2, self.upper_skin2)
        hsv_mask = cv2.bitwise_or(mask1, mask2)
        
        # YCrCb-based skin detection
        lower_ycrcb = np.array([0, 133, 77], dtype=np.uint8)
        upper_ycrcb = np.array([255, 173, 127], dtype=np.uint8)
        ycrcb_mask = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)
        
        # Combine masks
        combined_mask = cv2.bitwise_and(hsv_mask, ycrcb_mask)
        
        # Apply morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        
        # Apply Gaussian blur
        combined_mask = cv2.GaussianBlur(combined_mask, (5, 5), 0)
        
        return combined_mask
    
    def find_hand_contours_advanced(self, mask):
        """Advanced contour detection with filtering"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter and score contours
        hand_candidates = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if self.min_contour_area < area < self.max_contour_area:
                # Check if contour is in face region
                if self.is_in_face_region(contour):
                    continue
                # Calculate additional features for scoring
                perimeter = cv2.arcLength(contour, True)
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                
                # Solidity (how solid the shape is)
                solidity = area / hull_area if hull_area > 0 else 0
                
                # Aspect ratio
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h if h > 0 else 0
                
                # Extent (ratio of contour area to bounding rectangle area)
                extent = area / (w * h) if (w * h) > 0 else 0
                
                # Score based on hand-like properties
                score = 0
                if 0.3 < solidity < 0.95:  # Hands are not too solid due to fingers
                    score += 1
                if 0.4 < aspect_ratio < 2.5:  # Reasonable aspect ratio
                    score += 1
                if 0.3 < extent < 0.8:  # Good extent
                    score += 1
                if area > 5000:  # Prefer larger contours
                    score += 1
                
                hand_candidates.append({
                    'contour': contour,
                    'area': area,
                    'score': score,
                    'solidity': solidity,
                    'aspect_ratio': aspect_ratio,
                    'extent': extent
                })
        
        # Sort by score and area
        hand_candidates.sort(key=lambda x: (x['score'], x['area']), reverse=True)
        
        # Return top candidates
        return [candidate['contour'] for candidate in hand_candidates[:2]]
    
    def find_fingertips_advanced(self, contour, center):
        """Advanced fingertip detection using multiple methods"""
        # Method 1: Convex hull analysis
        hull = cv2.convexHull(contour, returnPoints=True)
        hull_indices = cv2.convexHull(contour, returnPoints=False)
        
        if len(hull_indices) < 4:
            return []
        
        # Find convexity defects
        defects = cv2.convexityDefects(contour, hull_indices)
        
        fingertips = []
        
        if defects is not None:
            for i in range(defects.shape[0]):
                s, e, f, d = defects[i, 0]
                start = tuple(contour[s][0])
                end = tuple(contour[e][0])
                far = tuple(contour[f][0])
                
                # Calculate distances
                dist_start = math.sqrt((start[0] - center[0])**2 + (start[1] - center[1])**2)
                dist_end = math.sqrt((end[0] - center[0])**2 + (end[1] - center[1])**2)
                dist_far = math.sqrt((far[0] - center[0])**2 + (far[1] - center[1])**2)
                
                # Check if points could be fingertips
                if (dist_start > dist_far * 1.2 and 
                    dist_start > 30 and 
                    start[1] < center[1] + 50):  # Above or near center
                    fingertips.append(start)
                
                if (dist_end > dist_far * 1.2 and 
                    dist_end > 30 and 
                    end[1] < center[1] + 50):  # Above or near center
                    fingertips.append(end)
        
        # Method 2: Distance-based detection from hull
        hull_points = [tuple(point[0]) for point in hull]
        center_distances = []
        
        for point in hull_points:
            dist = math.sqrt((point[0] - center[0])**2 + (point[1] - center[1])**2)
            center_distances.append((point, dist))
        
        # Sort by distance and take points that are local maxima
        center_distances.sort(key=lambda x: x[1], reverse=True)
        
        for point, dist in center_distances[:8]:  # Check top 8 distant points
            # Check if it's a local maximum
            is_local_max = True
            for other_point, other_dist in center_distances:
                if point != other_point:
                    point_dist = math.sqrt((point[0] - other_point[0])**2 + (point[1] - other_point[1])**2)
                    if point_dist < 40 and other_dist > dist:
                        is_local_max = False
                        break
            
            if is_local_max and point[1] < center[1] + 80:  # Not too far below center
                fingertips.append(point)
        
        # Remove duplicates and nearby points
        filtered_fingertips = []
        for tip in fingertips:
            is_duplicate = False
            for existing_tip in filtered_fingertips:
                dist = math.sqrt((tip[0] - existing_tip[0])**2 + (tip[1] - existing_tip[1])**2)
                if dist < 30:  # Too close to existing fingertip
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered_fingertips.append(tip)
        
        # Sort fingertips by x-coordinate (left to right)
        filtered_fingertips.sort(key=lambda x: x[0])
        
        # Limit to 5 fingertips maximum
        return filtered_fingertips[:5]
    
    def calculate_finger_angles(self, fingertips, center):
        """Calculate angles of fingers relative to hand center"""
        angles = []
        
        for tip in fingertips:
            # Calculate angle from center to fingertip
            dx = tip[0] - center[0]
            dy = tip[1] - center[1]
            angle = math.degrees(math.atan2(dy, dx))
            
            # Normalize angle to 0-360 degrees
            if angle < 0:
                angle += 360
            
            angles.append(angle)
        
        return angles
    
    def identify_fingers(self, fingertips, angles, center):
        """Identify which finger each fingertip represents"""
        if not fingertips:
            return {}
        
        finger_map = {}
        
        # Sort fingertips by x-coordinate (left to right)
        sorted_tips = sorted(zip(fingertips, angles), key=lambda x: x[0][0])
        
        finger_names = ['thumb', 'index', 'middle', 'ring', 'pinky']
        
        for i, (tip, angle) in enumerate(sorted_tips):
            if i < len(finger_names):
                finger_map[finger_names[i]] = {
                    'position': tip,
                    'angle': angle,
                    'distance_from_center': math.sqrt((tip[0] - center[0])**2 + (tip[1] - center[1])**2)
                }
        
        return finger_map
    
    def detect_gestures_advanced(self, hand_data):
        """Advanced gesture detection"""
        gestures = []
        
        for hand in hand_data:
            fingertips = hand['fingertips']
            finger_map = hand.get('finger_map', {})
            area = hand['area']
            
            finger_count = len(fingertips)
            
            # Basic finger counting
            if finger_count == 0:
                gestures.append('fist')
            elif finger_count == 1:
                gestures.append('pointing')
            elif finger_count == 2:
                # Check if it's peace sign or pointing with two fingers
                if len(finger_map) >= 2:
                    fingers = list(finger_map.keys())
                    if 'index' in fingers and 'middle' in fingers:
                        gestures.append('peace_sign')
                    else:
                        gestures.append('two_fingers')
                else:
                    gestures.append('two_fingers')
            elif finger_count == 3:
                gestures.append('three_fingers')
            elif finger_count == 4:
                gestures.append('four_fingers')
            elif finger_count >= 5:
                gestures.append('open_palm')
            
            # Thumbs up detection
            if 'thumb' in finger_map and finger_count == 1:
                thumb_angle = finger_map['thumb']['angle']
                if 200 < thumb_angle < 340:  # Thumb pointing up
                    gestures[-1] = 'thumbs_up'
            
            # OK sign detection (thumb and index forming circle)
            if finger_count == 3 and 'thumb' in finger_map and 'index' in finger_map:
                thumb_pos = finger_map['thumb']['position']
                index_pos = finger_map['index']['position']
                distance = math.sqrt((thumb_pos[0] - index_pos[0])**2 + (thumb_pos[1] - index_pos[1])**2)
                if distance < 40:
                    gestures[-1] = 'ok_sign'
        
        return gestures
    
    def log_hand_data(self, hand_data, gestures, timestamp):
        """Log hand tracking data"""
        if not self.enable_logging:
            return
        
        log_entry = {
            'timestamp': timestamp,
            'hand_count': len(hand_data),
            'gestures': gestures,
            'hands': []
        }
        
        for i, hand in enumerate(hand_data):
            hand_entry = {
                'hand_id': i,
                'center': hand['center'],
                'area': hand['area'],
                'fingertip_count': len(hand['fingertips']),
                'fingertips': hand['fingertips'],
                'finger_map': hand.get('finger_map', {})
            }
            log_entry['hands'].append(hand_entry)
        
        self.log_data.append(log_entry)
    
    def save_log_data(self, filename=None):
        """Save logged data to JSON file"""
        if not self.log_data:
            print("No data to save")
            return
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"hand_tracking_data_{timestamp}.json"
        
        try:
            with open(filename, 'w') as f:
                json.dump(self.log_data, f, indent=2)
            print(f"Data saved to {filename}")
        except Exception as e:
            print(f"Error saving data: {e}")
    
    def draw_advanced_analysis(self, frame, hand_data, gestures):
        """Draw comprehensive hand analysis"""
        for i, hand in enumerate(hand_data):
            # Draw contour
            cv2.drawContours(frame, [hand['contour']], -1, (0, 255, 0), 2)
            
            # Draw bounding rectangle
            x, y, w, h = hand['bounding_rect']
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 1)
            
            # Draw center
            center = hand['center']
            cv2.circle(frame, center, 8, (255, 0, 0), -1)
            
            # Draw convex hull
            if hand.get('hull') is not None:
                cv2.drawContours(frame, [hand['hull']], -1, (0, 0, 255), 1)
            
            # Draw fingertips with labels
            finger_map = hand.get('finger_map', {})
            for finger_name, finger_data in finger_map.items():
                pos = finger_data['position']
                cv2.circle(frame, pos, 6, (0, 255, 255), -1)
                cv2.putText(frame, finger_name[:3], (pos[0] + 10, pos[1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                
                # Draw line from center to fingertip
                cv2.line(frame, center, pos, (255, 255, 0), 1)
            
            # Draw unlabeled fingertips
            for j, tip in enumerate(hand['fingertips']):
                if not any(finger_data['position'] == tip for finger_data in finger_map.values()):
                    cv2.circle(frame, tip, 4, (255, 255, 255), -1)
                    cv2.putText(frame, str(j+1), (tip[0] + 8, tip[1]),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
            
            # Draw hand information
            info_y = y - 40
            cv2.putText(frame, f'Hand {i+1}', (x, info_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f'Area: {hand["area"]:.0f}', (x, info_y + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(frame, f'Fingers: {len(hand["fingertips"])}', (x, info_y + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Draw face regions
        if self.face_detection_enabled and self.face_regions:
            for (x, y, w, h) in self.face_regions:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 255), 2)
                cv2.putText(frame, 'FACE EXCLUDED', (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        
        # Display mouse control status
        cv2.putText(frame, f"Mouse Control: {'ON' if self.mouse_control_enabled else 'OFF'}", 
                   (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw mouse control area if enabled
        if self.mouse_control_enabled:
            self.mouse_controller.draw_control_area(frame)
        
        # Draw gestures
        if gestures:
            y_offset = 120
            cv2.putText(frame, 'Gestures:', (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            for i, gesture in enumerate(gestures):
                y_offset += 25
                cv2.putText(frame, f'- {gesture}', (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        return frame
    
    def process_frame(self, frame):
        """Process a single frame with advanced analysis"""
        # Calibrate background if needed
        if not self.is_calibrated:
            calibrated = self.calibrate_background(frame)
            if not calibrated:
                cv2.putText(frame, f'Calibrating... {self.calibration_frames}/30', 
                           (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                return frame, [], [], None
        
        # Detect faces first to avoid false hand detection
        self.detect_faces(frame)
        
        # Detect skin regions
        skin_mask = self.detect_skin_advanced(frame)
        
        # Find hand contours
        hand_contours = self.find_hand_contours_advanced(skin_mask)
        
        # Analyze each hand
        hand_data = []
        for contour in hand_contours:
            # Basic analysis
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            
            # Find center
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx, cy = x + w//2, y + h//2
            
            center = (cx, cy)
            
            # Find fingertips
            fingertips = self.find_fingertips_advanced(contour, center)
            
            # Calculate finger angles
            angles = self.calculate_finger_angles(fingertips, center)
            
            # Identify fingers
            finger_map = self.identify_fingers(fingertips, angles, center)
            
            # Find convex hull
            hull = cv2.convexHull(contour, returnPoints=True)
            
            hand_analysis = {
                'contour': contour,
                'area': area,
                'center': center,
                'bounding_rect': (x, y, w, h),
                'hull': hull,
                'fingertips': fingertips,
                'finger_angles': angles,
                'finger_map': finger_map
            }
            
            hand_data.append(hand_analysis)
        
        # Detect gestures
        current_gestures = self.detect_gestures_advanced(hand_data)
        
        # Smooth gestures
        self.gesture_history.append(current_gestures)
        if len(self.gesture_history) > self.gesture_buffer_size:
            self.gesture_history.pop(0)
        
        # Find stable gestures
        gesture_counts = {}
        for gestures in self.gesture_history:
            for gesture in gestures:
                gesture_counts[gesture] = gesture_counts.get(gesture, 0) + 1
        
        threshold = len(self.gesture_history) * 0.5
        stable_gestures = [gesture for gesture, count in gesture_counts.items() 
                          if count >= threshold]
        
        # Log data
        timestamp = datetime.now().isoformat()
        self.log_hand_data(hand_data, stable_gestures, timestamp)
        
        # Process mouse control if enabled
        if self.mouse_control_enabled:
            self.mouse_controller.process_hand_data(hand_data)
        
        # Draw analysis
        result_frame = self.draw_advanced_analysis(frame.copy(), hand_data, stable_gestures)
        
        return result_frame, hand_data, stable_gestures, skin_mask

def main():
    # Initialize advanced hand tracker
    tracker = AdvancedHandTracker()
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # FPS calculation
    fps_counter = 0
    fps_start_time = time.time()
    current_fps = 0
    
    print("Advanced Hand Tracking Started!")
    print("This version includes advanced finger detection and gesture recognition")
    print("\nCalibration: Keep your hands out of view for the first 30 frames")
    print("\nControls:")
    print("  q - Quit")
    print("  s - Show/hide skin mask")
    print("  f - Toggle face detection")
    print("  m - Toggle mouse control")
    print("  l - Toggle data logging")
    print("  r - Save logged data")
    print("  h - Print help")
    print("  p - Print current hand data")
    print("  c - Recalibrate background")
    
    show_mask = False
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read from camera")
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Process frame
        result_frame, hand_data, gestures, skin_mask = tracker.process_frame(frame)
        
        # Update FPS
        fps_counter += 1
        current_time = time.time()
        if current_time - fps_start_time >= 1.0:
            current_fps = fps_counter / (current_time - fps_start_time)
            fps_counter = 0
            fps_start_time = current_time
        
        # Draw status information
        cv2.putText(result_frame, f'FPS: {current_fps:.1f}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.putText(result_frame, f'Hands: {len(hand_data)}', (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw face detection status
        face_status = f'Face Detection: {"ON" if tracker.face_detection_enabled else "OFF"}'
        cv2.putText(result_frame, face_status, (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if tracker.face_detection_enabled else (0, 0, 255), 2)
        
        # Draw number of faces detected
        if tracker.face_detection_enabled and tracker.face_regions:
            cv2.putText(result_frame, f'Faces Excluded: {len(tracker.face_regions)}', (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        
        if tracker.enable_logging:
            cv2.putText(result_frame, 'LOGGING', (10, 180),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Show main frame
        cv2.imshow('Advanced Hand Tracking', result_frame)
        
        # Show skin mask if enabled
        if show_mask and skin_mask is not None:
            cv2.imshow('Skin Mask', skin_mask)
        else:
            # Only destroy window if it exists
            try:
                if cv2.getWindowProperty('Skin Mask', cv2.WND_PROP_VISIBLE) >= 0:
                    cv2.destroyWindow('Skin Mask')
            except cv2.error:
                pass  # Window doesn't exist, ignore error
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('s'):
            show_mask = not show_mask
            print(f"Skin mask {'shown' if show_mask else 'hidden'}")
        elif key == ord('f'):
            tracker.face_detection_enabled = not tracker.face_detection_enabled
            print(f"Face detection {'enabled' if tracker.face_detection_enabled else 'disabled'}")
        elif key == ord('m'):
            tracker.mouse_control_enabled = not tracker.mouse_control_enabled
            if tracker.mouse_control_enabled:
                # Set frame dimensions and calibrate control area
                tracker.mouse_controller.set_frame_dimensions(frame.shape[1], frame.shape[0])
                tracker.mouse_controller.calibrate_control_area()
                print("Mouse control enabled - move your index finger to control the cursor")
            else:
                print("Mouse control disabled")
        elif key == ord('l'):
            tracker.enable_logging = not tracker.enable_logging
            print(f"Data logging {'enabled' if tracker.enable_logging else 'disabled'}")
        elif key == ord('r'):
            tracker.save_log_data()
        elif key == ord('c'):
            tracker.calibration_frames = 0
            tracker.background_frames = []
            tracker.is_calibrated = False
            print("Recalibrating background...")
        elif key == ord('h'):
            print("\nHelp:")
            print("  q - Quit application")
            print("  s - Toggle skin mask display")
            print("  f - Toggle face detection")
            print("  m - Toggle mouse control")
            print("  l - Toggle data logging")
            print("  r - Save logged data to JSON file")
            print("  p - Print current hand data")
            print("  c - Recalibrate background")
            print("  h - Show this help")
        elif key == ord('p'):
            print(f"\nCurrent hand data:")
            print(f"Hands detected: {len(hand_data)}")
            print(f"Current gestures: {gestures}")
            for i, hand in enumerate(hand_data):
                print(f"\nHand {i+1}:")
                print(f"  Center: {hand['center']}")
                print(f"  Area: {hand['area']:.0f}")
                print(f"  Fingertips detected: {len(hand['fingertips'])}")
                print(f"  Fingertip positions: {hand['fingertips']}")
                if hand['finger_map']:
                    print(f"  Identified fingers:")
                    for finger_name, finger_data in hand['finger_map'].items():
                        print(f"    {finger_name}: {finger_data['position']} (angle: {finger_data['angle']:.1f}°)")
    
    # Save any remaining logged data
    if tracker.log_data:
        tracker.save_log_data()
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Application closed")

if __name__ == "__main__":
    main()