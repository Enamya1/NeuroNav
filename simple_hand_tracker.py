import cv2
import numpy as np
import math
import time
from mouse_controller import MouseController

class SimpleHandTracker:
    def __init__(self):
        # Initialize background subtractor for motion detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
        
        # Hand detection parameters
        self.min_contour_area = 3000
        self.max_contour_area = 50000
        
        # Skin color detection parameters (HSV)
        self.lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        self.upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        
        # Face detection to avoid false positives
        try:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.face_detection_enabled = True
            print("Face detection enabled to improve hand tracking accuracy")
        except Exception as e:
            print(f"Warning: Could not load face cascade classifier: {e}")
            self.face_detection_enabled = False
        
        # Tracking history
        self.hand_positions = []
        self.max_history = 10
        
        # Gesture detection
        self.gesture_history = []
        self.gesture_buffer_size = 5
        
        # Face detection parameters
        self.face_regions = []
        self.face_expansion_factor = 1.3  # Expand face region to avoid nearby hand detection
        
        # Mouse controller
        self.mouse_controller = MouseController(smoothing_factor=0.3)
        self.mouse_control_enabled = False
        
    def detect_skin(self, frame):
        """Detect skin color regions in the frame"""
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create mask for skin color
        mask = cv2.inRange(hsv, self.lower_skin, self.upper_skin)
        
        # Apply morphological operations to clean up the mask
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Apply Gaussian blur
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        
        return mask
    
    def detect_faces(self, frame):
        """Detect faces in the frame to avoid false hand detection"""
        self.face_regions = []
        
        if not self.face_detection_enabled:
            return []
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        # Expand face regions to avoid detecting hands near faces
        for (x, y, w, h) in faces:
            # Calculate expanded region
            center_x, center_y = x + w//2, y + h//2
            expanded_w = int(w * self.face_expansion_factor)
            expanded_h = int(h * self.face_expansion_factor)
            
            # Ensure expanded region stays within frame bounds
            new_x = max(0, center_x - expanded_w//2)
            new_y = max(0, center_y - expanded_h//2)
            new_w = min(expanded_w, frame.shape[1] - new_x)
            new_h = min(expanded_h, frame.shape[0] - new_y)
            
            self.face_regions.append((new_x, new_y, new_w, new_h))
        
        return self.face_regions
    
    def is_in_face_region(self, contour):
        """Check if a contour overlaps with any face region"""
        if not self.face_regions:
            return False
        
        # Get contour bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        contour_center_x = x + w//2
        contour_center_y = y + h//2
        
        # Check if contour center is within any face region
        for (fx, fy, fw, fh) in self.face_regions:
            if (fx <= contour_center_x <= fx + fw and 
                fy <= contour_center_y <= fy + fh):
                return True
        
        # Also check for significant overlap
        contour_area = w * h
        for (fx, fy, fw, fh) in self.face_regions:
            # Calculate intersection
            ix1 = max(x, fx)
            iy1 = max(y, fy)
            ix2 = min(x + w, fx + fw)
            iy2 = min(y + h, fy + fh)
            
            if ix1 < ix2 and iy1 < iy2:
                intersection_area = (ix2 - ix1) * (iy2 - iy1)
                overlap_ratio = intersection_area / contour_area
                
                # If more than 30% overlap with face region, consider it a face
                if overlap_ratio > 0.3:
                    return True
        
        return False
    
    def find_hand_contours(self, mask):
        """Find hand contours from the mask, excluding face regions"""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area and exclude face regions
        hand_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.min_contour_area < area < self.max_contour_area:
                # Check if contour is in face region
                if not self.is_in_face_region(contour):
                    hand_contours.append(contour)
        
        # Sort by area (largest first)
        hand_contours.sort(key=cv2.contourArea, reverse=True)
        
        # Return up to 2 largest contours (for 2 hands)
        return hand_contours[:2]
    
    def analyze_hand_contour(self, contour):
        """Analyze a hand contour to extract features"""
        # Calculate contour properties
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        # Find bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        
        # Find center of mass
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            cx, cy = x + w//2, y + h//2
        
        # Find convex hull and defects
        hull = cv2.convexHull(contour, returnPoints=False)
        if len(hull) > 3:
            defects = cv2.convexityDefects(contour, hull)
        else:
            defects = None
        
        # Find fingertips using convex hull
        hull_points = cv2.convexHull(contour, returnPoints=True)
        fingertips = self.find_fingertips(contour, hull_points, (cx, cy))
        
        return {
            'contour': contour,
            'area': area,
            'perimeter': perimeter,
            'center': (cx, cy),
            'bounding_rect': (x, y, w, h),
            'hull': hull_points,
            'defects': defects,
            'fingertips': fingertips
        }
    
    def find_fingertips(self, contour, hull_points, center):
        """Find fingertip positions from convex hull"""
        fingertips = []
        
        if len(hull_points) < 5:
            return fingertips
        
        # Calculate distances from center to hull points
        distances = []
        for point in hull_points:
            dist = math.sqrt((point[0][0] - center[0])**2 + (point[0][1] - center[1])**2)
            distances.append(dist)
        
        # Find local maxima (potential fingertips)
        for i in range(len(distances)):
            prev_i = (i - 1) % len(distances)
            next_i = (i + 1) % len(distances)
            
            if (distances[i] > distances[prev_i] and 
                distances[i] > distances[next_i] and 
                distances[i] > np.mean(distances) * 1.1):
                
                fingertips.append(tuple(hull_points[i][0]))
        
        # Limit to maximum 5 fingertips
        fingertips.sort(key=lambda p: math.sqrt((p[0] - center[0])**2 + (p[1] - center[1])**2), reverse=True)
        return fingertips[:5]
    
    def detect_gestures(self, hand_data):
        """Detect basic gestures from hand data"""
        gestures = []
        
        if not hand_data:
            return gestures
        
        for hand in hand_data:
            fingertips = hand['fingertips']
            area = hand['area']
            perimeter = hand['perimeter']
            
            # Calculate circularity (how round the shape is)
            if perimeter > 0:
                circularity = 4 * math.pi * area / (perimeter * perimeter)
            else:
                circularity = 0
            
            # Gesture detection based on fingertips and shape
            finger_count = len(fingertips)
            
            if finger_count == 0 and circularity > 0.7:
                gestures.append('fist')
            elif finger_count == 1:
                gestures.append('pointing')
            elif finger_count == 2:
                gestures.append('peace_sign')
            elif finger_count >= 4:
                gestures.append('open_palm')
            elif circularity > 0.8:
                gestures.append('fist')
            else:
                gestures.append(f'{finger_count}_fingers')
        
        return gestures
    
    def smooth_gestures(self, current_gestures):
        """Smooth gesture detection using history"""
        self.gesture_history.append(current_gestures)
        
        if len(self.gesture_history) > self.gesture_buffer_size:
            self.gesture_history.pop(0)
        
        # Find most common gestures
        gesture_counts = {}
        for gestures in self.gesture_history:
            for gesture in gestures:
                gesture_counts[gesture] = gesture_counts.get(gesture, 0) + 1
        
        # Return gestures that appear in majority of recent frames
        threshold = len(self.gesture_history) * 0.6
        stable_gestures = [gesture for gesture, count in gesture_counts.items() 
                          if count >= threshold]
        
        return stable_gestures
    
    def draw_hand_analysis(self, frame, hand_data, gestures):
        """Draw hand analysis on the frame"""
        # Draw face regions first (so they appear behind hand data)
        for (fx, fy, fw, fh) in self.face_regions:
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 0, 255), 2)  # Magenta for face regions
            cv2.putText(frame, 'FACE EXCLUDED', (fx, fy - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
        
        for i, hand in enumerate(hand_data):
            # Draw contour
            cv2.drawContours(frame, [hand['contour']], -1, (0, 255, 0), 2)
            
            # Draw bounding rectangle
            x, y, w, h = hand['bounding_rect']
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            
            # Draw center
            center = hand['center']
            cv2.circle(frame, center, 8, (255, 0, 0), -1)
            cv2.putText(frame, f'Hand {i+1}', (center[0] - 30, center[1] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
            # Draw convex hull
            if hand['hull'] is not None:
                cv2.drawContours(frame, [hand['hull']], -1, (0, 0, 255), 2)
            
            # Draw fingertips
            for j, fingertip in enumerate(hand['fingertips']):
                cv2.circle(frame, fingertip, 6, (0, 255, 255), -1)
                cv2.putText(frame, str(j+1), (fingertip[0] + 10, fingertip[1]),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            
            # Draw hand info
            info_y = y - 10
            cv2.putText(frame, f'Area: {hand["area"]:.0f}', (x, info_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(frame, f'Fingers: {len(hand["fingertips"])}', (x, info_y - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Draw gestures
        if gestures:
            y_offset = 100
            cv2.putText(frame, 'Detected Gestures:', (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            for i, gesture in enumerate(gestures):
                y_offset += 30
                cv2.putText(frame, f'- {gesture}', (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Draw mouse control status
        mouse_status = f'Mouse Control: {"ON" if self.mouse_control_enabled else "OFF"}'
        cv2.putText(frame, mouse_status, (10, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if self.mouse_control_enabled else (0, 0, 255), 2)
        
        # Draw mouse control area if enabled
        if self.mouse_control_enabled:
            frame = self.mouse_controller.draw_control_area(frame)
        
        return frame
    
    def process_frame(self, frame):
        """Process a single frame for hand tracking"""
        # Detect faces first to avoid false hand detection
        self.detect_faces(frame)
        
        # Detect skin regions
        skin_mask = self.detect_skin(frame)
        
        # Find hand contours (excluding face regions)
        hand_contours = self.find_hand_contours(skin_mask)
        
        # Analyze each hand
        hand_data = []
        for contour in hand_contours:
            hand_analysis = self.analyze_hand_contour(contour)
            hand_data.append(hand_analysis)
        
        # Detect gestures
        current_gestures = self.detect_gestures(hand_data)
        stable_gestures = self.smooth_gestures(current_gestures)
        
        # Process mouse control if enabled
        if self.mouse_control_enabled:
            self.mouse_controller.process_hand_data(hand_data)
        
        # Draw analysis
        result_frame = self.draw_hand_analysis(frame.copy(), hand_data, stable_gestures)
        
        return result_frame, hand_data, stable_gestures, skin_mask

def main():
    # Initialize hand tracker
    tracker = SimpleHandTracker()
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # FPS calculation
    fps_counter = 0
    fps_start_time = time.time()
    current_fps = 0
    
    print("Simple Hand Tracking Started!")
    print("This version uses OpenCV-based computer vision techniques")
    print("Controls:")
    print("  q - Quit")
    print("  s - Show/hide skin mask")
    print("  f - Toggle face detection")
    print("  m - Toggle mouse control")
    print("  h - Print help")
    print("  p - Print hand data")
    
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
        
        # Draw FPS
        cv2.putText(result_frame, f'FPS: {current_fps:.1f}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw hand count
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
        
        # Show main frame
        cv2.imshow('Simple Hand Tracking', result_frame)
        
        # Show skin mask if enabled
        if show_mask:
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
                # Calibrate mouse control area when enabled
                tracker.mouse_controller.calibrate_control_area(frame.shape[1], frame.shape[0])
                tracker.mouse_controller.enabled = True
            else:
                tracker.mouse_controller.enabled = False
            print(f"Mouse control {'enabled' if tracker.mouse_control_enabled else 'disabled'}")
        elif key == ord('h'):
            print("\nHelp:")
            print("  q - Quit application")
            print("  s - Toggle skin mask display")
            print("  f - Toggle face detection")
            print("  m - Toggle mouse control")
            print("  p - Print current hand data")
            print("  h - Show this help")
        elif key == ord('p'):
            print(f"\nCurrent hand data:")
            print(f"Hands detected: {len(hand_data)}")
            print(f"Current gestures: {gestures}")
            for i, hand in enumerate(hand_data):
                print(f"Hand {i+1}:")
                print(f"  Center: {hand['center']}")
                print(f"  Area: {hand['area']:.0f}")
                print(f"  Fingertips: {len(hand['fingertips'])}")
                print(f"  Fingertip positions: {hand['fingertips']}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Application closed")

if __name__ == "__main__":
    main()