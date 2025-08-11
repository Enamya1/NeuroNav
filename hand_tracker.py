import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
import time
import math

class HandTracker:
    def __init__(self):
        # Initialize MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Initialize YOLO model (you can use a custom trained model for hands)
        try:
            self.yolo_model = YOLO('yolov8n.pt')  # Using nano model for speed
        except:
            print("YOLO model not found, using MediaPipe only")
            self.yolo_model = None
        
        # Hand landmark connections
        self.hand_connections = self.mp_hands.HAND_CONNECTIONS
        
        # Finger tip and pip landmark indices
        self.finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky tips
        self.finger_pips = [3, 6, 10, 14, 18]  # Finger PIP joints
        
    def detect_hands_yolo(self, frame):
        """Use YOLO to detect hand regions"""
        if self.yolo_model is None:
            return []
        
        results = self.yolo_model(frame, classes=[0])  # Class 0 is person, we'll adapt this
        hand_regions = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    
                    if confidence > 0.5:
                        hand_regions.append({
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'confidence': confidence
                        })
        
        return hand_regions
    
    def get_finger_positions(self, landmarks, frame_shape):
        """Extract finger positions from landmarks"""
        h, w = frame_shape[:2]
        finger_positions = {}
        
        # Finger names
        finger_names = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
        
        for i, (tip_id, pip_id) in enumerate(zip(self.finger_tips, self.finger_pips)):
            tip = landmarks[tip_id]
            pip = landmarks[pip_id]
            
            # Convert normalized coordinates to pixel coordinates
            tip_pos = (int(tip.x * w), int(tip.y * h))
            pip_pos = (int(pip.x * w), int(pip.y * h))
            
            # Calculate if finger is extended
            is_extended = self.is_finger_extended(landmarks, i)
            
            finger_positions[finger_names[i]] = {
                'tip': tip_pos,
                'pip': pip_pos,
                'extended': is_extended,
                'tip_3d': (tip.x, tip.y, tip.z),
                'pip_3d': (pip.x, pip.y, pip.z)
            }
        
        return finger_positions
    
    def is_finger_extended(self, landmarks, finger_idx):
        """Check if a finger is extended"""
        if finger_idx == 0:  # Thumb
            return landmarks[self.finger_tips[0]].x > landmarks[self.finger_pips[0]].x
        else:
            return landmarks[self.finger_tips[finger_idx]].y < landmarks[self.finger_pips[finger_idx]].y
    
    def get_hand_center(self, landmarks, frame_shape):
        """Calculate hand center point"""
        h, w = frame_shape[:2]
        x_coords = [lm.x * w for lm in landmarks]
        y_coords = [lm.y * h for lm in landmarks]
        
        center_x = int(sum(x_coords) / len(x_coords))
        center_y = int(sum(y_coords) / len(y_coords))
        
        return (center_x, center_y)
    
    def calculate_hand_orientation(self, landmarks):
        """Calculate hand orientation angle"""
        # Use wrist and middle finger MCP to calculate orientation
        wrist = landmarks[0]
        middle_mcp = landmarks[9]
        
        angle = math.atan2(middle_mcp.y - wrist.y, middle_mcp.x - wrist.x)
        angle_degrees = math.degrees(angle)
        
        return angle_degrees
    
    def process_frame(self, frame):
        """Process a single frame and return hand tracking results"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        hand_data = []
        
        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Get hand classification (Left/Right)
                hand_label = results.multi_handedness[idx].classification[0].label
                hand_score = results.multi_handedness[idx].classification[0].score
                
                # Get finger positions
                finger_positions = self.get_finger_positions(hand_landmarks.landmark, frame.shape)
                
                # Get hand center
                hand_center = self.get_hand_center(hand_landmarks.landmark, frame.shape)
                
                # Calculate hand orientation
                hand_orientation = self.calculate_hand_orientation(hand_landmarks.landmark)
                
                # Store all hand data
                hand_info = {
                    'label': hand_label,
                    'confidence': hand_score,
                    'center': hand_center,
                    'orientation': hand_orientation,
                    'fingers': finger_positions,
                    'landmarks': hand_landmarks
                }
                
                hand_data.append(hand_info)
                
                # Draw landmarks and connections
                self.mp_draw.draw_landmarks(
                    frame, hand_landmarks, self.hand_connections,
                    self.mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
                    self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2)
                )
                
                # Draw finger tips
                for finger_name, finger_data in finger_positions.items():
                    tip_pos = finger_data['tip']
                    color = (0, 255, 0) if finger_data['extended'] else (0, 0, 255)
                    cv2.circle(frame, tip_pos, 8, color, -1)
                    cv2.putText(frame, finger_name, 
                              (tip_pos[0] - 20, tip_pos[1] - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                
                # Draw hand center
                cv2.circle(frame, hand_center, 10, (255, 0, 0), -1)
                cv2.putText(frame, f"{hand_label} Hand", 
                          (hand_center[0] - 40, hand_center[1] - 20),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        return frame, hand_data
    
    def print_hand_data(self, hand_data):
        """Print detailed hand tracking information"""
        for i, hand in enumerate(hand_data):
            print(f"\n--- {hand['label']} Hand {i+1} ---")
            print(f"Confidence: {hand['confidence']:.2f}")
            print(f"Center: {hand['center']}")
            print(f"Orientation: {hand['orientation']:.1f}°")
            
            print("\nFinger Positions:")
            for finger_name, finger_data in hand['fingers'].items():
                status = "Extended" if finger_data['extended'] else "Folded"
                print(f"  {finger_name}: Tip{finger_data['tip']} PIP{finger_data['pip']} [{status}]")

def main():
    # Initialize hand tracker
    tracker = HandTracker()
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # FPS calculation
    prev_time = 0
    
    print("Hand Tracking Started! Press 'q' to quit, 'p' to print hand data")
    print("Green circles = Extended fingers, Red circles = Folded fingers")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Process frame
        processed_frame, hand_data = tracker.process_frame(frame)
        
        # Calculate FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
        prev_time = curr_time
        
        # Display FPS
        cv2.putText(processed_frame, f"FPS: {fps:.1f}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Display number of hands detected
        cv2.putText(processed_frame, f"Hands: {len(hand_data)}", 
                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Show frame
        cv2.imshow('MediaPipe + YOLO Hand Tracking', processed_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p') and hand_data:
            tracker.print_hand_data(hand_data)
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()