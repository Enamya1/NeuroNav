import cv2
import numpy as np
import math
from hand_tracker import HandTracker
from config import GESTURE_CONFIG, FINGER_CONFIG

class GestureRecognizer(HandTracker):
    def __init__(self):
        super().__init__()
        self.gesture_history = []
        self.gesture_buffer_size = 10
        
    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def detect_pinch(self, finger_positions):
        """Detect pinch gesture between thumb and index finger"""
        if 'Thumb' in finger_positions and 'Index' in finger_positions:
            thumb_tip = finger_positions['Thumb']['tip']
            index_tip = finger_positions['Index']['tip']
            
            distance = self.calculate_distance(thumb_tip, index_tip)
            
            return {
                'gesture': 'pinch',
                'active': distance < GESTURE_CONFIG['pinch_distance_threshold'],
                'distance': distance,
                'points': [thumb_tip, index_tip]
            }
        return None
    
    def detect_fist(self, finger_positions):
        """Detect fist gesture (all fingers folded)"""
        folded_count = sum(1 for finger_data in finger_positions.values() 
                          if not finger_data['extended'])
        
        total_fingers = len(finger_positions)
        fist_ratio = folded_count / total_fingers
        
        return {
            'gesture': 'fist',
            'active': fist_ratio >= GESTURE_CONFIG['fist_threshold'],
            'folded_fingers': folded_count,
            'total_fingers': total_fingers,
            'ratio': fist_ratio
        }
    
    def detect_open_palm(self, finger_positions):
        """Detect open palm gesture (all fingers extended)"""
        extended_count = sum(1 for finger_data in finger_positions.values() 
                           if finger_data['extended'])
        
        total_fingers = len(finger_positions)
        
        return {
            'gesture': 'open_palm',
            'active': extended_count == total_fingers,
            'extended_fingers': extended_count,
            'total_fingers': total_fingers
        }
    
    def detect_peace_sign(self, finger_positions):
        """Detect peace sign (index and middle fingers extended)"""
        if 'Index' in finger_positions and 'Middle' in finger_positions:
            index_extended = finger_positions['Index']['extended']
            middle_extended = finger_positions['Middle']['extended']
            
            # Check if other fingers are folded
            other_fingers_folded = (
                not finger_positions.get('Thumb', {}).get('extended', True) and
                not finger_positions.get('Ring', {}).get('extended', True) and
                not finger_positions.get('Pinky', {}).get('extended', True)
            )
            
            return {
                'gesture': 'peace_sign',
                'active': index_extended and middle_extended and other_fingers_folded,
                'index_extended': index_extended,
                'middle_extended': middle_extended
            }
        return None
    
    def detect_thumbs_up(self, finger_positions):
        """Detect thumbs up gesture"""
        if 'Thumb' in finger_positions:
            thumb_extended = finger_positions['Thumb']['extended']
            
            # Check if other fingers are folded
            other_fingers_folded = all(
                not finger_positions.get(finger, {}).get('extended', True)
                for finger in ['Index', 'Middle', 'Ring', 'Pinky']
            )
            
            return {
                'gesture': 'thumbs_up',
                'active': thumb_extended and other_fingers_folded,
                'thumb_extended': thumb_extended
            }
        return None
    
    def detect_pointing(self, finger_positions):
        """Detect pointing gesture (only index finger extended)"""
        if 'Index' in finger_positions:
            index_extended = finger_positions['Index']['extended']
            
            # Check if other fingers are folded
            other_fingers_folded = all(
                not finger_positions.get(finger, {}).get('extended', True)
                for finger in ['Thumb', 'Middle', 'Ring', 'Pinky']
            )
            
            return {
                'gesture': 'pointing',
                'active': index_extended and other_fingers_folded,
                'index_extended': index_extended,
                'direction': finger_positions['Index']['tip']
            }
        return None
    
    def count_fingers(self, finger_positions):
        """Count extended fingers"""
        extended_count = sum(1 for finger_data in finger_positions.values() 
                           if finger_data['extended'])
        
        return {
            'gesture': 'finger_count',
            'count': extended_count,
            'extended_fingers': [name for name, data in finger_positions.items() 
                               if data['extended']]
        }
    
    def recognize_gestures(self, finger_positions):
        """Recognize all gestures from finger positions"""
        gestures = {}
        
        # Detect various gestures
        gestures['pinch'] = self.detect_pinch(finger_positions)
        gestures['fist'] = self.detect_fist(finger_positions)
        gestures['open_palm'] = self.detect_open_palm(finger_positions)
        gestures['peace_sign'] = self.detect_peace_sign(finger_positions)
        gestures['thumbs_up'] = self.detect_thumbs_up(finger_positions)
        gestures['pointing'] = self.detect_pointing(finger_positions)
        gestures['finger_count'] = self.count_fingers(finger_positions)
        
        # Find active gestures
        active_gestures = []
        for gesture_name, gesture_data in gestures.items():
            if gesture_data and gesture_data.get('active', False):
                active_gestures.append(gesture_name)
        
        return gestures, active_gestures
    
    def smooth_gestures(self, current_gestures):
        """Smooth gesture detection using history buffer"""
        self.gesture_history.append(current_gestures)
        
        # Keep only recent history
        if len(self.gesture_history) > self.gesture_buffer_size:
            self.gesture_history.pop(0)
        
        # Count occurrences of each gesture in history
        gesture_counts = {}
        for gestures in self.gesture_history:
            for gesture in gestures:
                gesture_counts[gesture] = gesture_counts.get(gesture, 0) + 1
        
        # Return gestures that appear in majority of recent frames
        threshold = self.gesture_buffer_size * 0.6
        stable_gestures = [gesture for gesture, count in gesture_counts.items() 
                          if count >= threshold]
        
        return stable_gestures
    
    def draw_gestures(self, frame, gestures, active_gestures, hand_center):
        """Draw gesture information on frame"""
        y_offset = 100
        
        # Draw active gestures
        if active_gestures:
            cv2.putText(frame, "Active Gestures:", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            y_offset += 30
            
            for gesture in active_gestures:
                cv2.putText(frame, f"- {gesture.replace('_', ' ').title()}", 
                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                y_offset += 25
        
        # Draw finger count
        if 'finger_count' in gestures:
            count = gestures['finger_count']['count']
            cv2.putText(frame, f"Fingers: {count}", 
                       (10, y_offset + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Draw pinch distance if pinching
        if 'pinch' in gestures and gestures['pinch']:
            pinch_data = gestures['pinch']
            if pinch_data['active']:
                # Draw line between thumb and index
                cv2.line(frame, pinch_data['points'][0], pinch_data['points'][1], 
                        (255, 0, 255), 3)
                
                # Draw distance text
                mid_point = (
                    (pinch_data['points'][0][0] + pinch_data['points'][1][0]) // 2,
                    (pinch_data['points'][0][1] + pinch_data['points'][1][1]) // 2
                )
                cv2.putText(frame, f"{pinch_data['distance']:.1f}px", 
                           mid_point, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        
        return frame
    
    def process_frame_with_gestures(self, frame):
        """Process frame with gesture recognition"""
        # Get basic hand tracking data
        processed_frame, hand_data = self.process_frame(frame)
        
        # Add gesture recognition for each hand
        for hand in hand_data:
            gestures, active_gestures = self.recognize_gestures(hand['fingers'])
            
            # Smooth gestures
            stable_gestures = self.smooth_gestures(active_gestures)
            
            # Add gesture data to hand info
            hand['gestures'] = gestures
            hand['active_gestures'] = active_gestures
            hand['stable_gestures'] = stable_gestures
            
            # Draw gesture information
            processed_frame = self.draw_gestures(
                processed_frame, gestures, stable_gestures, hand['center']
            )
        
        return processed_frame, hand_data

def main():
    # Initialize gesture recognizer
    recognizer = GestureRecognizer()
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    print("Gesture Recognition Started!")
    print("Supported gestures: Pinch, Fist, Open Palm, Peace Sign, Thumbs Up, Pointing")
    print("Press 'q' to quit, 'g' to print gesture data")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Flip frame horizontally
        frame = cv2.flip(frame, 1)
        
        # Process frame with gesture recognition
        processed_frame, hand_data = recognizer.process_frame_with_gestures(frame)
        
        # Show frame
        cv2.imshow('Hand Gesture Recognition', processed_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('g') and hand_data:
            for i, hand in enumerate(hand_data):
                print(f"\n--- {hand['label']} Hand {i+1} Gestures ---")
                print(f"Active: {hand['active_gestures']}")
                print(f"Stable: {hand['stable_gestures']}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()