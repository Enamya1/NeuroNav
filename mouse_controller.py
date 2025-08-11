import pyautogui
import numpy as np
import time
import math

class MouseController:
    """Mouse controller that maps finger positions to screen cursor movement"""
    
    def __init__(self, screen_width=None, screen_height=None, smoothing_factor=0.3):
        """Initialize mouse controller
        
        Args:
            screen_width: Screen width in pixels (auto-detected if None)
            screen_height: Screen height in pixels (auto-detected if None)
            smoothing_factor: Smoothing factor for cursor movement (0-1)
        """
        # Get screen dimensions
        if screen_width is None or screen_height is None:
            self.screen_width, self.screen_height = pyautogui.size()
        else:
            self.screen_width = screen_width
            self.screen_height = screen_height
            
        # Mouse control settings
        self.smoothing_factor = smoothing_factor
        self.enabled = False
        self.control_finger = 'index'  # Which finger controls the cursor
        self.click_gesture = 'pinch'   # Which gesture triggers click
        
        # Camera frame dimensions (will be set when processing starts)
        self.frame_width = 640
        self.frame_height = 480
        
        # Cursor position smoothing
        self.last_cursor_pos = None
        self.cursor_history = []
        self.history_size = 5
        
        # Click detection
        self.click_threshold = 30  # Distance threshold for pinch click
        self.click_cooldown = 0.5  # Seconds between clicks
        self.last_click_time = 0
        self.is_clicking = False
        
        # Calibration settings
        self.calibrated = False
        self.calibration_margin = 50  # Pixels margin from frame edges
        self.min_x = self.calibration_margin
        self.max_x = self.frame_width - self.calibration_margin
        self.min_y = self.calibration_margin
        self.max_y = self.frame_height - self.calibration_margin
        
        # Disable pyautogui failsafe for smooth operation
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0  # Remove default pause
        
        print(f"Mouse Controller initialized - Screen: {self.screen_width}x{self.screen_height}")
    
    def set_frame_dimensions(self, width, height):
        """Set camera frame dimensions for coordinate mapping"""
        self.frame_width = width
        self.frame_height = height
        self.max_x = width - self.calibration_margin
        self.max_y = height - self.calibration_margin
        print(f"Frame dimensions set: {width}x{height}")
    
    def calibrate_control_area(self, frame_width, frame_height):
        """Calibrate the control area within the camera frame"""
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # Set control area with margins
        self.min_x = self.calibration_margin
        self.max_x = frame_width - self.calibration_margin
        self.min_y = self.calibration_margin
        self.max_y = frame_height - self.calibration_margin
        
        self.calibrated = True
        print(f"Control area calibrated: ({self.min_x}, {self.min_y}) to ({self.max_x}, {self.max_y})")
    
    def map_to_screen(self, finger_pos):
        """Map finger position from camera frame to screen coordinates"""
        if not self.calibrated:
            return None
            
        x, y = finger_pos
        
        # Clamp to control area
        x = max(self.min_x, min(self.max_x, x))
        y = max(self.min_y, min(self.max_y, y))
        
        # Map to screen coordinates
        # Flip X coordinate for natural movement (mirror effect)
        screen_x = int(self.screen_width * (1 - (x - self.min_x) / (self.max_x - self.min_x)))
        screen_y = int(self.screen_height * (y - self.min_y) / (self.max_y - self.min_y))
        
        # Ensure coordinates are within screen bounds
        screen_x = max(0, min(self.screen_width - 1, screen_x))
        screen_y = max(0, min(self.screen_height - 1, screen_y))
        
        return (screen_x, screen_y)
    
    def smooth_cursor_movement(self, new_pos):
        """Apply smoothing to cursor movement"""
        if self.last_cursor_pos is None:
            self.last_cursor_pos = new_pos
            return new_pos
        
        # Add to history
        self.cursor_history.append(new_pos)
        if len(self.cursor_history) > self.history_size:
            self.cursor_history.pop(0)
        
        # Calculate smoothed position using weighted average
        if len(self.cursor_history) >= 2:
            # Use exponential smoothing
            smoothed_x = self.last_cursor_pos[0] * (1 - self.smoothing_factor) + new_pos[0] * self.smoothing_factor
            smoothed_y = self.last_cursor_pos[1] * (1 - self.smoothing_factor) + new_pos[1] * self.smoothing_factor
            smoothed_pos = (int(smoothed_x), int(smoothed_y))
        else:
            smoothed_pos = new_pos
        
        self.last_cursor_pos = smoothed_pos
        return smoothed_pos
    
    def detect_click_gesture(self, hand_data):
        """Detect click gesture (pinch between thumb and index finger)"""
        if not hand_data:
            return False
            
        for hand in hand_data:
            if 'finger_map' in hand:
                finger_map = hand['finger_map']
                if 'thumb' in finger_map and 'index' in finger_map:
                    thumb_pos = finger_map['thumb']['position']
                    index_pos = finger_map['index']['position']
                    
                    # Calculate distance between thumb and index finger
                    distance = math.sqrt((thumb_pos[0] - index_pos[0])**2 + (thumb_pos[1] - index_pos[1])**2)
                    return distance < self.click_threshold
            
            # Fallback: check fingertips for simple trackers
            elif 'fingertips' in hand and len(hand['fingertips']) >= 2:
                fingertips = hand['fingertips']
                if len(fingertips) >= 2:
                    # Assume first two fingertips are thumb and index
                    distance = math.sqrt((fingertips[0][0] - fingertips[1][0])**2 + 
                                       (fingertips[0][1] - fingertips[1][1])**2)
                    return distance < self.click_threshold
        
        return False
    
    def get_control_finger_position(self, hand_data):
        """Get the position of the finger used for cursor control"""
        if not hand_data:
            return None
            
        for hand in hand_data:
            # Try advanced finger mapping first
            if 'finger_map' in hand and self.control_finger in hand['finger_map']:
                return hand['finger_map'][self.control_finger]['position']
            
            # Fallback: use first fingertip for simple trackers
            elif 'fingertips' in hand and hand['fingertips']:
                return hand['fingertips'][0]  # Use first detected fingertip
            
            # Another fallback: use hand center
            elif 'center' in hand:
                return hand['center']
        
        return None
    
    def process_hand_data(self, hand_data):
        """Process hand data and control mouse cursor"""
        if not self.enabled or not self.calibrated:
            return
        
        # Get control finger position
        finger_pos = self.get_control_finger_position(hand_data)
        if finger_pos is None:
            return
        
        # Map to screen coordinates
        screen_pos = self.map_to_screen(finger_pos)
        if screen_pos is None:
            return
        
        # Apply smoothing
        smoothed_pos = self.smooth_cursor_movement(screen_pos)
        
        # Move cursor
        try:
            pyautogui.moveTo(smoothed_pos[0], smoothed_pos[1])
        except:
            pass  # Ignore any pyautogui errors
        
        # Handle clicking
        current_time = time.time()
        should_click = self.detect_click_gesture(hand_data)
        
        if should_click and not self.is_clicking:
            # Start click
            if current_time - self.last_click_time > self.click_cooldown:
                try:
                    pyautogui.click()
                    self.last_click_time = current_time
                    self.is_clicking = True
                    print("Click detected!")
                except:
                    pass
        elif not should_click:
            self.is_clicking = False
    
    def toggle_control(self):
        """Toggle mouse control on/off"""
        self.enabled = not self.enabled
        status = "enabled" if self.enabled else "disabled"
        print(f"Mouse control {status}")
        return self.enabled
    
    def set_control_finger(self, finger_name):
        """Set which finger controls the cursor"""
        valid_fingers = ['thumb', 'index', 'middle', 'ring', 'pinky']
        if finger_name.lower() in valid_fingers:
            self.control_finger = finger_name.lower()
            print(f"Control finger set to: {self.control_finger}")
        else:
            print(f"Invalid finger name. Valid options: {valid_fingers}")
    
    def set_smoothing(self, factor):
        """Set cursor smoothing factor (0-1)"""
        self.smoothing_factor = max(0, min(1, factor))
        print(f"Smoothing factor set to: {self.smoothing_factor}")
    
    def set_click_threshold(self, threshold):
        """Set click detection threshold"""
        self.click_threshold = threshold
        print(f"Click threshold set to: {threshold} pixels")
    
    def get_status(self):
        """Get current mouse controller status"""
        return {
            'enabled': self.enabled,
            'calibrated': self.calibrated,
            'control_finger': self.control_finger,
            'smoothing_factor': self.smoothing_factor,
            'click_threshold': self.click_threshold,
            'screen_size': (self.screen_width, self.screen_height),
            'control_area': (self.min_x, self.min_y, self.max_x, self.max_y) if self.calibrated else None
        }
    
    def draw_control_area(self, frame):
        """Draw the mouse control area on the frame"""
        import cv2
        
        if not self.calibrated:
            return frame
        
        # Draw control area rectangle
        cv2.rectangle(frame, (self.min_x, self.min_y), (self.max_x, self.max_y), (0, 255, 255), 2)
        
        # Draw control area label
        cv2.putText(frame, 'Mouse Control Area', (self.min_x, self.min_y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Draw status
        status_text = f"Mouse: {'ON' if self.enabled else 'OFF'}"
        color = (0, 255, 0) if self.enabled else (0, 0, 255)
        cv2.putText(frame, status_text, (self.min_x, self.max_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return frame