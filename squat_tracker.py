import math
import numpy as np
from typing import Tuple, List, Optional, Dict, Any

class SquatTracker:
    """
    Tracks and analyzes squat form using pose estimation landmarks.
    Specifically monitors the angle between the hip, knee, and ankle to determine 
    if parallel depth is achieved, evaluates torso inclination for back posture,
    and counts valid repetitions.
    """
    def __init__(self):
        self.rep_count = 0
        self.is_down = False
        self.feedback = "Stand ready."
        self.posture_warning = None
        
    def calculate_angle(self, a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
        """
        Calculates the angle between three points (a, b, c) where b is the vertex.
        Used for determining joint angles.
        """
        a = np.array(a) # First
        b = np.array(b) # Mid
        c = np.array(c) # End
        
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians * 180.0 / np.pi)
        
        if angle > 180.0:
            angle = 360 - angle
            
        return angle

    def calculate_torso_lean(self, shoulder: Tuple[float, float], hip: Tuple[float, float]) -> float:
        """
        Calculates torso inclination angle from vertical in degrees.
        In screen coordinates, y increases downwards, so vertical is straight up (shoulder above hip).
        """
        dx = shoulder[0] - hip[0]
        dy = hip[1] - shoulder[1] # positive when shoulder is above hip
        lean_angle = math.degrees(math.atan2(abs(dx), max(dy, 1e-5)))
        return lean_angle

    def process_frame(
        self, 
        hip: Tuple[float, float], 
        knee: Tuple[float, float], 
        ankle: Tuple[float, float],
        shoulder: Optional[Tuple[float, float]] = None
    ) -> Dict[str, Any]:
        """
        Process current frame landmarks to track squat depth, torso posture, and update rep counter.
        
        Args:
            hip (Tuple[float, float]): (x, y) coordinates of the hip landmark
            knee (Tuple[float, float]): (x, y) coordinates of the knee landmark
            ankle (Tuple[float, float]): (x, y) coordinates of the ankle landmark
            shoulder (Optional[Tuple[float, float]]): (x, y) coordinates of the shoulder landmark
            
        Returns:
            dict: Current tracking state containing angle, feedback, rep count, and posture cues
        """
        knee_angle = self.calculate_angle(hip, knee, ankle)
        lean_angle = None
        self.posture_warning = None
        
        if shoulder is not None:
            lean_angle = round(self.calculate_torso_lean(shoulder, hip), 2)
            # Excessive forward lean (> 45 deg) indicates strain on lower back
            if lean_angle > 45.0:
                self.posture_warning = "Keep chest up! Excessive forward torso lean detected."
        
        # Determine squat phase based on angle threshold
        # Parallel squat usually requires knee angle <= 90 degrees depending on perspective
        if knee_angle < 90 and not self.is_down:
            self.is_down = True
            self.feedback = "Good depth! Push up."
        elif knee_angle > 160 and self.is_down:
            self.is_down = False
            self.rep_count += 1
            self.feedback = "Good rep!"
        elif self.is_down and knee_angle > 100:
            self.feedback = "Keep pushing!"
        else:
            self.feedback = "Go lower." if not self.is_down and knee_angle < 150 else "Ready"
             
        return {
            "angle": round(knee_angle, 2),
            "torso_lean_deg": lean_angle,
            "posture_warning": self.posture_warning,
            "reps": self.rep_count,
            "feedback": self.feedback if not self.posture_warning else f"{self.feedback} ({self.posture_warning})",
            "phase": "DOWN" if self.is_down else "UP"
        }
