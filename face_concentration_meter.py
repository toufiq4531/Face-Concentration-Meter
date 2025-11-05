"""
face_concentration_meter.py

Real-Time Face Concentration Meter using webcam, MediaPipe Face Mesh, OpenCV, NumPy and Matplotlib.
"""

import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import matplotlib.pyplot as plt
import time

# -------------------------
# Configuration / constants
# -------------------------
MAX_POINTS = 200                 # how many recent concentration values to keep for plotting
PLOT_REFRESH_INTERVAL = 0.05     # seconds between plot refreshes (approx)
SMOOTH_ALPHA = 0.2               # EMA smoothing factor for displayed score (0-1)
CALIBRATE_TIME = 2.5             # seconds to gather baseline open-eye EAR for calibration
CAMERA_INDEX = 0                 # default camera device index
DRAW_FACE_MESH = True            # whether to overlay the face mesh on the webcam view

# Landmarks indices used (MediaPipe FaceMesh)
# Typical landmarks for eye corners and top/bottom lids
L_LEFT = 33      # left eye outer corner
L_RIGHT = 133    # left eye inner corner
L_TOP = 159      # left eye top
L_BOTTOM = 145   # left eye bottom

R_LEFT = 362     # right eye outer corner
R_RIGHT = 263    # right eye inner corner
R_TOP = 386      # right eye top
R_BOTTOM = 374   # right eye bottom

NOSE_TIP = 1     # approximate nose tip index

# -------------------------
# Utilities
# -------------------------
def normalized_distance(a, b):
    """Euclidean distance between two normalized landmark coordinates (x,y)."""
    return np.linalg.norm(np.array(a) - np.array(b))

# def eye_aspect_ratio(landmarks, left_idx, right_idx, top_idx, bottom_idx):
#     """
#     Simple 'EAR'-like measure using mediapipe normalized coords:
#     vertical distance divided by horizontal distance.
#     """
#     left = landmarks[left_idx]
#     right = landmarks[right_idx]
#     top = landmarks[top_idx]
#     bottom = landmarks[bottom_idx]

#     horiz = normalized_distance(left[:2], right[:2]) + 1e-8
#     vert = normalized_distance(top[:2], bottom[:2])
#     return vert / horiz

def eye_aspect_ratio(landmarks, left_idx, right_idx, top_idx, bottom_idx):
    """
    Compute a simple eye-aspect-ratio style measure using Mediapipe landmarks.
    """
    left = landmarks[left_idx]
    right = landmarks[right_idx]
    top = landmarks[top_idx]
    bottom = landmarks[bottom_idx]

    horiz = np.linalg.norm(np.array([left.x, left.y]) - np.array([right.x, right.y])) + 1e-8
    vert = np.linalg.norm(np.array([top.x, top.y]) - np.array([bottom.x, bottom.y]))
    return vert / horiz


def landmark_to_xy(landmark, frame_w, frame_h):
    return int(landmark.x * frame_w), int(landmark.y * frame_h)

# -------------------------
# Main process
# -------------------------
def main():
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    # Prepare plotting window (matplotlib interactive)
    plt.ion()
    fig, ax = plt.subplots(figsize=(6,2))
    ax.set_ylim(0, 100)
    ax.set_xlim(0, MAX_POINTS-1)
    ax.set_title("Concentration (%) — Recent")
    ax.set_xlabel("Samples (older → newer)")
    ax.set_ylabel("Concentration (%)")
    line, = ax.plot(np.zeros(MAX_POINTS))
    plt.show(block=False)
    last_plot_time = 0.0

    recent_scores = deque([0.0]*MAX_POINTS, maxlen=MAX_POINTS)
    smoothed_score = 0.0
    calibrated_left_ear = None
    calibrated_right_ear = None
    calibrating_values_left = []
    calibrating_values_right = []

    start_time = time.time()
    calibrating = True
    print(f"Calibration will run for {CALIBRATE_TIME:.1f} seconds. Please look at the screen.")

    # main loop
    while True:
        ok, frame = cap.read()
        if not ok:
            print("ERROR: can't read frame.")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)
        h, w, _ = frame.shape

        concentration_pct = 0.0
        face_present = False

        if results.multi_face_landmarks:
            face_present = True
            lm = results.multi_face_landmarks[0].landmark

            # compute left and right EARs
            left_ear = eye_aspect_ratio(lm, L_LEFT, L_RIGHT, L_TOP, L_BOTTOM)
            right_ear = eye_aspect_ratio(lm, R_LEFT, R_RIGHT, R_TOP, R_BOTTOM)

            # compute eye centers & nose x for alignment (use normalized x coords)
            left_center_x = (lm[L_LEFT].x + lm[L_RIGHT].x) / 2.0
            right_center_x = (lm[R_LEFT].x + lm[R_RIGHT].x) / 2.0
            eyes_center_x = (left_center_x + right_center_x) / 2.0
            nose_x = lm[NOSE_TIP].x

            # head alignment score: how centered the nose is between eyes_center_x
            # small difference -> front-facing. We'll normalize by half the inter-eye distance.
            inter_eye = abs(right_center_x - left_center_x) + 1e-8
            nose_offset = abs(eyes_center_x - nose_x)
            head_alignment_score = max(0.0, 1.0 - (nose_offset / (inter_eye * 2.0)))  # 0..1

            # Eye openness score: map EAR to a 0..1 range using calibration or a reasonable scale
            if calibrating:
                calibrating_values_left.append(left_ear)
                calibrating_values_right.append(right_ear)
            if calibrated_left_ear is None:
                # fallback scale: typical open EAR ~0.25, closed ~0.05 in normalized mediapipe coords
                # we map observed ear in range [0.05, 0.32] to [0, 1]
                def map_ear(e):
                    e_min, e_max = 0.05, 0.32
                    return np.clip((e - e_min) / (e_max - e_min), 0.0, 1.0)
                eye_open_left = map_ear(left_ear)
                eye_open_right = map_ear(right_ear)
            else:
                # calibration based mapping: divide by calibrated (open) EAR
                eye_open_left = np.clip(left_ear / (calibrated_left_ear + 1e-8), 0.0, 1.0)
                eye_open_right = np.clip(right_ear / (calibrated_right_ear + 1e-8), 0.0, 1.0)

            eye_open_score = (eye_open_left + eye_open_right) / 2.0  # 0..1

            # Final concentration estimate: weighted between eyes and head alignment
            # Give eyes more weight, because eyes are primary indicator of attention to screen.
            
            concentration_raw = 0.5 * eye_open_score + 0.5 * head_alignment_score

            concentration_pct = float(np.clip(concentration_raw * 100.0, 0.0, 100.0))

            # Optionally draw mesh & markers
            if DRAW_FACE_MESH:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, results.multi_face_landmarks[0], mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(color=(0,255,0), thickness=1, circle_radius=1)
                )


                # draw small circles for the eye landmarks and nose tip
                key_points = [L_LEFT, L_RIGHT, L_TOP, L_BOTTOM, R_LEFT, R_RIGHT, R_TOP, R_BOTTOM, NOSE_TIP]
                for idx in key_points:
                    x, y = landmark_to_xy(lm[idx], w, h)
                    cv2.circle(frame, (x,y), 2, (0,0,255), -1)

                # draw text with raw components
                cv2.putText(frame, f"Left EAR:{left_ear:.3f} Right EAR:{right_ear:.3f}",
                            (10, h-60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                cv2.putText(frame, f"HeadAlign:{head_alignment_score:.2f}",
                            (10, h-40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        else:
            # no face found -> reduce concentration progressively (or set to 0)
            concentration_pct = 0.0

        # Handle calibration for first CALIBRATE_TIME seconds
        elapsed = time.time() - start_time
        if calibrating and elapsed >= CALIBRATE_TIME:
            # compute median of collected EARs
            if len(calibrating_values_left) >= 5:
                calibrated_left_ear = float(np.median(calibrating_values_left))
                calibrated_right_ear = float(np.median(calibrating_values_right))
                print(f"Calibration complete. left_ear={calibrated_left_ear:.4f}, right_ear={calibrated_right_ear:.4f}")
            else:
                # fallback to defaults if calibration failed
                calibrated_left_ear = 0.19
                calibrated_right_ear = 0.19
                print("Calibration insufficient; using defaults.")
            calibrating = False

        # Smooth the concentration with EMA
        smoothed_score = SMOOTH_ALPHA * concentration_pct + (1 - SMOOTH_ALPHA) * smoothed_score

        # Append to deque for plotting
        recent_scores.append(smoothed_score)

        # Draw concentration on the frame
        text = f"Concentration: {smoothed_score:.1f}%"
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0) if smoothed_score>50 else (0,180,255), 2)

        # show frame
        cv2.imshow("Face Concentration Meter", frame)

        # Update matplotlib plot at a controlled rate
        now = time.time()
        if now - last_plot_time >= PLOT_REFRESH_INTERVAL:
            ydata = list(recent_scores)
            if len(ydata) < MAX_POINTS:
                ydata = [0.0] * (MAX_POINTS - len(ydata)) + ydata
            line.set_ydata(ydata)
            # keep x-limits constant
            ax.draw_artist(ax.patch)
            ax.draw_artist(line)
            fig.canvas.flush_events()
            fig.canvas.draw()
            last_plot_time = now

        # keys
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        if key == ord('c'):
            # manual calibrate now
            calibrating = True
            start_time = time.time()
            calibrating_values_left.clear()
            calibrating_values_right.clear()
            calibrated_left_ear = None
            calibrated_right_ear = None
            print("Manual calibration started. Please look at the camera...")

    cap.release()
    cv2.destroyAllWindows()
    plt.close(fig)
    face_mesh.close()

if __name__ == "__main__":
    main()
