import cv2
import mediapipe as mp
import numpy as np
import time
import random

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)

landmark_style = mp_drawing.DrawingSpec(color=(255,255,0), thickness=1, circle_radius=1)
connection_style = mp_drawing.DrawingSpec(color=(255,255,0), thickness=1)

LEFT_FACE = 234
RIGHT_FACE = 454

LEFT_IRIS = [468,469,470,471,472]
RIGHT_IRIS = [473,474,475,476,477]

KNOWN_DISTANCE = 50
reference_face_width = None

target_x = random.randint(100,700)
target_y = random.randint(100,500)

start_time = time.time()
reaction_time = None

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame,1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    gaze_x = None
    gaze_y = None

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            mp_drawing.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_CONTOURS,
                landmark_style,
                connection_style
            )

            mesh_points = np.array([
                np.multiply([p.x, p.y], [w, h]).astype(int)
                for p in face_landmarks.landmark
            ])

            left = mesh_points[LEFT_FACE]
            right = mesh_points[RIGHT_FACE]

            face_width_pixels = np.linalg.norm(left - right)

            if reference_face_width is None:
                reference_face_width = face_width_pixels

            distance = (KNOWN_DISTANCE * reference_face_width) / face_width_pixels - 7

            cv2.putText(frame,
                        f"Distance: {int(distance)} cm",
                        (30,50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0,255,0),
                        2)

            # IRIS CENTER
            left_iris = mesh_points[LEFT_IRIS]
            right_iris = mesh_points[RIGHT_IRIS]

            left_center = left_iris.mean(axis=0).astype(int)
            right_center = right_iris.mean(axis=0).astype(int)

            gaze = ((left_center + right_center) / 2).astype(int)

            gaze_x, gaze_y = gaze

            cv2.circle(frame,(gaze_x,gaze_y),5,(0,255,255),-1)

    # GAME WINDOW
    game = np.zeros((600,800,3), dtype=np.uint8)

    # NEON TARGET
    cv2.circle(game,(target_x,target_y),30,(255,255,0),2)
    cv2.circle(game,(target_x,target_y),20,(255,255,0),2)
    cv2.circle(game,(target_x,target_y),10,(255,255,255),-1)

    if gaze_x is not None:

        # map gaze from webcam space to game space
        gx = int(gaze_x / w * 800)
        gy = int(gaze_y / h * 600)

        cv2.circle(game,(gx,gy),8,(0,255,255),-1)

        dist = np.sqrt((gx-target_x)**2 + (gy-target_y)**2)

        if dist < 40:

            reaction_time = time.time() - start_time

            target_x = random.randint(100,700)
            target_y = random.randint(100,500)

            start_time = time.time()

    if reaction_time:

        cv2.putText(game,
                    f"Reaction: {reaction_time:.2f}s",
                    (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,0),
                    2)

    cv2.imshow("Tracker", frame)
    cv2.imshow("Eye Game", game)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
