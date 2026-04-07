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

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            mp_drawing.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_CONTOURS,
                landmark_style,
                connection_style

            )

    cv2.imshow('cam', frame)

    cv2.waitKey(1) & 0xFF == ord('q')

cap.release()
cv2.destroyAllWindows()

