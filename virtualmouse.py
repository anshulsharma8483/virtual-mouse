import cv2
import mediapipe as mp
import pyautogui
import time
import math 

# Initialize webcam and MediaPipe Hands
cap = cv2.VideoCapture(0)
hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
drawing_utils = mp.solutions.drawing_utils

screen_width, screen_height = pyautogui.size()
prev_x, prev_y = 0, 0
smoothening = 0.2

click_delay = 0.5  # delay between clicks
last_click_time = 0  
clicking = False  # click flag

def get_distance(p1, p2):
    return math.hypot(p2[0]- p1[0], p2[1] - p1[1])

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    frame_height, frame_width, _ = frame.shape

    # Convert to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            drawing_utils.draw_landmarks(frame, hand_landmarks)

            # Index and thumb tip landmarks for click and cursor
            index_tip = hand_landmarks.landmark[8]
            thumb_tip = hand_landmarks.landmark[4]

            # Convert to screen coordinates
            x = int(index_tip.x * screen_width)
            y = int(index_tip.y * screen_height)

            # Smooth cursor movement
            curr_x = prev_x + (x - prev_x) * smoothening
            curr_y = prev_y + (y - prev_y) * smoothening
            pyautogui.moveTo(curr_x, curr_y)
            prev_x, prev_y = curr_x, curr_y

            # Convert to frame coordinates for gesture
            ix, iy = int(index_tip.x * frame_width), int(index_tip.y * frame_height)
            tx, ty = int(thumb_tip.x * frame_width), int(thumb_tip.y * frame_height)

            # Draw circles for feedback
            cv2.circle(frame, (ix, iy), 10, (0, 255, 0), -1)
            cv2.circle(frame, (tx, ty), 10, (255, 0, 0), -1)

            # CLICK DETECTION: Check distance between thumb and index
            distance = get_distance((ix, iy), (tx, ty))
            click_threshold = frame_width * 0.05  # 5% of width
            current_time = time.time()

            if distance < click_threshold:
                if not clicking and current_time - last_click_time > click_delay:
                    clicking = True
                    last_click_time = current_time
                    pyautogui.click()
                    cv2.putText(frame, "Click!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
            else:
                clicking = False

            # SCROLL DETECTION: Use index and middle finger
            middle_tip = hand_landmarks.landmark[12]
            mx, my = int(middle_tip.x * frame_width), int(middle_tip.y * frame_height)
            cv2.circle(frame, (mx, my), 10, (0, 0, 255), -1)

            scroll_distance = my - iy
            scroll_threshold = 15

            if abs(scroll_distance) > scroll_threshold:
                if scroll_distance > 0:
                    pyautogui.scroll(-30)
                    cv2.putText(frame, "Scroll Down", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
                else:
                    pyautogui.scroll(30)
                    cv2.putText(frame, "Scroll Up", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

    # Show the output
    cv2.imshow("Virtual Mouse", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()