import cv2
import numpy as np

template_original = cv2.imread('template.png', 0)
if template_original is None:
    print("Error: Could not find template.png. Save the arrow image in this folder!")
    exit()

cap = cv2.VideoCapture(0)

def get_direction(template, scene):
    """Checks all 4 rotations and returns the best match and its direction"""
    directions = ["RIGHT", "UP", "LEFT", "DOWN"]
    best_val = -1
    best_dir = None
    
    for i, name in enumerate(directions):
        rotated = np.rot90(template, i)
        
        res_temp = cv2.resize(rotated, (0, 0), fx=0.3, fy=0.3)
        
        res = cv2.matchTemplate(scene, res_temp, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        
        if max_val > best_val:
            best_val = max_val
            best_dir = name
            best_loc = max_loc
            best_w, best_h = res_temp.shape[::-1]

    return best_dir, best_val, best_loc, (best_w, best_h)

while True:
    ret, frame = cap.read()
    if not ret: break

    gray_scene = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    direction, score, loc, size = get_direction(template_original, gray_scene)

    if score > 0.5:
        top_left = loc
        bottom_right = (top_left[0] + size[0], top_left[1] + size[1])
        
        cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 3)
        cv2.putText(frame, f"{direction} ({int(score*100)}%)", (top_left[0], top_left[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Template Matching Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()