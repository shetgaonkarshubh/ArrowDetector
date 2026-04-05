import cv2
import numpy as np

# Initialize webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 1. Pre-processing
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Thresholding: Using a slightly higher value or adaptive can help
    _, thresh = cv2.threshold(blur, 80, 255, cv2.THRESH_BINARY_INV)

    # Clean up noise (small white dots/artifacts)
    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # 2. Find all shapes
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_arrow = None
    max_area = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Filter by area to ignore tiny noise or the whole frame
        if 3000 < area < 100000:
            if area > max_area:
                max_area = area
                best_arrow = cnt

    # 3. Process the "Winner"
    if best_arrow is not None:
        # Approximate the contour to get sharp corners
        peri = cv2.arcLength(best_arrow, True)
        # We use the actual contour now, not the hull
        approx = cv2.approxPolyDP(best_arrow, 0.03 * peri, True)

        # Calculate Center (Moments)
        M = cv2.moments(best_arrow)
        if M['m00'] != 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])

            # Find the Tip (Point furthest from the center)
            dist_max = 0
            tip = (cx, cy)
            for pt in approx:
                x, y = pt[0]
                dist = np.sqrt((x - cx)**2 + (y - cy)**2)
                if dist > dist_max:
                    dist_max = dist
                    tip = (x, y)

            # Direction Logic
            dx, dy = tip[0] - cx, tip[1] - cy
            
            if abs(dx) > abs(dy):
                direction = "RIGHT" if dx > 0 else "LEFT"
            else:
                direction = "UP" if dy > 0 else "DOWN"

            # 4. Drawing Results
            # Draw the approximated shape
            cv2.drawContours(frame, [approx], -1, (0, 255, 0), 3)
            # Draw a circle at the detected tip
            cv2.circle(frame, tip, 10, (0, 0, 255), -1)
            # Display center for reference
            cv2.circle(frame, (cx, cy), 5, (255, 0, 0), -1)
            
            cv2.putText(frame, f"DIR: {direction}", (20, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

    # Show windows
    cv2.imshow("Arrow Detection", frame)
    # Optional: uncomment to see the cleaned binary image
    # cv2.imshow("Threshold", thresh) 

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()