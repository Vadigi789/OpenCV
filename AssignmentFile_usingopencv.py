import cv2

# Load hand cascade
hand_cascade = cv2.CascadeClassifier(r"C:\Users\Venkatesh Vadigi\OneDrive\Desktop\computervisioin\palm.xml")

# Open the webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to grayscale (cascade needs gray input)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect hands
    hands = hand_cascade.detectMultiScale(gray, 1.3, 5)

    # Default status
    status = "SAFE"
    color = (0, 255, 0)      # green

    for (x, y, w, h) in hands:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 3)

        # APPROXIMATION: size of bounding box = hand distance
        if w > 180 or h > 180:         # hand is very close
            status = "DANGER"
            color = (0, 0, 255)        # red
        else:
            status = "SAFE"
            color = (0, 255, 0)        # green

    # Display warning text
    cv2.putText(frame, status, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

    # Show the output
    cv2.imshow("Hand Detection Safety System", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
