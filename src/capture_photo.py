import sys
import cv2

name = sys.argv[1]
cap = cv2.VideoCapture(0)
print("Espace : prendre la photo, q : quitter")
while True:
    ok, frame = cap.read()
    if not ok:
        break
    cv2.imshow("Capture", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 32:
        cv2.imwrite(name, frame)
        print("Enregistré :", name)
        break
    if key == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
