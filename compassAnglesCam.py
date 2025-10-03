# face_tracker_with_heading.py
import cv2
import mediapipe as mp
import socket
import time
import math

# -------- CONFIG ----------
UDP_IP = "192.168.71.158"   # <- set your ESP IP
UDP_PORT = 4210
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

CENTER_ZONE_WIDTH = 100       # pixels: dead zone for "center"
DELTA_ANGLE = 10              # degrees to rotate when face is off-center
CMD_COOLDOWN = 0.8            # seconds between commands to ESP (avoid flooding)
UDP_TIMEOUT = 1.5

# -------- SETUP ----------
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.settimeout(UDP_TIMEOUT)

mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6)

last_cmd_time = 0.0
current_heading_debug = None
target_heading_debug = None

# --------- HELPERS ----------
def get_compass_dir(heading):
    # heading: 0..360
    h = heading % 360
    if h >= 337.5 or h < 22.5: return "N"
    if h < 67.5: return "NE"
    if h < 112.5: return "E"
    if h < 157.5: return "SE"
    if h < 202.5: return "S"
    if h < 247.5: return "SW"
    if h < 292.5: return "W"
    return "NW"

def get_heading_from_esp():
    global current_heading_debug
    try:
        sock.sendto(b"GET_HEADING", (UDP_IP, UDP_PORT))
        data, _ = sock.recvfrom(1024)
        heading = float(data.decode())
        current_heading_debug = heading
        return heading
    except socket.timeout:
        print("[WARN] GET_HEADING timeout")
        return None
    except Exception as e:
        print("[ERR] get_heading:", e)
        return None

def send_rotate_to(angle):
    global target_heading_debug, last_cmd_time
    target_heading_debug = angle % 360
    cmd = f"ROTATE_TO:{int(target_heading_debug)}"
    try:
        sock.sendto(cmd.encode(), (UDP_IP, UDP_PORT))
        last_cmd_time = time.time()
        print("[CMD]", cmd)
    except Exception as e:
        print("[ERR] send_rotate_to:", e)

# -------- MAIN LOOP ----------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(frame_rgb)

        # Draw center line
        cx_frame = FRAME_WIDTH // 2
        cv2.line(frame, (cx_frame, 0), (cx_frame, FRAME_HEIGHT), (200,200,200), 1)

        if results.detections:
            # only handle first face (you can expand later)
            d = results.detections[0]
            bbox = d.location_data.relative_bounding_box
            x = int(bbox.xmin * FRAME_WIDTH)
            y = int(bbox.ymin * FRAME_HEIGHT)
            w = int(bbox.width * FRAME_WIDTH)
            h = int(bbox.height * FRAME_HEIGHT)
            cx = x + w // 2
            cy = y + h // 2

            # Draw box + center
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.circle(frame, (cx, cy), 5, (0,0,255), -1)

            # Decide if we should send rotation (respect cooldown)
            offset = cx - cx_frame
            if abs(offset) > CENTER_ZONE_WIDTH:
                now = time.time()
                if now - last_cmd_time >= CMD_COOLDOWN:
                    # Determine rotation direction: left negative offset => rotate left (negative angle)
                    delta = -DELTA_ANGLE if offset < 0 else DELTA_ANGLE

                    # Query current heading once
                    cur = get_heading_from_esp()
                    if cur is not None:
                        target = (cur + delta) % 360
                        send_rotate_to(target)
            # else: face is centered — do nothing for now

        # Debug overlay: heading, target, compass dir
        if current_heading_debug is not None:
            dirstr = get_compass_dir(current_heading_debug)
            cv2.putText(frame, f"Heading: {current_heading_debug:.1f} deg ({dirstr})",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        if target_heading_debug is not None:
            cv2.putText(frame, f"Target: {target_heading_debug:.1f} deg",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        # show
        cv2.imshow("Face Tracking + Compass Debug", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    sock.close()
