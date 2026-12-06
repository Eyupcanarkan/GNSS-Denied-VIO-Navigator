import time
import math
import numpy as np
import cv2
from pymavlink import mavutil

print("==========================================================")
print("  ARKEZIT VISUAL ODOMETRY & GNSS-DENIED NAVIGATION v1.0")
print("==========================================================")
print("[1/3] ArduPilot ucus beynine baglaniliyor (127.0.0.1:5762)...")

# ArduPilot SITL ikincil telemetri portuna baglan
master = mavutil.mavlink_connection('tcp:127.0.0.1:5762')
master.wait_heartbeat()
print(f"[OK] Baglanti kuruldu! Sistem ID: {master.target_system}")

# Veri akislarini iste (Konum, Hiz, IMU)
master.mav.request_data_stream_send(
    master.target_system, master.target_component,
    mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1
)

# Sanal Alt Kamera (640x480) & Lucas-Kanade Optik Akis Parametreleri
W, H = 640, 480
lk_params = dict(winSize=(15, 15), maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

# Zemin dokusu uretici (Kameranin gordugu pist ve arazi dokusu)
np.random.seed(42)
ground_map = np.zeros((2000, 2000), dtype=np.uint8)
for _ in range(3500):
    x, y = np.random.randint(0, 2000, 2)
    r = np.random.randint(3, 18)
    cv2.circle(ground_map, (x, y), r, int(np.random.randint(120, 255)), -1)

def get_downward_camera_frame(pos_x, pos_y, alt):
    """Drone'un o anki konumuna ve irtifasina gore alt kamera goruntusu uretir."""
    scale = max(0.5, min(2.5, 10.0 / max(alt, 1.0)))
    cx = int(1000 + pos_x * 20) % 1400 + 300
    cy = int(1000 + pos_y * 20) % 1400 + 300
    half_w, half_h = int((W / 2) / scale), int((H / 2) / scale)
    crop = ground_map[cy - half_h:cy + half_h, cx - half_w:cx + half_w]
    if crop.size == 0:
        return np.zeros((H, W), dtype=np.uint8)
    return cv2.resize(crop, (W, H))

# Baslangic degiskenleri
vo_x, vo_y = 0.0, 0.0
prev_gray = None
prev_pts = None
last_time = time.time()

print("[2/3] Optik Akis (Lucas-Kanade) ozellik takibi baslatildi...")
print("[3/3] Canli Telemetri ve Gorsel Konum Karsilastirmasi:\n")
print(f"{'MOD':<10} | {'GPS DURUMU':<12} | {'IRTIFA':<8} | {'GORSEL KONUM (X, Y)':<24} | {'TAKIP NOKTASI'}")
print("-" * 82)

try:
    while True:
        msg = master.recv_match(type=['LOCAL_POSITION_NED', 'GPS_RAW_INT', 'HEARTBEAT'], blocking=True, timeout=1.0)
        if not msg:
            continue

        if msg.get_type() == 'GPS_RAW_INT':
            fix_type = msg.fix_type
            gps_status = "AKTIF (3D)" if fix_type >= 3 else "KESILDI (!)"

        if msg.get_type() == 'LOCAL_POSITION_NED':
            real_x = msg.x
            real_y = msg.y
            alt = -msg.z  # NED koordinatinda Z asagi yondur

            curr_gray = get_downward_camera_frame(real_x, real_y, alt)

            if prev_gray is None:
                prev_gray = curr_gray
                prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=80, qualityLevel=0.2, minDistance=10)
                continue

            if prev_pts is not None and len(prev_pts) > 10:
                next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None, **lk_params)
                good_new = next_pts[status == 1]
                good_old = prev_pts[status == 1]

                if len(good_new) > 5:
                    # Piksel kaymasindan metre cinsinden yer degistirme hesabi
                    flow = good_new - good_old
                    mean_dx = np.median(flow[:, 0])
                    mean_dy = np.median(flow[:, 1])

                    # Irtifa olceklemesi ile metreye cevir
                    meter_per_px = (alt / 10.0) * 0.05
                    vo_x -= mean_dx * meter_per_px
                    vo_y -= mean_dy * meter_per_px

                    # GPS kesildiginde otopilota VISION_POSITION_ESTIMATE gonder
                    if 'gps_status' in locals() and "KESILDI" in gps_status:
                        usec = int(time.time() * 1e6)
                        master.mav.vision_position_estimate_send(
                            usec, vo_x, vo_y, -alt, 0.0, 0.0, 0.0
                        )

                prev_gray = curr_gray.copy()
                prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=80, qualityLevel=0.2, minDistance=10)
            else:
                prev_gray = curr_gray.copy()
                prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=80, qualityLevel=0.2, minDistance=10)

            now = time.time()
            if now - last_time >= 0.5:
                g_str = gps_status if 'gps_status' in locals() else "BEKLENIYOR"
                n_pts = len(prev_pts) if prev_pts is not None else 0
                print(f"{'GUIDED':<10} | {g_str:<12} | {alt:>5.1f} m | X:{vo_x:>6.2f}m  Y:{vo_y:>6.2f}m | {n_pts:>2d} nokta")
                last_time = now

except KeyboardInterrupt:
    print("\n[BILGI] Arkezit Gorsel Seyrusefer modulu durduruldu.")
