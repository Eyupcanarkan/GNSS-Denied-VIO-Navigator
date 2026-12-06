import time
import csv
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pymavlink import mavutil

print("=========================================================================")
print("  ARKEZIT VISUAL ODOMETRY & GNSS-DENIED NAVIGATION v2.0 (PROTOTYPE)")
print("=========================================================================")

master = mavutil.mavlink_connection('tcp:127.0.0.1:5762')
master.wait_heartbeat()
master.mav.request_data_stream_send(
    master.target_system, master.target_component,
    mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1
)

W, H = 640, 480
lk_params = dict(winSize=(21, 21), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.01))

# Yuksek cozunurluklu cok olcekli arazi haritasi (Her irtifada doku saglar)
np.random.seed(42)
ground_map = np.random.randint(40, 90, (3000, 3000), dtype=np.uint8)
for _ in range(8000):
    x, y = np.random.randint(0, 3000, 2)
    r = np.random.randint(2, 25)
    cv2.circle(ground_map, (x, y), r, int(np.random.randint(130, 255)), -1)
for _ in range(1500):
    x1, y1 = np.random.randint(0, 3000, 2)
    x2, y2 = x1 + np.random.randint(-80, 80), y1 + np.random.randint(-80, 80)
    cv2.line(ground_map, (x1, y1), (x2, y2), 220, 2)

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def get_camera_frame(pos_x, pos_y, alt):
    # Irtifaya gore gorus alani (FOV = 60 derece)
    fov_meters = max(10.0, alt * 1.15)
    px_per_meter = 15.0
    crop_size = int(fov_meters * px_per_meter)
    crop_size = max(120, min(1400, crop_size))

    cx = int(1500 + pos_x * px_per_meter) % 1600 + 700
    cy = int(1500 + pos_y * px_per_meter) % 1600 + 700
    half = crop_size // 2

    crop = ground_map[cy - half:cy + half, cx - half:cx + half]
    resized = cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)
    return clahe.apply(resized), fov_meters

vo_x, vo_y = None, None
prev_gray, prev_pts = None, None
gps_status = "AKTIF (3D)"
last_print = time.time()
logs = []

print(f"{'MOD':<8} | {'GPS DURUMU':<12} | {'IRTIFA':<7} | {'GORSEL KONUM (X,Y)':<21} | {'SAPMA':<7} | {'NOKTA'}")
print("-" * 80)

try:
    while True:
        msg = master.recv_match(type=['LOCAL_POSITION_NED', 'GPS_RAW_INT'], blocking=True, timeout=1.0)
        if not msg:
            continue

        if msg.get_type() == 'GPS_RAW_INT':
            gps_status = "AKTIF (3D)" if msg.fix_type >= 3 else "KESILDI (!)"

        if msg.get_type() == 'LOCAL_POSITION_NED':
            real_x, real_y, alt = msg.x, msg.y, max(1.0, -msg.z)
            if vo_x is None:
                vo_x, vo_y = real_x, real_y

            curr_gray, fov_m = get_camera_frame(real_x, real_y, alt)

            if prev_gray is not None and prev_pts is not None and len(prev_pts) > 8:
                next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None, **lk_params)
                good_new = next_pts[status == 1]
                good_old = prev_pts[status == 1]

                if len(good_new) > 5:
                    flow = good_new - good_old
                    dx_px = np.median(flow[:, 0])
                    dy_px = np.median(flow[:, 1])

                    # Piksel hareketini gercek metreye donustur
                    vo_x -= dx_px * (fov_m / W)
                    vo_y -= dy_px * (fov_m / H)

                    if "KESILDI" in gps_status:
                        master.mav.vision_position_estimate_send(
                            int(time.time() * 1e6), vo_x, vo_y, -alt, 0.0, 0.0, 0.0
                        )

            prev_gray = curr_gray.copy()
            prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=80, qualityLevel=0.15, minDistance=12)

            err = np.hypot(real_x - vo_x, real_y - vo_y)
            logs.append((time.time(), real_x, real_y, vo_x, vo_y, err, 0 if "KESILDI" in gps_status else 1))

            if time.time() - last_print >= 0.5:
                n_pts = len(prev_pts) if prev_pts is not None else 0
                print(f"{'GUIDED':<8} | {gps_status:<12} | {alt:>5.1f}m | X:{vo_x:>6.2f} Y:{vo_y:>6.2f} | {err:>5.2f}m | {n_pts:>2d} pt")
                last_print = time.time()

except KeyboardInterrupt:
    print("\n[KAYIT] Ucus verileri ve performans grafigi olusturuluyor...")
    if len(logs) > 5:
        t0 = logs[0][0]
        ts = [r[0] - t0 for r in logs]
        rx, ry = [r[1] for r in logs], [r[2] for r in logs]
        vx, vy = [r[3] for r in logs], [r[4] for r in logs]
        errs = [r[5] for r in logs]

        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(rx, ry, 'b-', label='Referans Rota', linewidth=2)
        plt.plot(vx, vy, 'r--', label='Arkezit Gorsel Seyrusefer', linewidth=2)
        plt.title('2B Rota Takibi (GPS Kesintisi Altinda)')
        plt.xlabel('X (metre)'); plt.ylabel('Y (metre)'); plt.legend(); plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(ts, errs, 'g-', linewidth=2)
        plt.title(f'Konum Sapma Hatasi (Ort: {np.mean(errs):.2f} m)')
        plt.xlabel('Zaman (sn)'); plt.ylabel('Hata (metre)'); plt.grid(True)

        plt.tight_layout()
        out_path = '/home/eyup/arkezit-gnss-denied-nav/evaluation/test_raporu.png'
        plt.savefig(out_path, dpi=150)
        print(f"[BASARILI] Grafik kaydedildi: {out_path}")
