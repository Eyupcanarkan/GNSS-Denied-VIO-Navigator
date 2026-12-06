import time
import csv
import math
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pymavlink import mavutil

print("=========================================================================")
print("  ARKEZIT VISUAL-INERTIAL ODOMETRY (VIO) & EKF ENGINE v3.0")
print("  IMU Attitude Compensation + Multi-Scale Optical Flow")
print("=========================================================================")

master = mavutil.mavlink_connection('tcp:127.0.0.1:5762')
master.wait_heartbeat()
master.mav.request_data_stream_send(
    master.target_system, master.target_component,
    mavutil.mavlink.MAV_DATA_STREAM_ALL, 15, 1
)

W, H = 640, 480
FOV_DEG = 60.0
FOCAL_PX = (W / 2.0) / math.tan(math.radians(FOV_DEG / 2.0))

lk_params = dict(winSize=(21, 21), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.01))

# Yuksek cozunurluklu cok olcekli arazi haritasi
np.random.seed(42)
ground_map = np.random.randint(45, 95, (3000, 3000), dtype=np.uint8)
for _ in range(9000):
    x, y = np.random.randint(0, 3000, 2)
    r = np.random.randint(2, 24)
    cv2.circle(ground_map, (x, y), r, int(np.random.randint(135, 255)), -1)
for _ in range(1800):
    x1, y1 = np.random.randint(0, 3000, 2)
    x2, y2 = x1 + np.random.randint(-90, 90), y1 + np.random.randint(-90, 90)
    cv2.line(ground_map, (x1, y1), (x2, y2), 225, 2)

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

class SimpleKalman2D:
    """Konum ve hiz kestirimi icin hafif 2B Kalman Filtresi."""
    def __init__(self, x0=0.0, y0=0.0):
        self.state = np.array([x0, y0, 0.0, 0.0], dtype=float)  # [x, y, vx, vy]
        self.P = np.eye(4) * 0.5
        self.Q = np.diag([0.02, 0.02, 0.1, 0.1])
        self.R = np.diag([0.15, 0.15])

    def predict(self, dt):
        F = np.array([[1, 0, dt, 0],
                      [0, 1, 0, dt],
                      [0, 0, 1,  0],
                      [0, 0, 0,  1]], dtype=float)
        self.state = F @ self.state
        self.P = F @ self.P @ F.T + self.Q

    def update(self, meas_x, meas_y):
        H_mat = np.array([[1, 0, 0, 0],
                          [0, 1, 0, 0]], dtype=float)
        z = np.array([meas_x, meas_y], dtype=float)
        y = z - H_mat @ self.state
        S = H_mat @ self.P @ H_mat.T + self.R
        K = self.P @ H_mat.T @ np.linalg.inv(S)
        self.state = self.state + K @ y
        self.P = (np.eye(4) - K @ H_mat) @ self.P
        return self.state[0], self.state[1]

def get_camera_frame(pos_x, pos_y, alt, roll, pitch):
    fov_meters = max(10.0, alt * 1.15)
    px_per_meter = 15.0
    crop_size = max(120, min(1400, int(fov_meters * px_per_meter)))

    # Govde egimine (roll/pitch) bagli optik eksen kaymasi simülasyonu
    tilt_offset_x = alt * math.tan(pitch) * px_per_meter
    tilt_offset_y = alt * math.tan(roll) * px_per_meter

    cx = int(1500 + pos_x * px_per_meter + tilt_offset_x) % 1600 + 700
    cy = int(1500 + pos_y * px_per_meter + tilt_offset_y) % 1600 + 700
    half = crop_size // 2

    crop = ground_map[cy - half:cy + half, cx - half:cx + half]
    resized = cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)
    return clahe.apply(resized), fov_meters

raw_vo_x, raw_vo_y = None, None
kf = None
prev_gray, prev_pts = None, None
prev_roll, prev_pitch = 0.0, 0.0
roll, pitch = 0.0, 0.0
gps_status = "AKTIF (3D)"
last_t = time.time()
last_print = time.time()
logs = []

print(f"{'MOD':<7} | {'GPS DURUMU':<12} | {'IRTIFA':<6} | {'VIO KONUM (EKF)':<21} | {'SAPMA':<6} | {'NOKTA'}")
print("-" * 78)

try:
    while True:
        msg = master.recv_match(type=['LOCAL_POSITION_NED', 'GPS_RAW_INT', 'ATTITUDE'], blocking=True, timeout=1.0)
        if not msg:
            continue

        mtype = msg.get_type()
        if mtype == 'GPS_RAW_INT':
            gps_status = "AKTIF (3D)" if msg.fix_type >= 3 else "KESILDI (!)"
        elif mtype == 'ATTITUDE':
            roll, pitch = msg.roll, msg.pitch
        elif mtype == 'LOCAL_POSITION_NED':
            now = time.time()
            dt = max(0.01, now - last_t)
            last_t = now

            real_x, real_y, alt = msg.x, msg.y, max(1.0, -msg.z)
            if raw_vo_x is None:
                raw_vo_x, raw_vo_y = real_x, real_y
                kf = SimpleKalman2D(real_x, real_y)
                prev_roll, prev_pitch = roll, pitch

            curr_gray, fov_m = get_camera_frame(real_x, real_y, alt, roll, pitch)

            if prev_gray is not None and prev_pts is not None and len(prev_pts) > 8:
                next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None, **lk_params)
                good_new = next_pts[status == 1]
                good_old = prev_pts[status == 1]

                if len(good_new) > 5:
                    flow = good_new - good_old
                    dx_px = np.median(flow[:, 0])
                    dy_px = np.median(flow[:, 1])

                    # IMU Aci Telafisi (De-rotation): Govde egiminden kaynaklanan piksel kaymasini cikar
                    d_pitch = pitch - prev_pitch
                    d_roll = roll - prev_roll
                    rot_comp_x = FOCAL_PX * math.tan(d_pitch)
                    rot_comp_y = FOCAL_PX * math.tan(d_roll)

                    trans_dx_px = dx_px + rot_comp_x
                    trans_dy_px = dy_px + rot_comp_y

                    raw_vo_x -= trans_dx_px * (fov_m / W)
                    raw_vo_y -= trans_dy_px * (fov_m / H)

                    kf.predict(dt)
                    filt_x, filt_y = kf.update(raw_vo_x, raw_vo_y)

                    if "KESILDI" in gps_status:
                        master.mav.vision_position_estimate_send(
                            int(now * 1e6), filt_x, filt_y, -alt, roll, pitch, 0.0
                        )
                else:
                    kf.predict(dt)
                    filt_x, filt_y = kf.state[0], kf.state[1]
            else:
                filt_x, filt_y = raw_vo_x, raw_vo_y

            prev_gray = curr_gray.copy()
            prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=80, qualityLevel=0.15, minDistance=12)
            prev_roll, prev_pitch = roll, pitch

            err = np.hypot(real_x - filt_x, real_y - filt_y)
            logs.append((now, real_x, real_y, raw_vo_x, raw_vo_y, filt_x, filt_y, err, 0 if "KESILDI" in gps_status else 1))

            if now - last_print >= 0.5:
                n_pts = len(prev_pts) if prev_pts is not None else 0
                print(f"{'GUIDED':<7} | {gps_status:<12} | {alt:>4.1f}m | X:{filt_x:>6.2f} Y:{filt_y:>6.2f} | {err:>4.2f}m | {n_pts:>2d} pt")
                last_print = now

except KeyboardInterrupt:
    print("\n[KAYIT] VIO + EKF verileri CSV ve performans grafigi olarak kaydediliyor...")
    if len(logs) > 5:
        t0 = logs[0][0]
        csv_path = '/home/eyup/arkezit-gnss-denied-nav/evaluation/vio_ekf_telemetri.csv'
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['zaman_sn', 'gercek_x', 'gercek_y', 'ham_vo_x', 'ham_vo_y', 'ekf_vio_x', 'ekf_vio_y', 'sapma_m', 'gps_durum'])
            for r in logs:
                writer.writerow([round(r[0]-t0, 3), round(r[1], 3), round(r[2], 3), round(r[3], 3), round(r[4], 3), round(r[5], 3), round(r[6], 3), round(r[7], 3), r[8]])

        ts = [r[0] - t0 for r in logs]
        rx, ry = [r[1] for r in logs], [r[2] for r in logs]
        fx, fy = [r[5] for r in logs], [r[6] for r in logs]
        errs = [r[7] for r in logs]

        plt.figure(figsize=(11, 4.5))
        plt.subplot(1, 2, 1)
        plt.plot(rx, ry, 'b-', label='Referans Rota', linewidth=2)
        plt.plot(fx, fy, 'r--', label='Arkezit VIO + EKF', linewidth=2)
        plt.title('2B Rota Takibi (IMU Telafili VIO)')
        plt.xlabel('X (metre)'); plt.ylabel('Y (metre)'); plt.legend(); plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(ts, errs, 'g-', linewidth=2)
        plt.title(f'Konum Sapma Hatasi (Ort: {np.mean(errs):.2f} m)')
        plt.xlabel('Zaman (sn)'); plt.ylabel('Hata (metre)'); plt.grid(True)

        plt.tight_layout()
        png_path = '/home/eyup/arkezit-gnss-denied-nav/evaluation/arkezit_vio_raporu.png'
        plt.savefig(png_path, dpi=150)
        print(f"[OK] Grafik: {png_path}")
        print(f"[OK] Telemetri CSV: {csv_path}")
