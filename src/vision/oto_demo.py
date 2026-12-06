import time, csv, math
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pymavlink import mavutil

print("=========================================================================")
print("  ARKEZIT OTONOM DEMO: KALKIS -> ROTA -> GPS KESINTISI -> VIO+EKF RAPOR")
print("=========================================================================")

master = mavutil.mavlink_connection('tcp:127.0.0.1:5762')
master.wait_heartbeat()
master.mav.request_data_stream_send(master.target_system, master.target_component, mavutil.mavlink.MAV_DATA_STREAM_ALL, 15, 1)

# 1. Otomatik GUIDED mod, ARM ve 15m Kalkis
master.set_mode_apm('GUIDED')
time.sleep(1)
master.arducopter_arm()
master.motors_armed_wait()
print("[1/4] Motorlar calisti (ARMED), 15 metreye kalkis yapiliyor...")
master.mav.command_long_send(master.target_system, master.target_component, mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, 15)

W, H = 640, 480
FOCAL_PX = (W / 2.0) / math.tan(math.radians(30.0))
lk_params = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.01))

np.random.seed(42)
ground_map = np.random.randint(45, 95, (3000, 3000), dtype=np.uint8)
for _ in range(9000):
    x, y = np.random.randint(0, 3000, 2)
    cv2.circle(ground_map, (x, y), int(np.random.randint(2, 24)), int(np.random.randint(135, 255)), -1)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

class SimpleKalman2D:
    def __init__(self, x0=0.0, y0=0.0):
        self.state = np.array([x0, y0, 0.0, 0.0], dtype=float)
        self.P = np.eye(4) * 0.5
        self.Q = np.diag([0.02, 0.02, 0.1, 0.1])
        self.R = np.diag([0.15, 0.15])
    def predict(self, dt):
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
        self.state = F @ self.state
        self.P = F @ self.P @ F.T + self.Q
    def update(self, mx, my):
        H_m = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
        y = np.array([mx, my]) - H_m @ self.state
        S = H_m @ self.P @ H_m.T + self.R
        K = self.P @ H_m.T @ np.linalg.inv(S)
        self.state = self.state + K @ y
        self.P = (np.eye(4) - K @ H_m) @ self.P
        return self.state[0], self.state[1]

def get_frame(px, py, alt, r, p):
    fov_m = max(10.0, alt * 1.15)
    ppm = 15.0
    cs = max(120, min(1400, int(fov_m * ppm)))
    cx = int(1500 + px * ppm + alt * math.tan(p) * ppm) % 1600 + 700
    cy = int(1500 + py * ppm + alt * math.tan(r) * ppm) % 1600 + 700
    h = cs // 2
    return clahe.apply(cv2.resize(ground_map[cy-h:cy+h, cx-h:cx+h], (W, H))), fov_m

raw_x = raw_y = None
kf = prev_gray = prev_pts = None
prev_r = prev_p = r = p = 0.0
logs = []
start_t = time.time()
last_t = last_print = start_t
stage = 0

while time.time() - start_t < 28:
    elapsed = time.time() - start_t
    if elapsed > 7 and stage == 0:
        print("[2/4] Irtifa alindi -> Yatay ucus rotasi (40m, 25m) veriliyor...")
        master.mav.set_position_target_local_ned_send(0, master.target_system, master.target_component, mavutil.mavlink.MAV_FRAME_LOCAL_NED, 0b0000111111111000, 40, 25, -15, 0, 0, 0, 0, 0, 0, 0, 0)
        stage = 1
    elif elapsed > 14 and stage == 1:
        print("[3/4] ELEKTRONIK HARP (GPS JAMMING): Uydu sinyali kesildi! VIO+EKF devrede...")
        master.param_set_send('SIM_GPS1_ENABLE', 0)
        stage = 2

    msg = master.recv_match(type=['LOCAL_POSITION_NED', 'ATTITUDE'], blocking=True, timeout=0.5)
    if not msg: continue
    if msg.get_type() == 'ATTITUDE':
        r, p = msg.roll, msg.pitch
    elif msg.get_type() == 'LOCAL_POSITION_NED':
        now = time.time()
        dt = max(0.01, now - last_t)
        last_t = now
        rx, ry, alt = msg.x, msg.y, max(1.0, -msg.z)
        if raw_x is None:
            raw_x, raw_y = rx, ry
            kf = SimpleKalman2D(rx, ry)
            prev_r, prev_p = r, p

        gray, fov_m = get_frame(rx, ry, alt, r, p)
        if prev_gray is not None and prev_pts is not None and len(prev_pts) > 8:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None, **lk_params)
            gn, go = nxt[st == 1], prev_pts[st == 1]
            if len(gn) > 5:
                flow = gn - go
                dx = np.median(flow[:, 0]) + FOCAL_PX * math.tan(p - prev_p)
                dy = np.median(flow[:, 1]) + FOCAL_PX * math.tan(r - prev_r)
                raw_x -= dx * (fov_m / W)
                raw_y -= dy * (fov_m / H)
                kf.predict(dt)
                fx, fy = kf.update(raw_x, raw_y)
                if stage >= 2:
                    master.mav.vision_position_estimate_send(int(now * 1e6), fx, fy, -alt, r, p, 0.0)
            else:
                kf.predict(dt)
                fx, fy = kf.state[0], kf.state[1]
        else:
            fx, fy = raw_x, raw_y

        prev_gray = gray.copy()
        prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=80, qualityLevel=0.15, minDistance=12)
        prev_r, prev_p = r, p
        err = np.hypot(rx - fx, ry - fy)
        logs.append((now - start_t, rx, ry, fx, fy, err, 0 if stage >= 2 else 1))

        if now - last_print >= 1.0:
            g_txt = "KESILDI (!)" if stage >= 2 else "AKTIF (3D)"
            print(f"Sure: {elapsed:>4.1f}s | GPS: {g_txt:<11} | Irtifa: {alt:>4.1f}m | VIO: ({fx:>5.1f}, {fy:>5.1f}) | Sapma: {err:>4.2f}m")
            last_print = now

print("\n[4/4] Test tamamlandi! Grafik ve CSV dogrudan Windows Masaustune kaydediliyor...")
plt.figure(figsize=(11, 4.5))
plt.subplot(1, 2, 1)
plt.plot([l[1] for l in logs], [l[2] for l in logs], 'b-', label='Referans Rota', linewidth=2)
plt.plot([l[3] for l in logs], [l[4] for l in logs], 'r--', label='Arkezit VIO + EKF', linewidth=2)
plt.title('2B Rota Takibi (GPS Kesintisi Altinda)'); plt.xlabel('X (m)'); plt.ylabel('Y (m)'); plt.legend(); plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot([l[0] for l in logs], [l[5] for l in logs], 'g-', linewidth=2)
plt.axvline(x=14, color='r', linestyle=':', label='GPS Kesinti Ani (14. sn)')
plt.title(f'Konum Sapma Hatasi (Ort: {np.mean([l[5] for l in logs]):.2f} m)'); plt.xlabel('Zaman (sn)'); plt.ylabel('Hata (m)'); plt.legend(); plt.grid(True)
plt.tight_layout()

plt.savefig('/mnt/c/Users/Can/Desktop/arkezit_vio_raporu.png', dpi=150)
with open('/mnt/c/Users/Can/Desktop/vio_ekf_telemetri.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['zaman_sn', 'gercek_x', 'gercek_y', 'ekf_vio_x', 'ekf_vio_y', 'sapma_m', 'gps_durum'])
    w.writerows([[round(x, 3) for x in row] for row in logs])

print("[BASARILI] Masaustunde olusturuldu: arkezit_vio_raporu.png ve vio_ekf_telemetri.csv")
