# điều khiển động cơ - bản gọn (1 file)
"""
FINAL-PROJECT XỬ LÝ ẢNH - GVHD: GVC. TS. Nguyễn Văn Thái (HCMUTE)
Đề tài: Hệ thống giao diện không chạm điều khiển động cơ DC qua xử lý ảnh kinh điển
Tác giả: Hoàng Anh Dũng - 24151117
OpenCV chỉ dùng: đọc webcam, resize, vẽ, findContours, convexHull, convexityDefects.
"""
import math
import time
from collections import deque
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np

# ============================== 0. CẤU HÌNH ==================================
CAM_INDEX, PROC_W, PROC_H, SCALE = 0, 320, 240, 2
GAUSS_SIZE, GAUSS_SIGMA, SE_RADIUS = 5, 1.0, 2
MIN_HAND_AREA = 2500                 # diện tích tối thiểu (pixel) để coi là bàn tay
DEFECT_ANGLE_MAX = 90.0              # góc khe giữa 2 ngón < 90 độ
ONE_FINGER_RATIO = 1.75              # phân biệt 1 ngón / nắm tay khi không có khe
D_MIN, D_MAX = 60.0, 260.0           # khoảng cách 2 tay (pixel) -> PWM 0..255
PWM_DEFAULT, PWM_SMOOTH = 150, 0.3
VOTE_N, HOLD_S, LOCK_S = 12, 1.0, 1.5    # lọc đa số, thời gian giữ để đổi số, khóa sau khi đổi
SERIAL_PORT, BAUD, HEARTBEAT_S = "COM14", 9600, 0.2
HSV_DEFAULT = {"Hmin": 340, "Hmax": 50, "Smin": 40, "Smax": 200, "Vmin": 60, "Vmax": 255}
CALIB_BOX, WINDOW_S = 30, 20.0

FINGER_CMD = {1: "QUAY THUAN", 2: "QUAY NGHICH", 3: "DUNG"}
CMD_INFO = {"QUAY THUAN": ("QUAY THUẬN", "#1b8a3a", "F", 1),
            "QUAY NGHICH": ("QUAY NGHỊCH", "#d9822b", "R", -1),
            "DUNG": ("DỪNG", "#c0392b", "S", 0)}


# ========================= 1. RGB -> HSV (tự lập trình) ======================
def bgr_to_hsv(img):
    """V = max(R,G,B); S = (V - min)/V; H (độ) tính theo kênh lớn nhất."""
    f = img.astype(np.float32)
    B, G, R = f[..., 0], f[..., 1], f[..., 2]
    V = np.maximum(np.maximum(R, G), B)
    delta = V - np.minimum(np.minimum(R, G), B)
    S = np.zeros_like(V)
    np.divide(delta, V, out=S, where=V > 0)
    S *= 255.0
    H = np.zeros_like(V)
    d = np.where(delta > 0, delta, 1.0)
    r_max = (delta > 0) & (V == R)
    g_max = (delta > 0) & (V == G) & ~r_max
    b_max = (delta > 0) & ~r_max & ~g_max
    H[r_max] = (60.0 * (G - B) / d)[r_max] % 360.0
    H[g_max] = (60.0 * (B - R) / d + 120.0)[g_max]
    H[b_max] = (60.0 * (R - G) / d + 240.0)[b_max]
    return H, S, V


# ===================== 2. LÀM MƯỢT BẰNG MẶT NẠ GAUSSIAN =======================
def gaussian_kernel(size, sigma):
    """G(x, y) = exp(-(x^2 + y^2) / (2 sigma^2)), chuẩn hóa tổng = 1."""
    r = size // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    k = np.exp(-(x ** 2 + y ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


def convolve(img, k):
    """Nhân chập: out(x, y) = sum_s sum_t w(s, t) * f(x+s, y+t)."""
    ph, pw = k.shape[0] // 2, k.shape[1] // 2
    f = img.astype(np.float32)
    p = np.pad(f, ((ph, ph), (pw, pw)) + ((0, 0),) * (f.ndim - 2), mode="edge")
    H, W = f.shape[:2]
    out = np.zeros_like(f)
    for i in range(k.shape[0]):
        for j in range(k.shape[1]):
            out += k[i, j] * p[i:i + H, j:j + W]
    return out


# ============== 3. PHÂN NGƯỠNG MÀU DA -> ẢNH NHỊ PHÂN =========================
def skin_mask(img, p):
    H, S, V = bgr_to_hsv(img)
    if p["Hmin"] <= p["Hmax"]:
        h_ok = (H >= p["Hmin"]) & (H <= p["Hmax"])
    else:                                    # Hue là góc: màu da quấn qua 0 độ
        h_ok = (H >= p["Hmin"]) | (H <= p["Hmax"])
    m = h_ok & (S >= p["Smin"]) & (S <= p["Smax"]) & (V >= p["Vmin"]) & (V <= p["Vmax"])
    return m.astype(np.uint8) * 255


# ===================== 4. HÌNH THÁI HỌC (Chương 9) ===========================
def disk_se(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype(np.uint8)


def erode(A, se):
    """A ⊖ B: giữ điểm khi B đặt tại đó nằm hoàn toàn trong A (AND)."""
    ph, pw = se.shape[0] // 2, se.shape[1] // 2
    a = A > 0
    p = np.pad(a, ((ph, ph), (pw, pw)), constant_values=True)
    out = np.ones_like(a)
    for i, j in zip(*np.nonzero(se)):
        out &= p[i:i + a.shape[0], j:j + a.shape[1]]
    return out.astype(np.uint8) * 255


def dilate(A, se):
    """A ⊕ B: bật điểm khi B (phản xạ) đặt tại đó chạm vào A (OR)."""
    ph, pw = se.shape[0] // 2, se.shape[1] // 2
    a = A > 0
    p = np.pad(a, ((ph, ph), (pw, pw)), constant_values=False)
    out = np.zeros_like(a)
    for i, j in zip(*np.nonzero(se[::-1, ::-1])):
        out |= p[i:i + a.shape[0], j:j + a.shape[1]]
    return out.astype(np.uint8) * 255


def opening(A, se):  # (A ⊖ B) ⊕ B: xóa nhiễu hạt
    return dilate(erode(A, se), se)


def closing(A, se):  # (A ⊕ B) ⊖ B: lấp lỗ trong bàn tay
    return erode(dilate(A, se), se)


# =============== 5. KHOẢNG CÁCH, DIỆN TÍCH, MÔ-MEN, GÓC ======================
def euclidean(p1, p2):
    """D = sqrt((x1 - x2)^2 + (y1 - y2)^2)"""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def polygon_area(cnt):
    """Diện tích đa giác (công thức Shoelace)."""
    x, y = cnt[:, 0, 0].astype(float), cnt[:, 0, 1].astype(float)
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def centroid(region):
    """M_pq = sum x^p y^q I(x,y);  cx = M10/M00, cy = M01/M00"""
    I = (region > 0).astype(np.float64)
    ys, xs = np.mgrid[0:I.shape[0], 0:I.shape[1]]
    M00 = I.sum()
    return M00, ((xs * I).sum() / M00, (ys * I).sum() / M00) if M00 else None


def angle_at(far, start, end):
    """Định lý hàm cos: cos(θ) = (b^2 + c^2 - a^2) / (2bc)"""
    a, b, c = euclidean(start, end), euclidean(far, start), euclidean(far, end)
    if b * c == 0:
        return 180.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (b * b + c * c - a * a) / (2 * b * c)))))


# ============== 6. ĐẾM NGÓN (Convex Hull + Convexity Defects) ================
def count_fingers(cnt, area, c, depth_ratio):
    hull = cv2.convexHull(cnt)
    gaps = []
    try:
        defects = cv2.convexityDefects(cnt, cv2.convexHull(cnt, returnPoints=False))
    except cv2.error:
        defects = None
    if defects is not None:
        for s, e, f, d in np.asarray(defects).reshape(-1, 4):
            start, end, far = tuple(cnt[s][0]), tuple(cnt[e][0]), tuple(cnt[f][0])
            if d / 256.0 > depth_ratio * math.sqrt(area) and angle_at(far, start, end) < DEFECT_ANGLE_MAX:
                gaps.append(far)
    if gaps:
        return min(len(gaps) + 1, 5), gaps, hull
    upper = cnt.reshape(-1, 2)
    upper = upper[upper[:, 1] < c[1]]           # 0 khe: 1 ngón hay nắm tay?
    if len(upper) == 0:
        return 0, gaps, hull
    d_max = max(euclidean(p, c) for p in upper)
    return (1 if d_max / math.sqrt(area / math.pi) > ONE_FINGER_RATIO else 0), gaps, hull


# =========================== 7. XỬ LÝ 1 KHUNG HÌNH ===========================
GAUSS_K, SE = gaussian_kernel(GAUSS_SIZE, GAUSS_SIGMA), disk_se(SE_RADIUS)


def process_frame(frame, p, roi_top, depth_ratio):
    smooth = np.clip(convolve(frame, GAUSS_K), 0, 255).astype(np.uint8)
    mask = skin_mask(smooth, p)
    mask[:int(PROC_H * roi_top), :] = 0                    # bỏ phần trên (tránh mặt)
    mask = closing(opening(mask, SE), SE)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    big = sorted([(polygon_area(c), c) for c in contours if polygon_area(c) >= MIN_HAND_AREA],
                 key=lambda t: -t[0])[:2]
    hands = []
    for _, c in big:
        region = np.zeros_like(mask)
        cv2.drawContours(region, [c], -1, 255, cv2.FILLED)
        m00, cen = centroid(region)
        hands.append({"cnt": c, "area": m00, "c": cen, "gaps": [], "hull": None})
    res = {"hands": hands, "fingers": None, "distance": None}
    if len(hands) == 1:
        h = hands[0]
        res["fingers"], h["gaps"], h["hull"] = count_fingers(h["cnt"], h["area"], h["c"], depth_ratio)
    elif len(hands) == 2:
        res["distance"] = euclidean(hands[0]["c"], hands[1]["c"])
    return res


# ============================= 8. ĐỘNG CƠ (Serial) ===========================
class Motor:
    def __init__(self):
        self.ser, self.direction, self.pwm, self.rpm = None, "DUNG", float(PWM_DEFAULT), None
        self.rx, self.t_send = b"", 0.0

    def connect(self, port):
        import serial
        self.ser = serial.Serial(port, BAUD, timeout=0)
        time.sleep(2)                                     # Mega tự reset khi mở cổng
        self.direction = "DUNG"
        self.send()

    def out_pwm(self):
        return 0 if self.direction == "DUNG" else int(self.pwm)

    def send(self):
        if self.ser:
            self.ser.write(f"{CMD_INFO[self.direction][2]},{self.out_pwm()}\n".encode())
            self.t_send = time.time()

    def tick(self):
        """Gửi lại lệnh mỗi 0.2 s và đọc dòng "RPM,x" Arduino gửi về."""
        if not self.ser:
            return
        if time.time() - self.t_send >= HEARTBEAT_S:
            self.send()
        self.rx += self.ser.read(self.ser.in_waiting or 1)
        while b"\n" in self.rx:
            line, self.rx = self.rx.split(b"\n", 1)
            if line.startswith(b"RPM,"):
                try:
                    self.rpm = float(line[4:])
                except ValueError:
                    pass

    def close(self):
        self.direction = "DUNG"
        self.send()
        if self.ser:
            self.ser.close()
            self.ser = None


# ================================ 9. GIAO DIỆN ===============================
def to_photo(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return tk.PhotoImage(data=b"P6 %d %d 255\n" % (rgb.shape[1], rgb.shape[0]) + rgb.tobytes())


class App:
    def __init__(self, root):
        self.root, self.motor, self.frame = root, Motor(), None
        self.hist = deque(maxlen=VOTE_N)          # số ngón các khung gần nhất (lọc đa số)
        self.cand, self.t_cand, self.t_change, self.hold = None, time.time(), 0.0, 0.0
        self.log, self.t0 = deque(maxlen=3000), time.time()
        self.cap = cv2.VideoCapture(CAM_INDEX)
        root.title("Điều khiển động cơ DC bằng cử chỉ tay - 24151117")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.build()
        self.loop()

    def build(self):
        self.cam = ttk.Label(self.root)
        self.cam.grid(row=0, column=0, padx=8, pady=8)
        p = ttk.Frame(self.root, padding=4)
        p.grid(row=0, column=1, sticky="n", pady=8)
        self.mode = tk.StringVar()
        ttk.Label(p, textvariable=self.mode, font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.cmd = tk.Label(p, font=("Segoe UI", 16, "bold"), fg="white", width=18, pady=4)
        self.cmd.pack(fill="x", pady=4)
        self.info = tk.StringVar()
        ttk.Label(p, textvariable=self.info, justify="left").pack(anchor="w")

        row = ttk.Frame(p)
        row.pack(fill="x", pady=6)
        try:
            from serial.tools.list_ports import comports
            ports = [x.device for x in comports()]
        except Exception:
            ports = []
        self.port = tk.StringVar(value=SERIAL_PORT)
        ttk.Combobox(row, textvariable=self.port, values=ports, width=8).pack(side="left")
        self.btn = ttk.Button(row, text="Kết nối", command=self.toggle)
        self.btn.pack(side="left", padx=4)
        tk.Button(row, text="DỪNG", bg="#c0392b", fg="white", command=self.estop).pack(side="right")

        row = ttk.Frame(p)
        row.pack(fill="x")
        ttk.Button(row, text="Hiệu chuẩn màu da", command=self.calibrate).pack(side="left")
        ttk.Button(row, text="Lưu đồ thị", command=self.save_plot).pack(side="left", padx=4)

        g = ttk.Frame(p)
        g.pack(pady=4)
        self.vars = {k: tk.DoubleVar(value=v) for k, v in HSV_DEFAULT.items()}
        self.vars["Độ sâu khe"] = tk.DoubleVar(value=0.20)
        self.vars["Bỏ phần trên"] = tk.DoubleVar(value=0.0)
        lim = {"Hmin": 360, "Hmax": 360, "Độ sâu khe": 0.4, "Bỏ phần trên": 0.7}
        for i, (k, v) in enumerate(self.vars.items()):
            tk.Scale(g, from_=0, to=lim.get(k, 255), resolution=1 if k in HSV_DEFAULT else 0.01,
                     orient="horizontal", length=150, label=k, variable=v).grid(row=i // 2, column=i % 2)

        self.plot = ttk.Label(self.root)
        self.plot.grid(row=1, column=0, columnspan=2, padx=8, pady=(0, 8))

    # ---------------------------------------------------------- điều khiển
    def toggle(self):
        if self.motor.ser:
            self.motor.close()
            self.btn.config(text="Kết nối")
            return
        try:
            self.motor.connect(self.port.get().strip())
            self.btn.config(text="Ngắt kết nối")
        except Exception as e:
            messagebox.showerror("Không mở được cổng", f"{e}\n\nĐóng Serial Monitor, rút/cắm lại USB rồi thử lại.")

    def estop(self):
        self.motor.direction = "DUNG"
        self.motor.send()

    def calibrate(self):
        """Ngưỡng = trung bình ± 2.5 độ lệch chuẩn của vùng da trong ô vuông giữa ảnh."""
        if self.frame is None:
            return
        cx, cy, b = PROC_W // 2, PROC_H // 2, CALIB_BOX
        H, S, V = bgr_to_hsv(convolve(self.frame[cy - b:cy + b, cx - b:cx + b], GAUSS_K))
        rad = np.radians(H)
        h_mean = math.degrees(math.atan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360
        w = max(2.5 * ((H - h_mean + 180) % 360 - 180).std(), 10)    # Hue là góc nên tính có quấn
        self.vars["Hmin"].set(int((h_mean - w) % 360))
        self.vars["Hmax"].set(int((h_mean + w) % 360))
        for n, ch, mw in (("S", S, 30), ("V", V, 60)):
            w = max(2.5 * ch.std(), mw)
            self.vars[n + "min"].set(int(max(0, ch.mean() - w)))
            self.vars[n + "max"].set(int(min(255, ch.mean() + w)))

    def gear(self, res):
        """Nhớ số: đổi số khi giữ yên cùng số ngón >= HOLD_S (dừng: HOLD_S/2, không bị khóa);
        sau khi đổi, lệnh quay bị khóa LOCK_S giây nên hạ tay không làm đổi số."""
        self.hist.append(res["fingers"] if len(res["hands"]) == 1 else None)
        vals = [f for f in self.hist if f is not None]
        f = max(set(vals), key=vals.count) if vals else None
        if f not in FINGER_CMD or vals.count(f) < 0.6 * len(self.hist):
            f = None
        now = time.time()
        if f != self.cand:
            self.cand, self.t_cand = f, now
        stop = f is not None and FINGER_CMD[f] == "DUNG"
        if not stop and now - self.t_change < LOCK_S:
            self.t_cand = now
        need = HOLD_S * (0.5 if stop else 1.0)
        self.hold = min((now - self.t_cand) / need, 1.0) if f is not None else 0.0
        if self.hold >= 1.0 and FINGER_CMD[f] != self.motor.direction:
            self.motor.direction, self.t_change = FINGER_CMD[f], now
            self.motor.send()

    def speed(self, res):
        """2 tay: ánh xạ khoảng cách D -> PWM, lọc EMA cho mượt."""
        t = (min(max(res["distance"], D_MIN), D_MAX) - D_MIN) / (D_MAX - D_MIN) * 255.0
        old = int(self.motor.pwm)
        self.motor.pwm = (1 - PWM_SMOOTH) * self.motor.pwm + PWM_SMOOTH * t
        if int(self.motor.pwm) != old:
            self.motor.send()

    # ------------------------------------------------------------- hiển thị
    def draw(self, res):
        out = self.frame.copy()
        for h in res["hands"]:
            cv2.drawContours(out, [h["cnt"]], -1, (0, 255, 0), 1)
            if h["hull"] is not None:
                cv2.drawContours(out, [h["hull"]], -1, (255, 0, 0), 1)
            for g in h["gaps"]:
                cv2.circle(out, (int(g[0]), int(g[1])), 4, (0, 255, 255), -1)
            cv2.circle(out, (int(h["c"][0]), int(h["c"][1])), 4, (0, 0, 255), -1)
        if res["distance"] is not None:
            p1, p2 = [tuple(int(v) for v in h["c"]) for h in res["hands"]]
            cv2.line(out, p1, p2, (0, 255, 255), 2)
        cx, cy, b = PROC_W // 2, PROC_H // 2, CALIB_BOX
        cv2.rectangle(out, (cx - b, cy - b), (cx + b, cy + b), (200, 200, 200), 1)
        y = int(PROC_H * self.vars["Bỏ phần trên"].get())
        if y:
            cv2.line(out, (0, y), (PROC_W, y), (128, 128, 128), 1)
        self.photo = to_photo(cv2.resize(out, None, fx=SCALE, fy=SCALE))
        self.cam.config(image=self.photo)

        m = self.motor
        name, color = CMD_INFO[m.direction][:2]
        self.cmd.config(text=name, bg=color)
        n = len(res["hands"])
        self.mode.set(["Không thấy tay", "GÀI SỐ (1 tay)", "ĐIỀU TỐC (2 tay)"][n])
        extra = f"Số ngón: {res['fingers']}" if n == 1 else (f"Khoảng cách: {res['distance']:.0f} px" if n == 2 else "")
        lock = LOCK_S - (time.time() - self.t_change)
        hold = (f"Khóa cử chỉ: còn {lock:.1f} s" if lock > 0 and self.cand != 3 else
                f"Đang giữ {self.cand} ngón: {self.hold * 100:.0f}%" if self.cand else "Chờ lệnh")
        self.info.set(f"PWM: {m.out_pwm()} / 255     RPM: {'--' if m.rpm is None else f'{m.rpm:+.1f}'}\n"
                      f"{extra}\n{hold}\n{'Đã kết nối ' + self.port.get() if m.ser else 'CHƯA KẾT NỐI ARDUINO'}")

    def draw_plot(self):
        W, H, x0, y0 = 980, 220, 50, 28
        x1, y1 = W - 20, H - 28
        img = np.full((H, W, 3), 255, np.uint8)
        t_hi = max(WINDOW_S, time.time() - self.t0)
        t_lo = t_hi - WINDOW_S
        data = [d for d in self.log if d[0] >= t_lo]
        rmax = max([60.0] + [math.ceil(abs(r) / 20) * 20 for _, r in data])
        ym, half = (y0 + y1) / 2, (y1 - y0) / 2
        font = cv2.FONT_HERSHEY_SIMPLEX
        for f in (-1, -0.5, 0, 0.5, 1):
            y = int(ym - f * half)
            cv2.line(img, (x0, y), (x1, y), (150, 150, 150) if f == 0 else (220, 220, 220), 1)
            cv2.putText(img, f"{f * rmax:.0f}", (8, y + 4), font, 0.4, (180, 80, 0), 1, cv2.LINE_AA)
        for k in range(int(math.ceil(t_lo / 5) * 5), int(t_hi) + 1, 5):
            x = int(x0 + (k - t_lo) / WINDOW_S * (x1 - x0))
            cv2.line(img, (x, y0), (x, y1), (220, 220, 220), 1)
            cv2.putText(img, f"{k}s", (x - 10, y1 + 16), font, 0.4, (80, 80, 80), 1, cv2.LINE_AA)
        if len(data) >= 2:
            pts = [[int(x0 + (t - t_lo) / WINDOW_S * (x1 - x0)), int(ym - r / rmax * half)] for t, r in data]
            cv2.polylines(img, [np.array(pts, np.int32)], False, (180, 80, 0), 2, cv2.LINE_AA)
        cv2.putText(img, "Duong dap ung: toc do do tu encoder (RPM)", (x0, 18), font, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        self.plot_img = img
        self.plot_photo = to_photo(img)
        self.plot.config(image=self.plot_photo)

    def save_plot(self):
        ok, buf = cv2.imencode(".png", self.plot_img)
        if ok:
            name = time.strftime("do_thi_rpm_%H%M%S.png")
            open(name, "wb").write(buf.tobytes())
            messagebox.showinfo("Đã lưu", name)

    # ------------------------------------------------------------ vòng lặp
    def loop(self):
        ok, frame = self.cap.read()
        if ok:
            self.frame = cv2.resize(cv2.flip(frame, 1), (PROC_W, PROC_H))
            p = {k: self.vars[k].get() for k in HSV_DEFAULT}
            res = process_frame(self.frame, p, self.vars["Bỏ phần trên"].get(), self.vars["Độ sâu khe"].get())
            self.gear(res)
            if res["distance"] is not None:
                self.speed(res)
            self.draw(res)
        self.motor.tick()
        if self.motor.rpm is not None:
            self.log.append((time.time() - self.t0, self.motor.rpm))
        self.draw_plot()
        self.root.after(5, self.loop)

    def close(self):
        self.motor.close()
        self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
