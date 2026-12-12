import json
import os
from collections import deque
import numpy as np
import sounddevice as sd
import tkinter as tk
from tkinter import ttk, messagebox
import pystray
from PIL import Image, ImageDraw

SR = 48000
HOP = 512
FRAME = 1024
WIN = np.sqrt(np.hanning(FRAME + 1)[:-1]).astype(np.float32)

BINS = FRAME // 2 + 1
FREQ = np.arange(BINS) * SR / FRAME
BAND = np.ones(BINS, np.float32)
BAND[FREQ < 90] = 0.0
BAND[FREQ > 10000] = 0.1
VOICE = (FREQ > 100) & (FREQ < 4000)

EQ_BANDS = [63, 125, 250, 500, 1000, 2000, 4000, 8000]
EQ_NAMES = ["63", "125", "250", "500", "1k", "2k", "4k", "8k"]
EQ_PRESETS = {
    "Плоский": [0, 0, 0, 0, 0, 0, 0, 0],
    "Голос": [-6, -3, 0, 1, 2, 4, 4, 1],
    "Бас+": [3, 5, 4, 2, 0, -1, -1, -2],
    "Чёткость": [-8, -4, -2, 0, 3, 5, 6, 3],
    "Радио": [-10, -4, 3, 4, 1, 2, 3, -2],
}
LOGF = np.log10(np.maximum(FREQ, 1.0))
LOGB = np.log10(EQ_BANDS)

SETTINGS_FILE = os.path.join(os.path.expanduser("~"), "voice_cleaner_settings.json")


def eq_curve(gains_db):
    db = np.interp(LOGF, LOGB, gains_db)
    return (10 ** (db / 20)).astype(np.float32)


class Denoiser:
    def __init__(self):
        self.strength = 8.0
        self.enabled = True
        self.in_gain = 1.0
        self.out_gain = 1.0
        self.gate_sens = 1.0
        self.agc = False
        self.limiter = True
        self.eq_on = False
        self.eq = np.ones(BINS, np.float32)
        self.gate = 1.0
        self.env = 0.1
        self.agc_gain = 1.0
        self.in_buf = np.zeros(FRAME, np.float32)
        self.out_buf = np.zeros(FRAME, np.float32)
        self.noise = None
        self.gain = None

    def process(self, x):
        x = x * self.in_gain
        self.in_buf[:HOP] = self.in_buf[HOP:]
        self.in_buf[HOP:] = x
        spec = np.fft.rfft(self.in_buf * WIN)
        mag = np.abs(spec) + 1e-9
        if self.noise is None:
            self.noise = mag.copy()
            self.gain = np.ones_like(mag)
        self.noise = np.where(mag < self.noise,
                              0.8 * self.noise + 0.2 * mag,
                              np.minimum(mag, self.noise * 1.002))
        if self.enabled:
            g = 1.0 - self.strength * 1.5 * self.noise / mag
            g = np.clip(g, 0.0005, 1.0) ** 2.5
            self.gain = 0.5 * self.gain + 0.5 * g
            ratio = float(np.mean(mag[VOICE] / (self.noise[VOICE] + 1e-9)))
            thr = (1.5 + 0.7 * self.strength) * self.gate_sens
            target = 1.0 if ratio > thr else 0.0
            k = 0.7 if target > self.gate else 0.2
            self.gate += k * (target - self.gate)
            mult = self.gain * BAND * self.gate
        else:
            self.gate = 1.0
            mult = 1.0
        if self.eq_on:
            mult = mult * self.eq
        y = np.fft.irfft(spec * mult) * WIN
        self.out_buf += y.astype(np.float32)
        out = self.out_buf[:HOP].copy()
        self.out_buf[:HOP] = self.out_buf[HOP:]
        self.out_buf[HOP:] = 0
        if self.agc:
            rms = float(np.sqrt(np.mean(out * out)))
            if self.gate > 0.5 and rms > 1e-3:
                self.env = 0.9 * self.env + 0.1 * rms
                desired = float(np.clip(0.12 / self.env, 0.5, 4.0))
                self.agc_gain += 0.01 * (desired - self.agc_gain)
            out = out * self.agc_gain
        out = out * self.out_gain
        if self.limiter:
            a = np.abs(out)
            out = np.where(a > 0.8, np.sign(out) * (0.8 + 0.2 * np.tanh((a - 0.8) / 0.2)), out)
        return out.astype(np.float32)


def list_devices():
    ins, outs = [], []
    hostapi = sd.query_devices(sd.default.device[0])["hostapi"]
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] != hostapi:
            continue
        if d["max_input_channels"] > 0:
            ins.append(f"{i}: {d['name']}")
        if d["max_output_channels"] > 0:
            outs.append(f"{i}: {d['name']}")
    return ins, outs


def load_settings():
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


BG = "#12141c"
CARD = "#1c1f2b"
FG = "#e8eaf2"
MUTED = "#8a90a6"
ACCENT = "#4f8cff"
GREEN = "#2ecc71"
RED = "#ff5c5c"
TROUGH = "#262a3a"


class Meter(tk.Canvas):
    def __init__(self, master, label):
        super().__init__(master, width=400, height=22, bg=CARD, highlightthickness=0)
        self.label = label
        self.set(0)

    def set(self, v):
        self.delete("all")
        self.create_rectangle(0, 0, 400, 22, fill=TROUGH, outline="")
        w = int(min(1.0, v) * 400)
        self.create_rectangle(0, 0, w, 22, fill=GREEN if v < 0.7 else RED, outline="")
        self.create_text(8, 11, text=self.label, anchor="w", fill=FG, font=("Segoe UI", 9, "bold"))


class App:
    def __init__(self, root):
        self.root = root
        self.stream = None
        self.dn = Denoiser()
        self.lv_in = 0.0
        self.lv_out = 0.0
        self.labels = []
        self.mon_stream = None
        self.mon_q = deque(maxlen=2)
        self.mon_gain = 1.0
        self.mon_raw = False
        st = load_settings()
        self.st = st

        root.title("Voice Cleaner — шумоподавление микрофона")
        root.geometry("480x690")
        root.configure(bg=BG)
        root.resizable(False, False)

        self.v_strength = tk.DoubleVar(value=st.get("strength", 8.0))
        self.v_den = tk.BooleanVar(value=st.get("denoise", True))
        self.v_in = tk.DoubleVar(value=st.get("in_db", 0.0))
        self.v_out = tk.DoubleVar(value=st.get("out_db", 0.0))
        self.v_gate = tk.DoubleVar(value=st.get("gate", 1.0))
        self.v_agc = tk.BooleanVar(value=st.get("agc", False))
        self.v_lim = tk.BooleanVar(value=st.get("limiter", True))
        self.v_eq_on = tk.BooleanVar(value=st.get("eq_on", False))
        eqs = st.get("eq", [0] * 8)
        self.v_eq = [tk.DoubleVar(value=eqs[i] if i < len(eqs) else 0) for i in range(8)]

        self.v_mon_on = tk.BooleanVar(value=False)
        self.v_mon_src = tk.StringVar(value=st.get("mon_src", "raw"))
        self.v_mon_vol = tk.DoubleVar(value=st.get("mon_vol", 100.0))

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox", fieldbackground=TROUGH, background=TROUGH,
                        foreground=FG, arrowcolor=FG)
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=CARD, foreground=MUTED,
                        padding=(10, 6), font=("Segoe UI", 10, "bold"))
        style.map("TNotebook.Tab", background=[("selected", ACCENT)],
                  foreground=[("selected", "white")])
        style.configure("Horizontal.TScale", background=CARD, troughcolor=TROUGH)

        tk.Label(root, text="🎙  Voice Cleaner", bg=BG, fg=FG,
                 font=("Segoe UI", 20, "bold")).pack(pady=(14, 0))
        tk.Label(root, text="Шумоподавление · Эквалайзер · Настройки микрофона", bg=BG,
                 fg=MUTED, font=("Segoe UI", 9)).pack(pady=(0, 8))

        nb = ttk.Notebook(root)
        nb.pack(padx=20, fill="x")
        t1 = tk.Frame(nb, bg=CARD)
        t2 = tk.Frame(nb, bg=CARD)
        t3 = tk.Frame(nb, bg=CARD)
        nb.add(t1, text="Главная")
        nb.add(t2, text="Эквалайзер")
        t4 = tk.Frame(nb, bg=CARD)
        nb.add(t3, text="Микрофон")
        nb.add(t4, text="Мониторинг")
        self.build_main(t1)
        self.build_eq(t2)
        self.build_mic(t3)
        self.build_monitor(t4)

        card3 = tk.Frame(root, bg=CARD)
        card3.pack(padx=20, pady=(10, 0), fill="x")
        self.m_in = Meter(card3, "ВХОД")
        self.m_in.pack(padx=15, pady=(10, 5))
        self.m_out = Meter(card3, "ВЫХОД")
        self.m_out.pack(padx=15, pady=(0, 10))

        tk.Checkbutton(root, text="Шумоподавление включено", variable=self.v_den,
                       command=self.apply, bg=BG, fg=FG, selectcolor=CARD,
                       activebackground=BG, activeforeground=FG,
                       font=("Segoe UI", 10)).pack(pady=(10, 0))

        self.btn = tk.Button(root, text="▶  СТАРТ", bg=GREEN, fg="white", bd=0,
                             font=("Segoe UI", 14, "bold"), cursor="hand2",
                             width=22, pady=8, command=self.toggle)
        self.btn.pack(pady=12)
        self.status = tk.Label(root, text="Остановлено", bg=BG, fg=MUTED, font=("Segoe UI", 10))
        self.status.pack()

        self.apply()
        self.tick()
        self.setup_tray()
        root.protocol("WM_DELETE_WINDOW", self.hide)
        root.bind("<Unmap>", self.on_unmap)

    # ---------- элементы интерфейса ----------
    def slider(self, parent, text, var, lo, hi, fmt):
        lbl = tk.Label(parent, bg=CARD, fg=FG, font=("Segoe UI", 10))
        lbl.pack(anchor="w", padx=15, pady=(10, 0))
        ttk.Scale(parent, from_=lo, to=hi, variable=var, command=self.apply).pack(fill="x", padx=15)
        self.labels.append((lbl, text, var, fmt))

    def check(self, parent, text, var):
        tk.Checkbutton(parent, text=text, variable=var, command=self.apply, bg=CARD,
                       fg=FG, selectcolor=TROUGH, activebackground=CARD,
                       activeforeground=FG, font=("Segoe UI", 10)).pack(anchor="w", padx=12, pady=(8, 0))

    def build_main(self, f):
        ins, outs = list_devices()
        self.outs = outs
        tk.Label(f, text="Микрофон", bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", padx=15, pady=(10, 0))
        self.cin = ttk.Combobox(f, values=ins, state="readonly", width=52)
        self.cin.pack(padx=15)
        tk.Label(f, text="Вывод (выберите CABLE Input)", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 9)).pack(anchor="w", padx=15, pady=(8, 0))
        self.cout = ttk.Combobox(f, values=outs, state="readonly", width=52)
        self.cout.pack(padx=15)
        self.pick(self.cin, ins, self.st.get("in_dev"), None)
        self.pick(self.cout, outs, self.st.get("out_dev"), "CABLE Input")

        tk.Label(f, text="Режим", bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", padx=15, pady=(10, 4))
        row = tk.Frame(f, bg=CARD)
        row.pack(padx=15)
        for name, val in (("Средний", 2.0), ("Сильный", 4.0), ("МАКСИМУМ", 8.0)):
            tk.Button(row, text=name, width=11, bg=TROUGH, fg=FG, bd=0,
                      activebackground=ACCENT, activeforeground="white",
                      font=("Segoe UI", 10, "bold"), cursor="hand2",
                      command=lambda v=val: (self.v_strength.set(v), self.apply())).pack(side="left", padx=4)
        self.slider(f, "Сила подавления", self.v_strength, 0.5, 10.0, "{:.1f}")
        tk.Frame(f, bg=CARD, height=10).pack()

    def pick(self, combo, items, saved, prefer):
        if saved:
            for k, o in enumerate(items):
                if o.split(": ", 1)[-1] == saved:
                    combo.current(k)
                    return
        if prefer:
            for k, o in enumerate(items):
                if prefer in o:
                    combo.current(k)
                    return
        if items:
            combo.current(0)

    def build_eq(self, f):
        self.check(f, "Эквалайзер включён", self.v_eq_on)
        row = tk.Frame(f, bg=CARD)
        row.pack(padx=10, pady=(8, 0))
        for name, vals in EQ_PRESETS.items():
            tk.Button(row, text=name, bg=TROUGH, fg=FG, bd=0, padx=8, pady=3,
                      activebackground=ACCENT, activeforeground="white",
                      font=("Segoe UI", 9, "bold"), cursor="hand2",
                      command=lambda v=vals: self.set_eq(v)).pack(side="left", padx=3)
        bands = tk.Frame(f, bg=CARD)
        bands.pack(pady=(8, 8))
        for i in range(8):
            col = tk.Frame(bands, bg=CARD)
            col.pack(side="left", padx=5)
            tk.Scale(col, from_=12, to=-12, orient="vertical", resolution=1,
                     variable=self.v_eq[i], command=self.apply, length=130, width=16,
                     bg=CARD, fg=FG, troughcolor=TROUGH, highlightthickness=0, bd=0,
                     activebackground=ACCENT, font=("Segoe UI", 8)).pack()
            tk.Label(col, text=EQ_NAMES[i], bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack()
        tk.Label(f, text="Значения в дБ (Гц снизу)", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 8)).pack(pady=(0, 6))

    def build_mic(self, f):
        self.slider(f, "Усиление микрофона", self.v_in, -12, 30, "{:+.0f} дБ")
        self.slider(f, "Громкость на выходе", self.v_out, -12, 12, "{:+.0f} дБ")
        self.slider(f, "Порог гейта (больше = строже глушит паузы)", self.v_gate, 0.5, 2.0, "x{:.2f}")
        self.check(f, "Авторегулировка громкости (АРУ)", self.v_agc)
        self.check(f, "Лимитер (защита от перегрузки и хрипа)", self.v_lim)
        tk.Frame(f, bg=CARD, height=10).pack()

    def build_monitor(self, f):
        self.check(f, "Включить мониторинг (слышать себя в наушниках)", self.v_mon_on)
        tk.Label(f, text="Устройство (ваши наушники)", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 9)).pack(anchor="w", padx=15, pady=(10, 0))
        self.cmon = ttk.Combobox(f, values=self.outs, state="readonly", width=52)
        self.cmon.pack(padx=15)
        try:
            default_name = sd.query_devices(sd.default.device[1])["name"]
        except Exception:
            default_name = None
        self.pick(self.cmon, self.outs, self.st.get("mon_dev"), default_name)
        self.cmon.bind("<<ComboboxSelected>>", lambda e: (self.stop_monitor(), self.sync_monitor()))
        tk.Label(f, text="Что слышать", bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", padx=15, pady=(10, 0))
        for text, val in (("Прямой звук без обработки (минимальная задержка)", "raw"),
                          ("Обработанный звук (с шумоподавлением и эквалайзером)", "proc")):
            tk.Radiobutton(f, text=text, value=val, variable=self.v_mon_src, command=self.apply,
                           bg=CARD, fg=FG, selectcolor=TROUGH, activebackground=CARD,
                           activeforeground=FG, font=("Segoe UI", 10)).pack(anchor="w", padx=12)
        self.slider(f, "Громкость в наушниках", self.v_mon_vol, 0, 200, "{:.0f}%")
        tk.Label(f, text="Используйте наушники, иначе будет эхо. Нулевой задержки в программе не бывает: "
                         "«Прямой» даёт минимум (~10 мс), «Обработанный» около 20–30 мс.",
                 bg=CARD, fg=MUTED, font=("Segoe UI", 8), wraplength=400, justify="left").pack(
            anchor="w", padx=15, pady=(8, 8))

    def set_eq(self, vals):
        for v, x in zip(self.v_eq, vals):
            v.set(x)
        self.v_eq_on.set(True)
        self.apply()

    # ---------- применение настроек ----------
    def apply(self, *_):
        d = self.dn
        d.strength = self.v_strength.get()
        d.enabled = self.v_den.get()
        d.in_gain = 10 ** (self.v_in.get() / 20)
        d.out_gain = 10 ** (self.v_out.get() / 20)
        d.gate_sens = self.v_gate.get()
        d.agc = self.v_agc.get()
        d.limiter = self.v_lim.get()
        d.eq_on = self.v_eq_on.get()
        d.eq = eq_curve([v.get() for v in self.v_eq])
        self.mon_raw = self.v_mon_src.get() == "raw"
        self.mon_gain = self.v_mon_vol.get() / 100.0
        for lbl, text, var, fmt in self.labels:
            lbl.config(text=f"{text}: {fmt.format(var.get())}")
        self.sync_monitor()

    def save(self):
        try:
            data = {
                "strength": self.v_strength.get(), "denoise": self.v_den.get(),
                "in_db": self.v_in.get(), "out_db": self.v_out.get(),
                "gate": self.v_gate.get(), "agc": self.v_agc.get(),
                "limiter": self.v_lim.get(), "eq_on": self.v_eq_on.get(),
                "eq": [v.get() for v in self.v_eq],
                "in_dev": self.cin.get().split(": ", 1)[-1],
                "out_dev": self.cout.get().split(": ", 1)[-1],
                "mon_src": self.v_mon_src.get(), "mon_vol": self.v_mon_vol.get(),
                "mon_dev": self.cmon.get().split(": ", 1)[-1],
            }
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
        except Exception:
            pass

    # ---------- трей ----------
    def setup_tray(self):
        img = Image.new("RGB", (64, 64), "#12141c")
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((22, 6, 42, 36), 10, fill="#4f8cff")
        d.arc((14, 18, 50, 50), 0, 180, fill="#4f8cff", width=4)
        d.line((32, 50, 32, 58), fill="#4f8cff", width=4)
        d.line((22, 58, 42, 58), fill="#4f8cff", width=4)
        menu = pystray.Menu(
            pystray.MenuItem("Показать", lambda icon, item: self.root.after(0, self.show), default=True),
            pystray.MenuItem("Старт / Стоп", lambda icon, item: self.root.after(0, self.toggle)),
            pystray.MenuItem("Выход", lambda icon, item: self.root.after(0, self.quit)))
        self.tray = pystray.Icon("VoiceCleaner", img, "Voice Cleaner", menu)
        self.tray.run_detached()

    def on_unmap(self, event):
        if event.widget is self.root and self.root.state() == "iconic":
            self.hide()

    def hide(self):
        self.save()
        self.root.withdraw()

    def show(self):
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def quit(self):
        self.save()
        self.stop_monitor()
        if self.stream:
            self.stream.stop()
            self.stream.close()
        self.tray.stop()
        self.root.destroy()

    # ---------- мониторинг ----------
    def mon_callback(self, outdata, frames, time, status):
        try:
            blk = self.mon_q.popleft()
        except IndexError:
            blk = None
        if blk is None or len(blk) != frames:
            outdata.fill(0)
            return
        outdata[:] = np.clip(blk * self.mon_gain, -1.0, 1.0).reshape(-1, 1)

    def sync_monitor(self):
        want = self.v_mon_on.get() and self.stream is not None
        if want and self.mon_stream is None:
            self.start_monitor()
        elif not want and self.mon_stream is not None:
            self.stop_monitor()

    def start_monitor(self):
        try:
            dev = int(self.cmon.get().split(":")[0])
            ch = 2 if sd.query_devices(dev)["max_output_channels"] >= 2 else 1
            self.mon_q.clear()
            s = sd.OutputStream(samplerate=SR, blocksize=HOP, device=dev, channels=ch,
                                dtype="float32", latency="low", callback=self.mon_callback)
            self.mon_stream = s
            s.start()
        except Exception as e:
            self.mon_stream = None
            self.v_mon_on.set(False)
            messagebox.showerror("Мониторинг", str(e))

    def stop_monitor(self):
        s = self.mon_stream
        self.mon_stream = None
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:
                pass

    # ---------- звук ----------
    def callback(self, indata, outdata, frames, time, status):
        x = indata[:, 0]
        y = self.dn.process(x)
        outdata[:, 0] = y
        if self.mon_stream is not None:
            self.mon_q.append((x if self.mon_raw else y).copy())
        self.lv_in = float(np.sqrt(np.mean(x * x))) * 6
        self.lv_out = float(np.sqrt(np.mean(y * y))) * 6

    def tick(self):
        self.m_in.set(self.lv_in)
        self.m_out.set(self.lv_out)
        self.root.after(50, self.tick)

    def toggle(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
            self.stop_monitor()
            self.btn.config(text="▶  СТАРТ", bg=GREEN)
            self.status.config(text="Остановлено", fg=MUTED)
            self.lv_in = self.lv_out = 0
            return
        try:
            i = int(self.cin.get().split(":")[0])
            o = int(self.cout.get().split(":")[0])
            self.dn = Denoiser()
            self.apply()
            self.stream = sd.Stream(samplerate=SR, blocksize=HOP, device=(i, o),
                                    channels=1, dtype="float32", latency="low",
                                    callback=self.callback)
            self.stream.start()
            self.sync_monitor()
            self.btn.config(text="■  СТОП", bg=RED)
            self.status.config(text="● Работает", fg=GREEN)
            self.save()
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
