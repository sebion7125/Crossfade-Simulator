#!/usr/bin/env python3
import tkinter as tk
from tkinter import filedialog
import sounddevice as sd
import numpy as np
import soundfile as sf

def db_to_gain(db):
    return 10 ** (db / 20)

def linear_interp(x):
    return x, 1 - x

def sinus_interp(x):
    return np.sin(x * np.pi / 2), np.cos(x * np.pi / 2)

def sin_squared_interp(x):
    return np.sin(x * np.pi / 2) ** 2, np.cos(x * np.pi / 2) ** 2

def sqrt_interp(x):
    return np.sqrt(x), np.sqrt(1 - x)

def x_squared_interp(x):
    return x**2, (1 - x)**2

INTERPOLATIONS = {
    "Linear (x, 1-x)": linear_interp,
    "Sinus (equal power)": sinus_interp,
    "Sin²": sin_squared_interp,
    "√x (equal power)": sqrt_interp,
    "x²": x_squared_interp,
}

def mix_sample(attack_path, release_paths, hold_time_ms, switch_times_ms, crossfade_time_ms,
               attack_gain_db, release_gain_db, t_max_ms, a_percent, interp_method):
    attack, sr = sf.read(attack_path)
    releases = [sf.read(p)[0] for p in release_paths]
    attack = attack * db_to_gain(attack_gain_db)
    releases = [r * db_to_gain(release_gain_db) for r in releases]

    t_max = t_max_ms/1000.0
    a = - 0.01 * a_percent / (t_max_ms/1000.0)**2 
    held_time = hold_time_ms
    fade_ms = crossfade_time_ms

    if held_time < t_max_ms:
        scaling = max(0.0, 1.0 + a * (t_max - (hold_time_ms/1000.0))**2)
    else:
        scaling = 1.0
        
    import numpy as np
    scaling_db = 20 * np.log10(scaling) if scaling > 0 else float('-inf')
    print(f"Scaling linear: {scaling:.4f}, in dB: {scaling_db:.2f} dB")

    if held_time + fade_ms > len(attack) * 1000 / sr:
        held_time = int((len(attack) * 1000 / sr) - fade_ms)

    held_samples = int(sr * held_time / 1000)
    fade_samples = int(sr * fade_ms / 1000)
    attack_end = held_samples + fade_samples

    attack_part = attack[:attack_end]
    release_index = 0 if held_time < switch_times_ms[0] else 1 if held_time < switch_times_ms[1] else 2
    release = releases[release_index]
    release = release * scaling

    fade_a = attack[held_samples:held_samples + fade_samples]
    fade_b = release[:fade_samples]

    x = np.linspace(0, 1, fade_samples)
    w1, w2 = INTERPOLATIONS[interp_method](x)
    fade = fade_b * w1[:, None] + fade_a * w2[:, None]

    mixed = np.concatenate([attack[:held_samples], fade, release[fade_samples:]])
    return mixed, sr

class SampleMixerGUI:
    def __init__(self, root):
        self.root = root
        root.title("Sample Mixer")

        import os

        SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

        self.paths = {
        "Attack": tk.StringVar(value=os.path.join(SCRIPT_DIR, "Samples", "Attack 060-C.wav")),
        "Release1": tk.StringVar(value=os.path.join(SCRIPT_DIR, "Samples", "rel200 060-C.wav")),
        "Release2": tk.StringVar(value=os.path.join(SCRIPT_DIR, "Samples", "rel400 060-C.wav")),
        "Release3": tk.StringVar(value=os.path.join(SCRIPT_DIR, "Samples", "rel9999 060-C.wav")),
}

        row = 0
        for label, var in self.paths.items():
            tk.Label(root, text=label).grid(row=row, column=0)
            tk.Entry(root, textvariable=var, width=80).grid(row=row, column=1)
            tk.Button(root, text="Browse", command=lambda v=var: self.browse_file(v)).grid(row=row, column=2)
            row += 1

        self.hold_duration = tk.IntVar(value=400)
        tk.Label(root, text="Held Duration (ms)").grid(row=row, column=0)
        #tk.Scale(root, variable=self.hold_duration, from_=0, to=3000, orient="horizontal").grid(row=row, column=1)
        tk.Scale(root, variable=self.hold_duration, from_=0, to=3000, orient="horizontal", length=400).grid(row=row, column=1)
        row += 1

        self.attack_gain = tk.DoubleVar(value=12.0)
        tk.Label(root, text="Attack Gain (dB)").grid(row=row, column=0)
        tk.Scale(root, variable=self.attack_gain, from_=-24, to=24, resolution=0.1, orient="horizontal", length=400).grid(row=row, column=1)
        row += 1

        self.release_gain = tk.DoubleVar(value=12.0)
        tk.Label(root, text="Release Gain (dB)").grid(row=row, column=0)
        tk.Scale(root, variable=self.release_gain, from_=-24, to=24, resolution=0.1, orient="horizontal", length=400).grid(row=row, column=1)
        row += 1

        self.switch1_time = tk.StringVar(value="181")
        self.switch2_time = tk.StringVar(value="365")
        tk.Label(root, text="Switch Time 1 (ms)").grid(row=row, column=0)
        tk.Entry(root, textvariable=self.switch1_time).grid(row=row, column=1)
        row += 1
        tk.Label(root, text="Switch Time 2 (ms)").grid(row=row, column=0)
        tk.Entry(root, textvariable=self.switch2_time).grid(row=row, column=1)
        row += 1

        self.crossfade_time = tk.StringVar(value="100")
        tk.Label(root, text="Crossfade Time (ms)").grid(row=row, column=0)
        tk.Entry(root, textvariable=self.crossfade_time).grid(row=row, column=1)
        row += 1

        self.attack_time = tk.StringVar(value="0.32")
        self.parabola_a = tk.StringVar(value="85")
        tk.Label(root, text="Attack Time t_max (s)").grid(row=row, column=0)
        tk.Entry(root, textvariable=self.attack_time).grid(row=row, column=1)
        row += 1
        tk.Label(root, text="Parabelkrümmung %").grid(row=row, column=0)
        tk.Entry(root, textvariable=self.parabola_a).grid(row=row, column=1)
        row += 1

        self.interpolation_method = tk.StringVar(value=list(INTERPOLATIONS.keys())[0])
        tk.Label(root, text="Interpolation").grid(row=row, column=0)
        tk.OptionMenu(root, self.interpolation_method, *INTERPOLATIONS.keys()).grid(row=row, column=1)
        row += 1

        tk.Button(root, text="Play", command=self.play_sample).grid(row=row, column=0, columnspan=3)

    def browse_file(self, var):
        path = filedialog.askopenfilename()
        if path:
            var.set(path)

    def play_sample(self):
        try:
            audio, sr = mix_sample(
                attack_path=self.paths["Attack"].get(),
                release_paths=[self.paths["Release1"].get(), self.paths["Release2"].get(), self.paths["Release3"].get()],
                hold_time_ms=self.hold_duration.get(),
                switch_times_ms=[int(self.switch1_time.get()), int(self.switch2_time.get())],
                crossfade_time_ms=int(self.crossfade_time.get()),
                attack_gain_db=self.attack_gain.get(),
                release_gain_db=self.release_gain.get(),
                t_max_ms=1000 * float(self.attack_time.get()),
                a_percent=float(self.parabola_a.get()),
                interp_method=self.interpolation_method.get()
            )
            sd.play(audio, sr)
        except Exception as e:
            print("Fehler beim Abspielen:", e)

if __name__ == "__main__":
    root = tk.Tk()
    app = SampleMixerGUI(root)
    root.mainloop()
