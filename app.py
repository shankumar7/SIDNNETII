"""SignNet II desktop app.

    python app.py

Sign to Text: sign in front of the webcam (or open a video) and the
recognised words build up into a sentence.
Text to Sign: type a sentence and see it signed, word by word.
"""

from __future__ import annotations

import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402
from PIL import Image, ImageOps, ImageTk  # noqa: E402

from signnet.body import BodyTracker  # noqa: E402
from signnet.landmarks import draw_hand  # noqa: E402
from signnet.translator import SignToText, render_strip, text_to_sign  # noqa: E402
from signnet.vocabulary import LABELS, ROOT  # noqa: E402

INK = "#111827"
MUTED = "#6B7280"
LINE = "#E5E7EB"
SURFACE = "#FFFFFF"
BACKGROUND = "#F7F7F8"
ACCENT = "#4F46E5"
VIDEO_SIZE = (680, 510)


class SignToTextTab(ttk.Frame):
    def __init__(self, parent, translator: SignToText):
        super().__init__(parent, style="Page.TFrame", padding=20)
        self.translator = translator
        self.tracker: BodyTracker | None = None
        self.capture: cv2.VideoCapture | None = None
        self.is_file = False
        self.started = 0.0
        self.frame = None
        self.frame_index = -1
        self.after_id = None

        self.video = tk.Label(self, bg=INK, fg=MUTED, text="Start the webcam or open a video",
                              font=("Helvetica", 13))
        self.video.grid(row=0, column=0, sticky="nsew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        side = ttk.Frame(self, style="Page.TFrame", padding=(20, 0, 0, 0))
        side.grid(row=0, column=1, sticky="nsew")
        ttk.Button(side, text="Start webcam", style="Accent.TButton", command=self.start_webcam).pack(fill="x")
        ttk.Button(side, text="Open video…", command=self.open_video).pack(fill="x", pady=(8, 0))
        ttk.Button(side, text="Stop", command=self.stop).pack(fill="x", pady=(8, 20))

        ttk.Label(side, text="CURRENT SIGN", style="Caption.TLabel").pack(anchor="w")
        self.current = ttk.Label(side, text="–", style="Big.TLabel")
        self.current.pack(anchor="w", pady=(2, 4))
        self.confidence = ttk.Progressbar(side, maximum=1.0, length=240)
        self.confidence.pack(fill="x")
        self.confidence_text = ttk.Label(side, text="", style="Muted.TLabel")
        self.confidence_text.pack(anchor="w", pady=(4, 20))

        ttk.Label(side, text="SENTENCE", style="Caption.TLabel").pack(anchor="w")
        self.sentence = tk.Text(side, height=4, width=28, wrap="word", relief="flat", bg=SURFACE, fg=INK,
                                font=("Helvetica", 15), padx=10, pady=10, highlightthickness=1,
                                highlightbackground=LINE)
        self.sentence.pack(fill="x", pady=(4, 8))
        ttk.Button(side, text="Clear sentence", command=self.clear).pack(fill="x")

        ttk.Label(side, text="Vocabulary: " + ", ".join(LABELS), style="Muted.TLabel",
                  wraplength=240, justify="left").pack(anchor="w", pady=(20, 0))

    # Sources ---------------------------------------------------------------
    def start_webcam(self) -> None:
        self._open(0, is_file=False)

    def open_video(self) -> None:
        path = filedialog.askopenfilename(initialdir=ROOT / "data", title="Open a sign video",
                                          filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv")])
        if path:
            self._open(path, is_file=True)

    def _open(self, source, is_file: bool) -> None:
        self.stop()
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            messagebox.showerror("SignNet II", "Could not open the camera or video.")
            return
        self.capture, self.is_file = capture, is_file
        self.tracker = BodyTracker(static_images=is_file)
        self.started, self.frame_index, self.frame = time.monotonic(), -1, None
        self._tick()

    def stop(self) -> None:
        if self.after_id:
            self.after_cancel(self.after_id)
            self.after_id = None
        if self.capture:
            self.capture.release()
            self.capture = None
        if self.tracker:
            self.tracker.close()
            self.tracker = None

    def clear(self) -> None:
        self.translator.reset()
        self.sentence.delete("1.0", "end")

    # Loop ------------------------------------------------------------------
    def _next_frame(self):
        if not self.is_file:
            ok, frame = self.capture.read()
            return cv2.flip(frame, 1) if ok else None
        # Play files at their real speed, re-using the current frame between
        # frames so slow videos are still seen long enough to be recognised.
        fps = self.capture.get(cv2.CAP_PROP_FPS) or 25
        target = int((time.monotonic() - self.started) * fps)
        while self.frame_index < target:
            ok, frame = self.capture.read()
            if not ok:
                return None
            self.frame, self.frame_index = frame, self.frame_index + 1
        return self.frame.copy()

    def _tick(self) -> None:
        frame = self._next_frame()
        if frame is None:
            self.stop()
            return
        hit = self.tracker.detect(frame)
        result = self.translator.update(hit[0] if hit else None)
        if hit:
            draw_hand(frame, hit[1])
        self._show_prediction(result)
        self._show_frame(frame)
        self.after_id = self.after(33, self._tick)

    def _show_prediction(self, result) -> None:
        if result.label is None:
            self.current.configure(text="–")
            self.confidence["value"] = 0
            self.confidence_text.configure(text="No hand in view")
        else:
            self.current.configure(text=result.label.replace("-", " "))
            self.confidence["value"] = result.confidence
            self.confidence_text.configure(text=f"{result.confidence:.0%} confident")
        if result.added_word:
            self.sentence.delete("1.0", "end")
            self.sentence.insert("1.0", self.translator.sentence)

    def _show_frame(self, frame) -> None:
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image = ImageOps.contain(image, VIDEO_SIZE)
        photo = ImageTk.PhotoImage(image)
        self.video.configure(image=photo, text="")
        self.video.image = photo


class TextToSignTab(ttk.Frame):
    EXAMPLES = ["How can I help you?", "I love you", "Thank you, I want an apple", "Sorry, no"]

    def __init__(self, parent):
        super().__init__(parent, style="Page.TFrame", padding=20)
        self.cards = []
        self.play_id = None

        row = ttk.Frame(self, style="Page.TFrame")
        row.pack(fill="x")
        self.entry = ttk.Entry(row, font=("Helvetica", 15))
        self.entry.pack(side="left", fill="x", expand=True, ipady=6)
        self.entry.bind("<Return>", lambda _e: self.translate())
        translate = ttk.Button(row, text="Translate", style="Accent.TButton", command=self.translate)
        translate.pack(side="left", padx=(10, 0))
        ttk.Button(row, text="Play", command=self.play).pack(side="left", padx=(8, 0))

        examples = ttk.Frame(self, style="Page.TFrame")
        examples.pack(fill="x", pady=(10, 16))
        ttk.Label(examples, text="Try:", style="Muted.TLabel").pack(side="left")
        for text in self.EXAMPLES:
            ttk.Button(examples, text=text, style="Link.TButton",
                       command=lambda t=text: self._example(t)).pack(side="left", padx=(6, 0))

        self.output = tk.Label(self, bg=BACKGROUND)
        self.output.pack(fill="both", expand=True)
        self.status = ttk.Label(self, text="Words without a sign are shown greyed out.", style="Muted.TLabel")
        self.status.pack(anchor="w", pady=(8, 0))

    def _example(self, text: str) -> None:
        self.entry.delete(0, "end")
        self.entry.insert(0, text)
        self.translate()

    def translate(self) -> None:
        if self.play_id:
            self.after_cancel(self.play_id)
            self.play_id = None
        self.cards = text_to_sign(self.entry.get())
        if not self.cards:
            self.output.configure(image="")
            return
        self._show(render_strip(self.cards, card_size=180))
        known = sum(1 for c in self.cards if c.label)
        self.status.configure(text=f"{known} of {len(self.cards)} words signed.")

    def play(self, index: int = 0) -> None:
        if index == 0:
            self.translate()
        signed = [c for c in self.cards if c.label]
        if index >= len(signed):
            self.play_id = None
            if self.cards:
                self._show(render_strip(self.cards, card_size=180))
            return
        self._show(render_strip([signed[index]], card_size=420))
        self.play_id = self.after(1100, lambda: self.play(index + 1))

    def _show(self, image) -> None:
        image = ImageOps.contain(image, (1100, 560))
        photo = ImageTk.PhotoImage(image)
        self.output.configure(image=photo)
        self.output.image = photo


def style(root: tk.Tk) -> None:
    s = ttk.Style(root)
    s.theme_use("clam")
    s.configure(".", background=BACKGROUND, foreground=INK, font=("Helvetica", 12))
    s.configure("Page.TFrame", background=BACKGROUND)
    s.configure("TButton", background=SURFACE, bordercolor=LINE, padding=(14, 8), relief="flat")
    s.map("TButton", background=[("active", LINE)])
    s.configure("Accent.TButton", background=ACCENT, foreground="white", bordercolor=ACCENT)
    s.map("Accent.TButton", background=[("active", "#4338CA")])
    s.configure("Link.TButton", background=BACKGROUND, foreground=ACCENT, borderwidth=0, padding=(4, 2))
    s.map("Link.TButton", background=[("active", BACKGROUND)])
    s.configure("Caption.TLabel", foreground=MUTED, font=("Helvetica", 10, "bold"))
    s.configure("Muted.TLabel", foreground=MUTED, font=("Helvetica", 11))
    s.configure("Big.TLabel", font=("Helvetica", 30, "bold"))
    s.configure("Title.TLabel", font=("Helvetica", 20, "bold"))
    s.configure("TNotebook", background=BACKGROUND, borderwidth=0)
    s.configure("TNotebook.Tab", padding=(18, 8), background=BACKGROUND, borderwidth=0)
    s.map("TNotebook.Tab", background=[("selected", SURFACE)])
    s.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=LINE, borderwidth=0)


def main() -> None:
    root = tk.Tk()
    root.title("SignNet II")
    root.geometry("1180x780")
    root.configure(bg=BACKGROUND)
    style(root)

    header = ttk.Frame(root, style="Page.TFrame", padding=(20, 16, 20, 4))
    header.pack(fill="x")
    logo_path = ROOT / "assets" / "logo-mark.png"
    if logo_path.exists():
        logo = ImageTk.PhotoImage(Image.open(logo_path).resize((40, 40)))
        tk.Label(header, image=logo, bg=BACKGROUND).pack(side="left", padx=(0, 12))
        header.logo = logo
    ttk.Label(header, text="SignNet II", style="Title.TLabel").pack(side="left")
    ttk.Label(header, text="Two-way sign language translation", style="Muted.TLabel").pack(side="left", padx=12)

    try:
        translator = SignToText()
    except Exception as error:  # noqa: BLE001
        messagebox.showerror("SignNet II", f"Could not load the model. Run scripts/train.py first.\n\n{error}")
        return

    tabs = ttk.Notebook(root)
    tabs.pack(fill="both", expand=True, padx=12, pady=12)
    sign_tab = SignToTextTab(tabs, translator)
    tabs.add(sign_tab, text="Sign to Text")
    tabs.add(TextToSignTab(tabs), text="Text to Sign")

    def close() -> None:
        sign_tab.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    root.mainloop()


if __name__ == "__main__":
    main()
