"""
gui.py
------
Tkinter GUI for the Face Recognition Attendance System (preprocessed version).

Delegates all recognition logic to FaceRecognitionSystem in main_video.py.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading

import cv2
from PIL import Image, ImageTk

from main_video import face_system


class FaceRecognitionGUI:
    """Main application window."""

    def __init__(self, root: tk.Tk):
        self.root       = root
        self.is_running = False

        self.root.title("Face Recognition Attendance System")
        self.root.geometry("1200x700")
        self.root.resizable(True, True)

        self._build_ui()

    # ── UI ─────────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=3)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        # Left — camera
        cam_frame = ttk.LabelFrame(self.root, text="Camera Feed")
        cam_frame.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        cam_frame.rowconfigure(0, weight=1)
        cam_frame.columnconfigure(0, weight=1)

        self.video_label = ttk.Label(cam_frame, background="black")
        self.video_label.grid(row=0, column=0, sticky="nsew")

        # Right — controls + list
        right = ttk.Frame(self.root)
        right.grid(row=0, column=1, sticky="nsew", padx=(0, 8), pady=8)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)

        self.status_var = tk.StringVar(value="● Stopped")
        ttk.Label(right, textvariable=self.status_var,
                  font=("Helvetica", 11, "bold"),
                  foreground="gray").grid(row=0, column=0, sticky="w",
                                          padx=4, pady=(4, 0))

        # Buttons
        btn = ttk.LabelFrame(right, text="Controls")
        btn.grid(row=1, column=0, sticky="ew", pady=(4, 8))
        btn.columnconfigure(0, weight=1)

        self.start_btn = ttk.Button(btn, text="▶  Start",
                                    command=self.start_recognition)
        self.start_btn.grid(row=0, column=0, sticky="ew", padx=6, pady=4)

        self.stop_btn = ttk.Button(btn, text="■  Stop",
                                   command=self.stop_recognition,
                                   state=tk.DISABLED)
        self.stop_btn.grid(row=1, column=0, sticky="ew", padx=6, pady=4)

        ttk.Button(btn, text="📋  Export CSV",
                   command=self.export_attendance).grid(
            row=2, column=0, sticky="ew", padx=6, pady=4)

        ttk.Button(btn, text="🗑  Clear List",
                   command=self.clear_attendance).grid(
            row=3, column=0, sticky="ew", padx=6, pady=(4, 6))

        # Attendance list
        att = ttk.LabelFrame(right, text="Attendance")
        att.grid(row=2, column=0, sticky="nsew")
        att.rowconfigure(0, weight=1)
        att.columnconfigure(0, weight=1)

        self.att_list = tk.Listbox(att, font=("Courier", 10),
                                   selectbackground="#0A66C2",
                                   activestyle="none")
        sb = ttk.Scrollbar(att, orient="vertical",
                           command=self.att_list.yview)
        self.att_list.configure(yscrollcommand=sb.set)
        self.att_list.grid(row=0, column=0, sticky="nsew",
                           padx=(4, 0), pady=4)
        sb.grid(row=0, column=1, sticky="ns", pady=4)

        self.count_var = tk.StringVar(value="0 present")
        ttk.Label(att, textvariable=self.count_var,
                  font=("Helvetica", 9),
                  foreground="gray").grid(row=1, column=0,
                                          sticky="w", padx=6, pady=(0, 4))

        # Track seen names for the GUI list
        self._seen_gui: set[str] = set()

    # ── Recognition control ────────────────────────────────────────────────────

    def start_recognition(self) -> None:
        self.is_running = True
        self._seen_gui.clear()
        face_system.start_recognition()
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.status_var.set("● Running")
        threading.Thread(target=self._frame_loop, daemon=True).start()

    def stop_recognition(self) -> None:
        self.is_running = False
        face_system.stop_recognition()
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.status_var.set("● Stopped")

    # ── Frame loop (background thread) ────────────────────────────────────────

    def _frame_loop(self) -> None:
        while self.is_running:
            frame, attendance = face_system.process_frame()
            if frame is None:
                continue

            # Convert BGR → RGB → PIL → Tk (safe reference kept)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = ImageTk.PhotoImage(Image.fromarray(rgb))

            # Push updates to main thread via after()
            self.root.after(0, self._update_video, img)
            self.root.after(0, self._update_attendance, attendance)

    def _update_video(self, img) -> None:
        self.video_label.config(image=img)
        self.video_label.image = img

    def _update_attendance(self, attendance: list[dict]) -> None:
        for record in attendance:
            name = record["name"]
            if name not in self._seen_gui:
                self._seen_gui.add(name)
                self.att_list.insert(
                    tk.END, f"  {record['time'][-8:]}  {name}"
                )
                self.att_list.yview_moveto(1.0)
        self.count_var.set(f"{len(self._seen_gui)} present")

    # ── Export / clear ─────────────────────────────────────────────────────────

    def export_attendance(self) -> None:
        ok, msg = face_system.export_attendance()
        if ok:
            messagebox.showinfo("Exported", msg)
        else:
            messagebox.showwarning("Nothing to export", msg)

    def clear_attendance(self) -> None:
        face_system.attendance.clear()
        face_system.seen_names.clear()
        self._seen_gui.clear()
        self.att_list.delete(0, tk.END)
        self.count_var.set("0 present")

    # ── Cleanup ────────────────────────────────────────────────────────────────

    def on_close(self) -> None:
        self.is_running = False
        face_system.cleanup()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app  = FaceRecognitionGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
