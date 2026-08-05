import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFont
import cv2
import numpy as np
import tensorflow as tf
import random
from datetime import datetime
import os
import time

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

class MaskDetectionApp:
    def __init__(self, window):
        self.window = window
        self.window.title("✨ MASK DETECTION SYSTEM ✨")
        self.window.geometry("1300x800")
        self.window.configure(bg='#0F0B1E')  # Flutter purple background
        
        # FLUTTER INSPIRED PURPLE COLOR PALETTE
        self.colors = {
            # Primary purple palette
            'primary': '#7C3AED',           # Primary purple
            'primary_light': '#8B5CF6',       # Primary light
            'primary_dark': '#5B21B6',         # Primary dark
            'secondary': '#A78BFA',             # Secondary
            'secondary_light': '#C4B5FD',       # Secondary light
            'accent': '#DDD6FE',                 # Accent
            
            # Background and surfaces
            'background': '#0F0B1E',           # Deep purple background
            'surface': '#1E1B3A',                # Surface
            'surface_light': '#2D2B4A',           # Surface light
            
            # Status colors
            'success': '#10B981',                # Green for success
            'error': '#EF4444',                   # Red for error
            'warning': '#F59E0B',                  # Orange for warning
            
            # Neutrals
            'white': '#FFFFFF',
            'white_70': '#FFFFFF',
            'white_60': '#FFFFFF',
            'white_40': '#FFFFFF',
        }
        
        # RGB versions for OpenCV
        self.rgb_colors = {
            'primary_rgb': (124, 58, 237),
            'success_rgb': (16, 185, 129),
            'error_rgb': (239, 68, 68),
        }
        
        # Create a list of gradient colors
        self.gradient_list = [
            self.colors['primary_dark'],
            self.colors['primary'],
            self.colors['primary_light'],
            self.colors['secondary'],
            self.colors['secondary_light'],
            self.colors['accent']
        ]
        
        # Variables
        self.cap = None
        self.running = False
        
        # Load model
        try:
            self.model = tf.keras.models.load_model("mask_model.keras")
            self.model_loaded = True
            print("✅ Model loaded successfully!")
        except:
            self.model_loaded = False
            print("⚠️ Running in DEMO MODE")
        
        # Initialize UI
        self.setup_ui()
        
        # Start animations
        self.animate_colors()
        
    def setup_ui(self):
        # Main container
        main_container = tk.Frame(self.window, bg=self.colors['background'])
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # ========== HEADER ==========
        header_frame = tk.Frame(
            main_container, 
            bg=self.colors['primary_dark'],
            height=120
        )
        header_frame.pack(fill=tk.X, pady=(0, 20))
        header_frame.pack_propagate(False)
        
        # Gradient header
        header_canvas = tk.Canvas(
            header_frame,
            height=120,
            bg=self.colors['primary_dark'],
            highlightthickness=0
        )
        header_canvas.pack(fill=tk.X)
        
        # Create gradient
        gradient_colors = [
            self.colors['primary_dark'],
            self.colors['primary'],
            self.colors['primary_light']
        ]
        
        for i, color in enumerate(gradient_colors):
            y_start = i * 40
            y_end = (i + 1) * 40
            header_canvas.create_rectangle(0, y_start, 1300, y_end, fill=color, outline=color)
        
        # Title
        title_label = tk.Label(
            header_frame,
            text="✨ MASK DETECTION SYSTEM ✨",
            font=("Arial Black", 28, "bold"),
            bg=self.colors['primary_dark'],
            fg=self.colors['white']
        )
        title_label.place(relx=0.5, rely=0.4, anchor=tk.CENTER)
        
        # Subtitle
        self.subtitle = tk.Label(
            header_frame,
            text="⚡ AI-POWERED ⚡",
            font=("Arial", 12, "bold"),
            bg=self.colors['primary_dark'],
            fg=self.colors['secondary_light']
        )
        self.subtitle.place(relx=0.5, rely=0.7, anchor=tk.CENTER)
        
        # Status indicator
        self.status_indicator = tk.Label(
            header_frame,
            text="● READY",
            font=("Arial", 10, "bold"),
            bg=self.colors['primary_light'],
            fg=self.colors['white'],
            padx=12,
            pady=4
        )
        self.status_indicator.place(relx=0.95, rely=0.5, anchor=tk.CENTER)
        
        # ========== MAIN CONTENT ==========
        content_frame = tk.Frame(main_container, bg=self.colors['background'])
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create left panel only
        content_frame.grid_columnconfigure(0, weight=1, minsize=300)
        content_frame.grid_columnconfigure(1, weight=4, minsize=900)
        content_frame.grid_rowconfigure(0, weight=1)
        
        # ========== LEFT PANEL - CONTROLS ==========
        left_panel = tk.Frame(
            content_frame,
            bg=self.colors['surface'],
            highlightbackground=self.colors['primary'],
            highlightthickness=1
        )
        left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        
        controls_frame = tk.Frame(left_panel, bg=self.colors['surface'], padx=20, pady=20)
        controls_frame.pack(fill=tk.BOTH, expand=True)
        
        # Controls title
        title_frame = tk.Frame(controls_frame, bg=self.colors['surface'])
        title_frame.pack(anchor=tk.W, pady=(0, 20))
        
        tk.Label(
            title_frame,
            text="🎮",
            font=("Arial", 20),
            bg=self.colors['surface'],
            fg=self.colors['secondary']
        ).pack(side=tk.LEFT, padx=(0, 10))
        
        tk.Label(
            title_frame,
            text="CONTROL PANEL",
            font=("Arial Black", 16),
            bg=self.colors['surface'],
            fg=self.colors['white']
        ).pack(side=tk.LEFT)
        
        # Buttons
        buttons = [
            ("🎥 START CAMERA", self.start_camera, self.colors['primary']),
            ("⏹️ STOP CAMERA", self.stop_camera, self.colors['primary_dark']),
            ("📁 UPLOAD IMAGE", self.upload_image, self.colors['primary_light']),
        ]
        
        for text, command, color in buttons:
            self.create_flutter_button(controls_frame, text, command, color)
        
        # Add some info text
        info_frame = tk.Frame(controls_frame, bg=self.colors['surface'])
        info_frame.pack(fill=tk.X, pady=(30, 0))
        
        tk.Label(
            info_frame,
            text="ℹ️ About",
            font=("Arial", 12, "bold"),
            bg=self.colors['surface'],
            fg=self.colors['secondary']
        ).pack(anchor=tk.W, pady=(0, 10))
        
        info_text = tk.Text(
            info_frame,
            height=8,
            wrap=tk.WORD,
            bg=self.colors['surface_light'],
            fg=self.colors['white_70'],
            font=("Arial", 10),
            relief=tk.FLAT,
            bd=0
        )
        info_text.pack(fill=tk.X)
        info_text.insert(tk.END, "This application uses AI to detect whether a person is wearing a mask.\n\n")
        info_text.insert(tk.END, "• Click 'START CAMERA' to use your webcam\n")
        info_text.insert(tk.END, "• Click 'UPLOAD IMAGE' to analyze a photo\n")
        info_text.insert(tk.END, "• The system will show real-time results")
        info_text.config(state=tk.DISABLED)
        
        # ========== CENTER PANEL - DISPLAY ==========
        center_panel = tk.Frame(
            content_frame,
            bg=self.colors['surface'],
            highlightbackground=self.colors['primary'],
            highlightthickness=1
        )
        center_panel.grid(row=0, column=1, sticky="nsew", padx=5)
        
        display_frame = tk.Frame(
            center_panel,
            bg=self.colors['surface_light'],
            padx=10,
            pady=10
        )
        display_frame.pack(fill=tk.BOTH, expand=True)
        
        # Display title
        title_frame = tk.Frame(display_frame, bg=self.colors['surface_light'])
        title_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(
            title_frame,
            text="🔮",
            font=("Arial", 20),
            bg=self.colors['surface_light'],
            fg=self.colors['secondary']
        ).pack(side=tk.LEFT, padx=(0, 5))
        
        tk.Label(
            title_frame,
            text="LIVE DISPLAY",
            font=("Arial Black", 14),
            bg=self.colors['surface_light'],
            fg=self.colors['white']
        ).pack(side=tk.LEFT)
        
        # Video display area
        video_container = tk.Frame(
            display_frame,
            bg=self.colors['background'],
            highlightbackground=self.colors['primary'],
            highlightthickness=2
        )
        video_container.pack(fill=tk.BOTH, expand=True)
        
        self.image_label = tk.Label(
            video_container,
            bg=self.colors['background'],
            text="NO FEED",
            font=("Arial", 20),
            fg=self.colors['secondary']
        )
        self.image_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Result display
        result_frame = tk.Frame(
            display_frame,
            bg=self.colors['surface'],
            height=80
        )
        result_frame.pack(fill=tk.X, pady=(10, 0))
        result_frame.pack_propagate(False)
        
        self.result_label = tk.Label(
            result_frame,
            text="✨ SYSTEM READY ✨",
            font=("Arial Black", 18),
            bg=self.colors['surface'],
            fg=self.colors['secondary_light']
        )
        self.result_label.pack(expand=True)
        
        # Confidence and time
        info_frame = tk.Frame(
            display_frame,
            bg=self.colors['surface'],
            height=30
        )
        info_frame.pack(fill=tk.X, pady=(10, 0))
        info_frame.pack_propagate(False)
        
        self.confidence_label = tk.Label(
            info_frame,
            text="⚡ CONFIDENCE: --%",
            font=("Arial", 11, "bold"),
            bg=self.colors['surface'],
            fg=self.colors['white']
        )
        self.confidence_label.pack(side=tk.LEFT, padx=10)
        
        self.time_label = tk.Label(
            info_frame,
            text=datetime.now().strftime("%H:%M:%S"),
            font=("Arial", 11),
            bg=self.colors['surface'],
            fg=self.colors['secondary']
        )
        self.time_label.pack(side=tk.RIGHT, padx=10)
        
        # Update time
        self.update_time()
        
        # ========== STATUS BAR ==========
        status_bar = tk.Frame(
            main_container,
            bg=self.colors['surface'],
            height=40
        )
        status_bar.pack(fill=tk.X, pady=(20, 0))
        status_bar.pack_propagate(False)
        
        self.status_label = tk.Label(
            status_bar,
            text="● SYSTEM READY",
            font=("Arial", 10, "bold"),
            bg=self.colors['surface'],
            fg=self.colors['white']
        )
        self.status_label.pack(side=tk.LEFT, padx=20)
        
        # Model status
        model_status = "✓ AI MODEL ACTIVE" if self.model_loaded else "⚡ DEMO MODE"
        model_color = self.colors['success'] if self.model_loaded else self.colors['secondary']
        
        tk.Label(
            status_bar,
            text=model_status,
            font=("Arial", 10),
            bg=self.colors['surface'],
            fg=model_color
        ).pack(side=tk.RIGHT, padx=20)
    
    def create_flutter_button(self, parent, text, command, color):
        """Create a button with Flutter-inspired styling"""
        frame = tk.Frame(parent, bg=self.colors['surface_light'], height=45)
        frame.pack(fill=tk.X, pady=5)
        frame.pack_propagate(False)
        
        btn = tk.Button(
            frame,
            text=text,
            command=command,
            font=("Arial", 11, "bold"),
            bg=color,
            fg=self.colors['white'],
            activebackground=self.colors['primary_light'],
            activeforeground=self.colors['white'],
            relief=tk.FLAT,
            cursor="hand2",
            bd=0
        )
        btn.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        
        # Hover effects
        def on_enter(e):
            btn.config(bg=self.colors['primary_light'])
            
        def on_leave(e):
            btn.config(bg=color)
        
        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        
        return btn
    
    def animate_colors(self):
        """Animate subtitle colors through purple shades"""
        purple_shades = [
            self.colors['secondary'],
            self.colors['secondary_light'],
            self.colors['primary_light'],
            self.colors['accent']
        ]
        current_color = purple_shades[int(time.time() * 2) % len(purple_shades)]
        try:
            self.subtitle.config(fg=current_color)
        except:
            pass
        self.window.after(200, self.animate_colors)
    
    def update_time(self):
        """Update time display"""
        try:
            self.time_label.config(text=datetime.now().strftime("%H:%M:%S"))
        except:
            pass
        self.window.after(1000, self.update_time)
    
    def detect_mask(self, frame):
        """Detect mask in frame"""
        self.current_frame = frame
        
        if not self.model_loaded:
            # Demo mode
            confidence = random.uniform(85, 99)
            is_mask = random.choice([True, False])
            
            if is_mask:
                return "✨ MASK DETECTED ✨", self.colors['success'], confidence, True
            else:
                return "⚠️ NO MASK DETECTED ⚠️", self.colors['error'], confidence, False
        
        try:
            img = cv2.resize(frame, (224, 224))
            img = img / 255.0
            img = np.reshape(img, (1, 224, 224, 3))
            pred = self.model.predict(img, verbose=0)
            
            if pred < 0.5:
                confidence = (1 - pred[0][0]) * 100
                return "✨ MASK DETECTED ✨", self.colors['success'], confidence, True
            else:
                confidence = pred[0][0] * 100
                return "⚠️ NO MASK DETECTED ⚠️", self.colors['error'], confidence, False
        except:
            return "ERROR", self.colors['primary_dark'], 0, False
    
    def start_camera(self):
        """Start camera"""
        if self.running:
            return
        
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Could not open camera")
                return
            
            self.running = True
            self.status_label.config(
                text="● CAMERA ACTIVE",
                fg=self.colors['white']
            )
            self.status_indicator.config(text="● CAMERA ACTIVE", bg=self.colors['primary'])
            self.update_frame()
            
        except Exception as e:
            messagebox.showerror("Error", f"Camera error: {str(e)}")
    
    def stop_camera(self):
        """Stop camera"""
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.image_label.config(image="", text="NO FEED")
        self.result_label.config(
            text="⏸️ CAMERA STOPPED",
            fg=self.colors['secondary']
        )
        self.status_label.config(
            text="● CAMERA STOPPED",
            fg=self.colors['secondary']
        )
        self.status_indicator.config(text="● STOPPED", bg=self.colors['surface_light'])
        self.confidence_label.config(text="⚡ CONFIDENCE: --%")
    
    def update_frame(self):
        """Update video frame"""
        if self.running and self.cap:
            try:
                ret, frame = self.cap.read()
                if ret:
                    # Convert to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Detect mask
                    text, color, confidence, is_mask = self.detect_mask(frame_rgb)
                    
                    # Add overlay text
                    h, w = frame_rgb.shape[:2]
                    
                    # Convert color hex to BGR for OpenCV
                    if color.startswith('#'):
                        r = int(color[1:3], 16)
                        g = int(color[3:5], 16)
                        b = int(color[5:7], 16)
                        cv_color = (b, g, r)
                    else:
                        cv_color = (139, 90, 43)  # Purple fallback
                    
                    # Add text overlay with purple background
                    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1, 2)[0]
                    cv2.rectangle(frame_rgb, (10, 20), (10 + text_size[0] + 10, 20 + text_size[1] + 10), 
                                (30, 20, 60), -1)  # Purple background
                    
                    # Add text
                    cv2.putText(frame_rgb, text, (15, 45), 
                               cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 255), 2)
                    
                    # Add corner brackets with purple theme
                    for i in range(3):
                        purple_shade = (30 + i*20, 20 + i*15, 60 + i*20)
                        
                        # Top-left
                        cv2.rectangle(frame_rgb, (10 + i, 10 + i), (40 + i, 13 + i), purple_shade, 1)
                        cv2.rectangle(frame_rgb, (10 + i, 10 + i), (13 + i, 40 + i), purple_shade, 1)
                        # Top-right
                        cv2.rectangle(frame_rgb, (w - 40 - i, 10 + i), (w - 10 - i, 13 + i), purple_shade, 1)
                        cv2.rectangle(frame_rgb, (w - 13 - i, 10 + i), (w - 10 - i, 40 + i), purple_shade, 1)
                    
                    # Resize for display
                    frame_rgb = cv2.resize(frame_rgb, (640, 480))
                    
                    # Convert to PhotoImage
                    img = Image.fromarray(frame_rgb)
                    imgtk = ImageTk.PhotoImage(image=img)
                    
                    # Update main display
                    self.image_label.imgtk = imgtk
                    self.image_label.configure(image=imgtk, text="")
                    
                    # Update result labels
                    self.result_label.config(text=text, fg=color)
                    self.confidence_label.config(
                        text=f"⚡ CONFIDENCE: {confidence:.1f}%"
                    )
                    
                    # Update status indicator
                    if is_mask:
                        self.status_indicator.config(text="● MASK DETECTED", bg=self.colors['success'])
                    else:
                        self.status_indicator.config(text="● NO MASK", bg=self.colors['error'])
                    
            except Exception as e:
                print(f"Frame update error: {e}")
            
            self.window.after(50, self.update_frame)
    
    def upload_image(self):
        """Upload and process image"""
        self.stop_camera()
        
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.png *.jpeg *.bmp *.gif")]
        )
        
        if file_path:
            try:
                # Load image
                img = Image.open(file_path)
                
                # Resize for display
                display_img = img.copy()
                display_img.thumbnail((640, 480))
                
                # Convert to numpy array for detection
                frame = np.array(img)
                if len(frame.shape) == 3 and frame.shape[2] == 4:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)
                
                # Detect mask
                if self.model_loaded:
                    text, color, confidence, is_mask = self.detect_mask(frame)
                else:
                    text, color, confidence, is_mask = "✨ FLUTTER PURPLE MODE ✨", self.colors['secondary'], random.uniform(85, 99), random.choice([True, False])
                
                # Convert display image to PhotoImage
                imgtk = ImageTk.PhotoImage(display_img)
                self.image_label.imgtk = imgtk
                self.image_label.configure(image=imgtk, text="")
                
                # Update results
                self.result_label.config(text=text, fg=color)
                self.confidence_label.config(
                    text=f"⚡ CONFIDENCE: {confidence:.1f}%"
                )
                
                # Update status
                filename = file_path.split('/')[-1][:20]
                self.status_label.config(
                    text=f"● Image: {filename}",
                    fg=self.colors['white']
                )
                
                # Update status indicator
                if is_mask:
                    self.status_indicator.config(text="● MASK DETECTED", bg=self.colors['success'])
                else:
                    self.status_indicator.config(text="● NO MASK", bg=self.colors['error'])
                
            except Exception as e:
                messagebox.showerror("Error", f"Could not load image: {str(e)}")

def main():
    window = tk.Tk()
    app = MaskDetectionApp(window)
    window.mainloop()

if __name__ == "__main__":
    main()