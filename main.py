import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis
from scipy.spatial import distance as dist
from collections import OrderedDict
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading


# ==========================================
# PART 1: 简易追踪器
# ==========================================
class SimpleCentroidTracker:
    def __init__(self, max_disappeared=30, max_distance=100):
        self.next_object_id = 0
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid):
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1
        return self.next_object_id - 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, rects):
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (startX, startY, endX, endY)) in enumerate(rects):
            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)
            input_centroids[i] = (cX, cY)

        if len(self.objects) == 0:
            for i in range(0, len(input_centroids)):
                self.register(input_centroids[i])
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())
            D = dist.cdist(np.array(object_centroids), input_centroids)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]
            used_rows = set()
            used_cols = set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols: continue
                if D[row, col] > self.max_distance: continue

                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.disappeared[object_id] = 0
                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(0, D.shape[0])).difference(used_rows)
            unused_cols = set(range(0, D.shape[1])).difference(used_cols)

            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            for col in unused_cols:
                self.register(input_centroids[col])

        return self.objects


# ==========================================
# PART 2:模型选择+人物识别与追踪框选
# ==========================================
class FaceSystem:
    def __init__(self, target_image_path, use_gpu=True):
        self.load_success = False  # 先初始化为 False

        # 硬件初始化逻辑
        if use_gpu:
            # === GPU 模式 ===
            try:
                print("[初始化] 正在启动 RTX GPU 模式 (加载大模型 buffalo_l)...")
                import onnxruntime
                if 'CUDAExecutionProvider' not in onnxruntime.get_available_providers():
                    raise RuntimeError("未检测到 CUDA 环境")

                self.app = FaceAnalysis(name='buffalo_l',
                                        providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
                self.app.prepare(ctx_id=0, det_size=(640, 640))
                print("GPU 模式启动成功！")
            except Exception as e:
                print(f"GPU 启动失败 ({str(e)})，自动降级为 CPU 模式...")
                # 降级时自动切换为小模型
                self.app = FaceAnalysis(name='buffalo_s', providers=['CPUExecutionProvider'])
                self.app.prepare(ctx_id=0, det_size=(640, 640))
        else:
            # ===  CPU 模式 ===
            print("[初始化] 正在启动 CPU 模式 (加载轻量模型 buffalo_s)...")
            self.app = FaceAnalysis(name='buffalo_s', providers=['CPUExecutionProvider'])
            self.app.prepare(ctx_id=0, det_size=(640, 640))
            print("CPU 模式启动成功！")

        # 变量初始化
        self.tracker = SimpleCentroidTracker(max_disappeared=30, max_distance=150)
        self.known_faces = {}
        self.track_data = {}
        self.CONFIDENCE_THRESHOLD = 0.40
        self.running = False

        # 加载图片 ---
        self.load_success = self.load_single_target(target_image_path)

    def load_single_target(self, img_path):
        print(f"--> 正在加载目标照片: {img_path}")
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), -1)
        if img is None: return False

        faces = self.app.get(img)
        if len(faces) == 0: return False

        target = sorted(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]), reverse=True)[0]
        self.known_faces["Target_Person"] = target.embedding
        return True

    def calculate_similarity(self, feat1, feat2):
        return np.dot(feat1, feat2) / (np.linalg.norm(feat1) * np.linalg.norm(feat2))

    def run(self, video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("无法打开视频文件")
            return

        print(f" 系统运行中...")
        self.running = True

        window_name = "Tracking System"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            height, width = frame.shape[:2]
            max_width = 1280
            if width > max_width:
                scale = max_width / width
                frame = cv2.resize(frame, (int(width * scale), int(height * scale)))

            faces = self.app.get(frame)

            rects = []
            face_map = {}
            for face in faces:
                bbox = face.bbox.astype(int)
                rects.append(tuple(bbox))
                cX = int((bbox[0] + bbox[2]) / 2.0)
                cY = int((bbox[1] + bbox[3]) / 2.0)
                face_map[(cX, cY)] = face

            objects = self.tracker.update(rects)

            # --- 识别逻辑 ---
            best_candidate_id = None
            highest_sim_score = 0.0
            for (object_id, centroid) in objects.items():
                face_obj = face_map.get((centroid[0], centroid[1]))
                if face_obj is None: continue
                if object_id in self.track_data and self.track_data[object_id]['name'] == 'Target_Person': continue

                if object_id not in self.track_data or self.track_data[object_id]['name'] == 'Unknown':
                    for name, known_feat in self.known_faces.items():
                        sim = self.calculate_similarity(face_obj.embedding, known_feat)
                        if sim > self.CONFIDENCE_THRESHOLD and sim > highest_sim_score:
                            highest_sim_score = sim
                            best_candidate_id = object_id

            if best_candidate_id is not None:
                if best_candidate_id not in self.track_data:
                    self.track_data[best_candidate_id] = {'name': 'Unknown'}
                self.track_data[best_candidate_id]['name'] = 'Target_Person'

            # --- 画图 ---
            for (object_id, centroid) in objects.items():
                face_obj = face_map.get((centroid[0], centroid[1]))
                if face_obj is None: continue
                if object_id not in self.track_data: self.track_data[object_id] = {'name': 'Unknown'}
                name = self.track_data[object_id]['name']

                if name == 'Target_Person':
                    bbox = face_obj.bbox.astype(int)
                    color = (0, 255, 0)
                    cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
                    label = f"ID:{object_id} {name}"
                    cv2.putText(frame, label, (bbox[0], bbox[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            cv2.imshow(window_name, frame)

            if cv2.waitKey(1) & 0xFF == ord('q'): break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1: break

        cap.release()
        cv2.destroyAllWindows()
        self.running = False

    def stop(self):
        self.running = False


# ==========================================
# PART 3: 图形用户界面
# ==========================================
class FaceTrackerUI:
    def __init__(self, root):
        self.root = root
        self.root.title("特定人物视频追踪系统")
        self.root.geometry("600x550")
        self.root.resizable(False, False)

        self.img_path = tk.StringVar()
        self.video_path = tk.StringVar()

        # 默认选中 GPU (True)
        self.use_gpu_var = tk.BooleanVar(value=True)

        self.system_instance = None
        self.is_running = False

        style = ttk.Style()
        style.configure("TButton", font=("Microsoft YaHei", 10), padding=10)

        # 标题
        title_label = tk.Label(root, text="特定目标人物追踪系统", font=("Microsoft YaHei", 16, "bold"), fg="#333")
        title_label.pack(pady=15)

        # 步骤 1 ：选择目标人物照片
        frame_img = ttk.LabelFrame(root, text="第一步：选择目标人物照片", padding=15)
        frame_img.pack(fill="x", padx=20, pady=5)
        ttk.Button(frame_img, text="📂 选择图片", command=self.select_image).pack(side="left")
        self.lbl_img_path = ttk.Label(frame_img, text="未选择文件", foreground="gray")
        self.lbl_img_path.pack(side="left", padx=10)

        # 步骤 2 ：选择处理视频
        frame_vid = ttk.LabelFrame(root, text="第二步：选择待处理视频", padding=15)
        frame_vid.pack(fill="x", padx=20, pady=5)
        ttk.Button(frame_vid, text="🎬 选择视频", command=self.select_video).pack(side="left")
        self.lbl_vid_path = ttk.Label(frame_vid, text="未选择文件", foreground="gray")
        self.lbl_vid_path.pack(side="left", padx=10)

        # 步骤 3：硬件选择
        frame_hw = ttk.LabelFrame(root, text="第三步：选择运行硬件 (处理器)", padding=15)
        frame_hw.pack(fill="x", padx=20, pady=5)

        # 选项 A: 显卡
        rb_gpu = ttk.Radiobutton(frame_hw, text="NVIDIA RTX 独显 (推荐 - 高精度大模型)",
                                 variable=self.use_gpu_var, value=True)
        rb_gpu.pack(anchor="w", pady=2)

        # 选项 B: CPU
        rb_cpu = ttk.Radiobutton(frame_hw, text="Intel/AMD 核显/CPU (兼容模式 - 流畅小模型)",
                                 variable=self.use_gpu_var, value=False)
        rb_cpu.pack(anchor="w", pady=2)

        # 启动按钮
        self.btn_run = tk.Button(root, text="开始运行系统", font=("Microsoft YaHei", 14, "bold"),
                                 bg="#4CAF50", fg="white", cursor="hand2", command=self.toggle_process)
        self.btn_run.pack(pady=25, ipadx=40, ipady=5)

        footer = tk.Label(root, text="Powered by InsightFace & NVIDIA CUDA", fg="#999")
        footer.pack(side="bottom", pady=10)

    def select_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.png;*.jpeg")])
        if file_path:
            self.img_path.set(file_path)
            self.lbl_img_path.config(text=os.path.basename(file_path), foreground="black")

    def select_video(self):
        file_path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4;*.avi;*.mov;*.mkv")])
        if file_path:
            self.video_path.set(file_path)
            self.lbl_vid_path.config(text=os.path.basename(file_path), foreground="black")

    def toggle_process(self):
        if not self.is_running:
            self.start_processing()
        else:
            self.stop_processing()

    def start_processing(self):
        img = self.img_path.get()
        vid = self.video_path.get()
        if not img or not vid:
            messagebox.showwarning("提示", "请先选择目标照片和视频文件！")
            return

        self.is_running = True
        self.btn_run.config(text="⏹ 停止运行", bg="#F44336")

        # 获取硬件选择
        use_gpu = self.use_gpu_var.get()

        # 传参给后台线程
        threading.Thread(target=self.run_logic, args=(img, vid, use_gpu), daemon=True).start()

    def stop_processing(self):
        if self.system_instance:
            self.system_instance.stop()

    def run_logic(self, img_path, video_path, use_gpu):
        try:
            # 初始化时传入 use_gpu 参数
            self.system_instance = FaceSystem(img_path, use_gpu=use_gpu)

            if not self.system_instance.load_success:
                messagebox.showerror("错误", "图片加载失败或未检测到人脸！")
                return

            self.system_instance.run(video_path)

        except Exception as e:
            messagebox.showerror("运行出错", f"发生错误: {str(e)}")
        finally:
            self.reset_ui()

    def reset_ui(self):
        self.is_running = False
        self.system_instance = None
        self.root.after(0, lambda: self.btn_run.config(text="🚀 开始运行系统", bg="#4CAF50"))


if __name__ == "__main__":
    root = tk.Tk()
    app = FaceTrackerUI(root)
    root.mainloop()