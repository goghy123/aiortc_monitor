import sys
import asyncio
import json
import logging
import threading
import cv2
import numpy as np
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription

from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QWidget, QGridLayout, QFrame
from PyQt5.QtCore import pyqtSignal, pyqtSlot, Qt, QObject
from PyQt5.QtGui import QImage, QPixmap

# ================= 配置日志 =================
logging.basicConfig(level=logging.INFO)
logging.getLogger("aioice").setLevel(logging.WARNING)


# ===========================================

class VideoStreamSignals(QObject):
    # 信号参数: (int screen_index, numpy.ndarray frame)
    # screen_index: 0 代表左屏，1 代表右屏
    new_frame_received = pyqtSignal(int, np.ndarray)


class WebRTCServer:
    def __init__(self, signals):
        self.signals = signals
        self.loop = asyncio.new_event_loop()
        self.pcs = set()

    async def consume_video(self, track, screen_index):
        """消费者协程：负责将特定轨道的画面发给对应的屏幕"""
        print(f">>> 开始接收视频流 -> 投射到屏幕 {screen_index}")
        while True:
            try:
                frame = await track.recv()
                img = frame.to_ndarray(format="bgr24")
                self.signals.new_frame_received.emit(screen_index, img)
            except Exception:
                print(f"屏幕 {screen_index} 信号中断")
                break

    async def offer(self, request):
        params = await request.json()
        offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

        pc = RTCPeerConnection()
        self.pcs.add(pc)

        # 记录当前连接收到的视频轨道数量，用来分配左右屏
        # 使用列表来闭包引用
        track_counter = [0]

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            if pc.connectionState == "failed":
                await pc.close()
                self.pcs.discard(pc)

        @pc.on("track")
        def on_track(track):
            if track.kind == "video":
                # 获取当前是第几个轨道 (0 或 1)
                current_index = track_counter[0]
                track_counter[0] += 1

                print(f"收到新轨道: 分配给屏幕 [{current_index}]")
                asyncio.ensure_future(self.consume_video(track, current_index))

        await pc.setRemoteDescription(offer)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return web.Response(
            content_type="application/json",
            text=json.dumps(
                {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}
            )
        )

    def run_server(self, host, port):
        asyncio.set_event_loop(self.loop)
        app = web.Application()
        app.router.add_post("/offer", self.offer)
        runner = web.AppRunner(app)
        self.loop.run_until_complete(runner.setup())
        site = web.TCPSite(runner, host, port)
        self.loop.run_until_complete(site.start())
        print(f"接收端服务运行中: http://{host}:{port}")
        try:
            self.loop.run_forever()
        except KeyboardInterrupt:
            pass
        finally:
            coros = [pc.close() for pc in self.pcs]
            self.loop.run_until_complete(asyncio.gather(*coros))
            self.loop.close()


class DualCameraWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("单车双摄监控系统")
        self.resize(1200, 500)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        # 1行2列布局
        self.grid_layout = QGridLayout()
        self.central_widget.setLayout(self.grid_layout)

        self.screens = {}

        # 定义两个屏幕的标题
        titles = ["主摄像头 (Main)", "副摄像头 (Sub)"]

        for i in range(2):
            # 美化边框
            frame = QFrame()
            frame.setFrameShape(QFrame.Box)
            frame.setStyleSheet("background-color: #222; border: 2px solid #555;")

            # 显示文字的Label (标题)
            title_label = QLabel(titles[i])
            title_label.setStyleSheet("color: white; font-weight: bold; font-size: 14px;")
            title_label.setAlignment(Qt.AlignCenter)
            title_label.setMaximumHeight(30)

            # 显示视频的Label
            video_label = QLabel("等待信号...")
            video_label.setAlignment(Qt.AlignCenter)
            video_label.setStyleSheet("color: #666; font-size: 20px;")
            video_label.setScaledContents(True)  # 允许拉伸

            # 内部垂直布局：上面标题，下面视频
            inner_layout = QGridLayout()
            inner_layout.addWidget(title_label, 0, 0)
            inner_layout.addWidget(video_label, 1, 0)
            inner_layout.setRowStretch(1, 1)  # 视频区域占据主要空间
            inner_layout.setContentsMargins(0, 0, 0, 0)

            frame.setLayout(inner_layout)

            # 添加到主网格: 第0行, 第i列
            self.grid_layout.addWidget(frame, 0, i)

            # 存入字典: key=0 是左屏, key=1 是右屏
            self.screens[i] = video_label

        # 启动后台服务
        self.signals = VideoStreamSignals()
        self.signals.new_frame_received.connect(self.update_screen)

        self.webrtc_server = WebRTCServer(self.signals)
        self.server_thread = threading.Thread(
            target=self.webrtc_server.run_server,
            args=("0.0.0.0", 8080),
            daemon=True
        )
        self.server_thread.start()

    @pyqtSlot(int, np.ndarray)
    def update_screen(self, screen_index, cv_img):
        """
        界面刷新槽函数
        """
        if screen_index not in self.screens:
            return

        label = self.screens[screen_index]
        rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_img.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format_RGB888)
        label.setPixmap(QPixmap.fromImage(qt_img))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DualCameraWindow()
    window.show()
    sys.exit(app.exec_())
