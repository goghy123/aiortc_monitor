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


##############################################################################
# 配置：终端输入(pip install PyQt5)、(pip install aiortc opencv-python aiohttp) #
# 使用：终端输入python aiortc_receiver_app.py                                  #
#############################################################################



# ================= 配置日志 =================
logging.basicConfig(level=logging.INFO)
logging.getLogger("aioice").setLevel(logging.WARNING)
# ===========================================

# 保存所有连接对象的集合
pcs = set()


class VideoStreamSignals(QObject):
    """
    信号类：用于从 WebRTC 线程向 Qt UI 线程发送数据
    信号参数: (int robot_id, numpy.ndarray frame_data)
    """
    new_frame_received = pyqtSignal(int, np.ndarray)


class WebRTCServer:
    """
    后台运行的 WebRTC 服务器
    """

    def __init__(self, signals):
        self.signals = signals
        self.loop = asyncio.new_event_loop()

    async def consume_video(self, track, robot_id):
        """
        处理单个视频流的协程
        """
        print(f"开始接收 Robot-{robot_id} 的视频流")
        while True:
            try:
                # 接收帧
                frame = await track.recv()

                # 转为 numpy
                img = frame.to_ndarray(format="bgr24")

                # 发送信号给 UI，带上 robot_id
                self.signals.new_frame_received.emit(robot_id, img)
            except Exception:
                # 视频流结束
                print(f"Robot-{robot_id} 视频流中断")
                break

    async def offer(self, request):
        """处理小车的连接请求"""
        # 1. 获取 URL 中的 id 参数 (默认为 1)
        try:
            robot_id = int(request.query.get("id", 1))
        except ValueError:
            robot_id = 1

        print(f"收到来自 Robot-{robot_id} 的连接请求")

        # 2. 解析 SDP
        params = await request.json()
        offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

        pc = RTCPeerConnection()
        pcs.add(pc)

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            if pc.connectionState == "failed":
                await pc.close()
                pcs.discard(pc)

        @pc.on("track")
        def on_track(track):
            if track.kind == "video":
                # 将 robot_id 传给消费者
                asyncio.ensure_future(self.consume_video(track, robot_id))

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
        """启动 asyncio 循环"""
        asyncio.set_event_loop(self.loop)

        app = web.Application()
        app.router.add_post("/offer", self.offer)

        runner = web.AppRunner(app)
        self.loop.run_until_complete(runner.setup())
        site = web.TCPSite(runner, host, port)
        self.loop.run_until_complete(site.start())

        print(f"控制室服务器已启动: http://{host}:{port}")

        try:
            self.loop.run_forever()
        except KeyboardInterrupt:
            pass
        finally:
            coros = [pc.close() for pc in pcs]
            self.loop.run_until_complete(asyncio.gather(*coros))
            self.loop.close()


class ControlRoomWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("多机器人监控中心 (PyQt5 + WebRTC)")
        self.resize(1280, 800)

        # 1. 主布局
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        # 使用网格布局
        self.grid_layout = QGridLayout()
        self.central_widget.setLayout(self.grid_layout)

        # 2. 创建 12 个监控画面槽位 (3行 x 4列)
        # 字典用于通过 ID 快速找到对应的 Label
        self.video_screens = {}

        rows, cols = 2, 3
        for i in range(rows * cols):
            robot_id = i + 1

            # 创建一个容器 Frame 用于美化
            frame = QFrame()
            frame.setFrameShape(QFrame.Box)
            frame.setStyleSheet("background-color: #222; border: 1px solid #444;")

            # 视频显示 Label
            screen_label = QLabel(f"Robot {robot_id}\nWaiting...")
            screen_label.setAlignment(Qt.AlignCenter)
            screen_label.setStyleSheet("color: #888; font-weight: bold;")
            screen_label.setScaledContents(True)  # 让图片自适应大小

            # 布局管理
            layout = QGridLayout()
            layout.addWidget(screen_label, 0, 0)
            layout.setContentsMargins(0, 0, 0, 0)
            frame.setLayout(layout)

            # 添加到主网格
            self.grid_layout.addWidget(frame, i // cols, i % cols)

            # 存入字典
            self.video_screens[robot_id] = screen_label

        # 3. 启动后台服务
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
    def update_screen(self, robot_id, cv_img):
        """
        核心槽函数：接收任何一个小车的画面并刷新
        """
        if robot_id not in self.video_screens:
            # 如果 ID 超出预设范围（例如发来了 ID 100），可以选择忽略或动态添加
            return

        label = self.video_screens[robot_id]

        # 转换颜色 BGR -> RGB
        rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_img.shape
        bytes_per_line = ch * w

        qt_img = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format_RGB888)

        # 转换为 Pixmap 并显示
        # 注意：这里直接 setPixmap，因为 Label 设置了 setScaledContents(True)，
        # Qt 会自动帮我们缩放图片填满格子
        label.setPixmap(QPixmap.fromImage(qt_img))

        # 清除之前的文字样式，防止挡住视频
        label.setStyleSheet("")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ControlRoomWindow()
    window.show()
    sys.exit(app.exec_())
