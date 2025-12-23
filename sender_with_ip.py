import argparse
import asyncio
import logging
import cv2
import aiohttp
import threading
import time
import platform
import numpy as np
from av import VideoFrame
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack


#################################################################
# 终端安装 pip install aiortc opencv-python aiohttp              #
# 使用：终端输入python sender_with_ip.py --server 192.168.0.132 --id 1    #
################################################################


# ================= 配置日志 =================
logging.basicConfig(level=logging.INFO)
# 屏蔽底层网络库尝试绑定无效网卡时的报错
logging.getLogger("aioice").setLevel(logging.WARNING)


# ===========================================

class CameraStreamTrack(VideoStreamTrack):
    """
    多线程摄像头采集轨道
    原理：后台线程全速读取摄像头，只保留最新一帧。
    解决：OpenCV 内部缓冲区堆积导致的画面高延迟。
    """

    def __init__(self, camera_index=0):
        super().__init__()
        self.camera_index = camera_index
        self.running = True
        self.latest_frame = None
        self.read_lock = threading.Lock()

        # Windows 使用 DSHOW 接口更稳定
        if platform.system() == "Windows":
            self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(camera_index)

        # 设置较低的分辨率以适应局域网多机并发
        # 如果带宽充足，可以尝试 640x480
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 Index={camera_index}")

        # 启动后台采集线程
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _capture_loop(self):
        print(f"摄像头采集线程已启动 (设备 {self.camera_index})")
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                with self.read_lock:
                    self.latest_frame = frame
            else:
                print("警告：摄像头丢帧或断开")
                time.sleep(1)
            # 微小休眠防止 CPU 占用 100%
            time.sleep(0.01)

    async def recv(self):
        """WebRTC 发送回调"""
        # 等待第一帧准备好
        while self.latest_frame is None:
            await asyncio.sleep(0.1)

        pts, time_base = await self.next_timestamp()

        with self.read_lock:
            frame = self.latest_frame.copy()

        # 转换为 WebRTC 格式
        new_frame = VideoFrame.from_ndarray(frame, format="bgr24")
        new_frame.pts = pts
        new_frame.time_base = time_base
        return new_frame

    def stop(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join()
        if self.cap.isOpened():
            self.cap.release()


async def run(pc, track, signaling_url):
    # 添加视频轨道
    pc.addTrack(track)

    # 创建 Offer
    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)

    print(f"正在连接控制室: {signaling_url} ...")

    # 发送 Offer
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                    signaling_url,
                    json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type},
                    timeout=5
            ) as resp:
                if resp.status == 200:
                    answer = await resp.json()
                    await pc.setRemoteDescription(
                        RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
                    )
                    print(">>> 连接成功！正在推流...")
                else:
                    print(f"连接被拒绝，状态码: {resp.status}")
                    return
    except Exception as e:
        print(f"连接失败: {e}")
        return

    # 保持运行
    print("按 Ctrl+C 停止推流")
    try:
        while True:
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True, help="控制室(接收端) IP 地址")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--id", type=int, default=1, help="本车编号 ID (1-10)")
    parser.add_argument("--camera_index", type=int, default=0, help="摄像头索引")
    args = parser.parse_args()

    # 在 URL 中带上 id 参数，例如: http://192.168.1.100:8080/offer?id=1
    signaling_url = f"http://{args.server}:{args.port}/offer?id={args.id}"

    try:
        video_track = CameraStreamTrack(camera_index=args.camera_index)
    except Exception as e:
        print(e)
        exit(1)

    pc = RTCPeerConnection()
    loop = asyncio.get_event_loop()

    try:
        loop.run_until_complete(run(pc, video_track, signaling_url))
    except KeyboardInterrupt:
        pass
    finally:
        print("正在关闭...")
        video_track.stop()
        loop.run_until_complete(pc.close())
