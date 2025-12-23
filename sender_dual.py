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

# ================= 配置日志 =================
logging.basicConfig(level=logging.INFO)
logging.getLogger("aioice").setLevel(logging.WARNING)


# ===========================================

class CameraStreamTrack(VideoStreamTrack):
    """
    多线程摄像头采集轨道
    """

    def __init__(self, camera_index=0, label="Camera"):
        super().__init__()
        self.camera_index = camera_index
        self.label = label
        self.running = True
        self.latest_frame = None
        self.read_lock = threading.Lock()

        # Windows DirectShow
        if platform.system() == "Windows":
            self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(camera_index)

        # 设置分辨率 (双摄并发建议 320x240 或 640x480，视USB带宽而定)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        if not self.cap.isOpened():
            print(f"警告: 无法打开摄像头 Index={camera_index}")
            self.running = False
            return

        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _capture_loop(self):
        print(f"[{self.label}] 采集线程启动 (Index={self.camera_index})")
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                with self.read_lock:
                    self.latest_frame = frame
            else:
                # 某些时候 RealSense 初始化慢，给点容错
                time.sleep(0.1)
            time.sleep(0.01)

    async def recv(self):
        # 等待第一帧
        while self.latest_frame is None:
            if not self.running: return  # 如果摄像头没开成功，直接返回
            await asyncio.sleep(0.1)

        pts, time_base = await self.next_timestamp()

        with self.read_lock:
            frame = self.latest_frame.copy()

        new_frame = VideoFrame.from_ndarray(frame, format="bgr24")
        new_frame.pts = pts
        new_frame.time_base = time_base
        return new_frame

    def stop(self):
        self.running = False
        if hasattr(self, 'thread') and self.thread.is_alive():
            self.thread.join()
        if self.cap.isOpened():
            self.cap.release()


async def run(pc, tracks, signaling_url):
    # 将所有轨道加入连接
    for track in tracks:
        if track.running:
            pc.addTrack(track)
            print(f"已添加轨道: {track.label}")

    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)

    print(f"正在连接控制室: {signaling_url} ...")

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
                    print(">>> 连接成功！双摄正在推流...")
                else:
                    print(f"连接拒绝: {resp.status}")
                    return
    except Exception as e:
        print(f"连接失败: {e}")
        return

    print("按 Ctrl+C 停止")
    try:
        while True:
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True, help="接收端IP")
    parser.add_argument("--port", type=int, default=8080)
    # 允许用户指定两个摄像头的索引，默认为 0 和 1
    parser.add_argument("--cam1", type=int, default=0, help="主摄像头索引")
    parser.add_argument("--cam2", type=int, default=1, help="副摄像头索引")

    args = parser.parse_args()

    # 这里不再需要 id 参数，因为就一辆车
    signaling_url = f"http://{args.server}:{args.port}/offer"

    tracks = []
    try:
        # 创建两个摄像头轨道
        t1 = CameraStreamTrack(camera_index=args.cam1, label="Main Cam")
        t2 = CameraStreamTrack(camera_index=args.cam2, label="Sub Cam")
        tracks = [t1, t2]
    except Exception as e:
        print(f"初始化错误: {e}")
        exit(1)

    pc = RTCPeerConnection()
    loop = asyncio.get_event_loop()

    try:
        loop.run_until_complete(run(pc, tracks, signaling_url))
    except KeyboardInterrupt:
        pass
    finally:
        print("清理资源...")
        for t in tracks:
            t.stop()
        loop.run_until_complete(pc.close())
