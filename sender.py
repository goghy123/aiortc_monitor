import argparse
import asyncio
import logging
import cv2
import aiohttp
import threading
import time
import platform
from av import VideoFrame
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack

#################################################################
# 终端安装 pip install aiortc opencv-python aiohttp              #
# 使用：终端输入python sender.py --server 192.168.0.132           #
################################################################


# ================= 配置日志 =================
logging.basicConfig(level=logging.INFO)
# 屏蔽底层网络库尝试绑定无效网卡时的报错
logging.getLogger("aioice").setLevel(logging.WARNING)


class CameraStreamTrack(VideoStreamTrack):
    """
    使用多线程读取摄像头的自定义轨道
    解决了 OpenCV 缓冲区堆积导致的延迟问题，以及阻塞主线程导致的断连问题
    """

    def __init__(self, camera_index=0):
        super().__init__()
        self.camera_index = camera_index
        self.running = True
        self.latest_frame = None
        self.read_lock = threading.Lock()

        # 决定后端格式
        if platform.system() == "Windows":
            self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(camera_index)

        # 设置分辨率 (降低分辨率有助于减少局域网卡顿)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 Index={camera_index}")

        # 启动后台线程不断读取视频帧
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _capture_loop(self):
        """后台线程：尽全力读取最新帧，丢弃旧帧"""
        print(f"摄像头采集线程已启动 (Index={self.camera_index})")
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                with self.read_lock:
                    self.latest_frame = frame
            else:
                print("警告：从摄像头读取帧失败，尝试重连...")
                self.cap.release()
                time.sleep(1)
                # 尝试重连逻辑
                if platform.system() == "Windows":
                    self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
                else:
                    self.cap = cv2.VideoCapture(self.camera_index)

            # 稍微休眠一下避免CPU占用率100%，但要够短以保证流畅
            time.sleep(0.01)

    async def recv(self):
        """aiortc 调用的发送方法"""
        # 如果还没读到第一帧，先等待
        while self.latest_frame is None:
            await asyncio.sleep(0.1)

        # 获取时间戳
        pts, time_base = await self.next_timestamp()

        # 从缓存中取出最新一帧
        with self.read_lock:
            frame = self.latest_frame.copy()  # 复制一份，避免线程冲突

        # 转换为 aiortc 格式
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
    pc.addTrack(track)
    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)

    print(f"正在连接控制室: {signaling_url} ...")
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                    signaling_url,
                    json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type},
                    timeout=5  # 设置超时
            ) as resp:
                if resp.status == 200:
                    answer = await resp.json()
                    await pc.setRemoteDescription(
                        RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
                    )
                    print(">>> 连接成功！推流中...")
                else:
                    print(f"服务器拒绝连接，状态码: {resp.status}")
                    return
    except Exception as e:
        print(f"连接信令服务器失败: {e}")
        return

    # 保持运行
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
    parser.add_argument("--camera_index", type=int, default=0)
    args = parser.parse_args()

    signaling_url = f"http://{args.server}:{args.port}/offer"

    try:
        video_track = CameraStreamTrack(camera_index=args.camera_index)
    except Exception as e:
        print(f"摄像头初始化失败: {e}")
        exit(1)

    pc = RTCPeerConnection()
    loop = asyncio.get_event_loop()
    try:
        loop.run_until_complete(run(pc, video_track, signaling_url))
    except KeyboardInterrupt:
        pass
    finally:
        print("正在清理资源...")
        video_track.stop()
        loop.run_until_complete(pc.close())
