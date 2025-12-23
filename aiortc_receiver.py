import argparse
import asyncio
import json
import logging
import cv2
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription


#################################
# 使用：终端输入python aiortc_receiver.py #
#################################

# 基础日志显示 INFO 级别
logging.basicConfig(level=logging.INFO)
# 屏蔽 aioice 的 WinError 10049 报错
# 只有真正的警告或错误才会显示，绑定尝试信息将被隐藏
logging.getLogger("aioice").setLevel(logging.WARNING)


pcs = set()


async def display_stream(track):
    """

    接收并显示视频流的协程
    """
    print(f"Verified: 开始接收视频流轨道: {track.kind}")
    window_name = "Robot Stream Monitor"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        try:
            # 等待接收下一帧
            frame = await track.recv()

            # 转换为 numpy 数组 (BGR 格式用于 OpenCV 显示)
            img = frame.to_ndarray(format="bgr24")

            # 在接收端显示
            cv2.imshow(window_name, img)

            # 必须有 waitKey，否则窗口会卡死
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        except Exception as e:
            # 只有真正的连接断开才会打印这里
            print(f"流传输结束: {e}")
            break

    cv2.destroyAllWindows()


async def offer(request):
    params = await request.json()
    offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

    pc = RTCPeerConnection()
    pcs.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        # 这里只会打印关键的状态变化，比如 connected, failed
        print(f"连接状态变更: {pc.connectionState}")
        if pc.connectionState == "failed":
            await pc.close()
            pcs.discard(pc)

    @pc.on("track")
    def on_track(track):
        if track.kind == "video":
            print(">>> 收到视频信号，正在启动播放窗口...")
            asyncio.ensure_future(display_stream(track))

    await pc.setRemoteDescription(offer)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return web.Response(
        content_type="application/json",
        text=json.dumps(
            {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}
        ),
    )


async def on_shutdown(app):
    coros = [pc.close() for pc in pcs]
    await asyncio.gather(*coros)
    pcs.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="接收端 (控制室)")
    parser.add_argument("--host", default="0.0.0.0", help="监听 IP")
    parser.add_argument("--port", type=int, default=8080, help="监听端口")
    args = parser.parse_args()

    app = web.Application()
    app.router.add_post("/offer", offer)
    app.on_shutdown.append(on_shutdown)

    print(f"=================================================")
    print(f"监听地址: http://{args.host}:{args.port}")
    print(f"=================================================")

    web.run_app(app, access_log=None, host=args.host, port=args.port)
