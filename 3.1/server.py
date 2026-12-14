import argparse
import base64
import json
import math
import threading
import uuid
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np

from search import follow, merge_clips, timeline
from tracking3.server import make_handler
from vision import Vision, record

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8731)
    parser.add_argument('--data', type=Path, default=ROOT / 'workspace')
    parser.add_argument('--detector', default='yolov8n.pt')
    parser.add_argument('--reid', default=str(ROOT.parent / '3.0/app/models/osnet_x0_25_msmt17.pth'))
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    config = args.data / 'cameras.json'
    cameras = json.loads(config.read_text()) if config.exists() else {}
    lock = threading.Lock()
    jobs = {}
    model = None

    def asset(key):
        return args.data / (uuid.UUID(key).hex + '.mp4')

    def run(job, request, setup):
        nonlocal model
        try:
            if model is None:
                model = Vision(args.detector, args.reid)
            start, end = float(request['start']), float(request['end'])
            threshold = float(request['threshold'])
            seed = request['camera']
            if not (0 <= start < end and end - start <= 86400 and 0 < threshold <= 1):
                raise ValueError('检查时间范围与相似度')
            raw = base64.b64decode(request['image'].split(',', 1)[1], validate=True)
            frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError('无法读取目标图像')
            ref = model.feature(frame)
            sources = {}

            def scan(key, at, until, gallery):
                camera = setup[key]
                legacy_origin = datetime.fromtimestamp(start).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
                offset = camera.get('recorded_at', legacy_origin + camera.get('offset', 0))
                if key not in sources:
                    if camera.get('stream'):
                        media = uuid.uuid4().hex
                        record(camera['stream'], asset(media), camera['duration'])
                        sources[key] = media, at
                    else:
                        if not camera.get('media'):
                            job['logs'].append(dict(text=f"缺少录像 · {camera['name']}", time=at))
                            return
                        sources[key] = camera['media'], offset
                media, offset = sources[key]
                if until <= offset:
                    return
                for clip in model.scan(asset(media), max(0, at-offset), until-offset, gallery, media, threshold):
                    clip['seek'] = clip['start']
                    for field in ('start', 'end', 'edge'):
                        if clip[field] is not None:
                            clip[field] += offset
                    yield clip

            job['clips'] = merge_clips(follow(setup, seed, start, end, ref, scan,
                                  lambda text, at: job['logs'].append(dict(text=text, time=at))))
            job['status'] = 'done'
        except Exception as error:
            job.update(status='error', error=str(error))

    class Handler(make_handler(None, None, None)):
        def do_GET(self):
            try:
                self.check_local()
                path = urlsplit(self.path).path
                if path == '/api/cameras':
                    self.output(cameras)
                elif path.startswith('/api/job/'):
                    job = jobs[path.rsplit('/', 1)[-1]]
                    self.output({**job, **timeline(job['clips'], job['reviews'])})
                elif path.startswith('/video/'):
                    self.send_file(asset(path.rsplit('/', 1)[-1]))
                elif path in ('/', '/app.js', '/style.css'):
                    self.send_file(ROOT / 'static' / ('index.html' if path == '/' else path[1:]))
                else:
                    self.output({'error': '路径不存在'}, 404)
            except (ValueError, KeyError, OSError) as error:
                self.output({'error': str(error)}, 404)

        def do_POST(self):
            nonlocal cameras
            try:
                self.check_local()
                length = int(self.headers['Content-Length'])
                path = urlsplit(self.path).path
                if path == '/api/upload':
                    key = uuid.uuid4().hex
                    with asset(key).open('wb') as target:
                        remaining = length
                        while remaining > 0:
                            data = self.rfile.read(min(1048576, remaining))
                            if not data:
                                raise ValueError('上传中断')
                            target.write(data)
                            remaining -= len(data)
                    self.output({'media': key})
                    return
                if not 0 < length <= 12_000_000:
                    raise ValueError('请求大小超限')
                data = json.loads(self.rfile.read(length))
                with lock:
                    if path == '/api/cameras':
                        for key, camera in data.items():
                            uuid.UUID(key)
                            if (not camera['name'].strip() or not math.isfinite(camera.get('recorded_at', camera.get('offset', 0)))
                                    or not 1 <= camera['duration'] <= 300):
                                raise ValueError('请核对机位名称、时间偏移和采集时长')
                            for neighbor in camera['neighbors']:
                                if neighbor == key or neighbor not in data:
                                    raise ValueError('邻接机位无效')
                            if camera.get('media'):
                                if not asset(camera['media']).is_file():
                                    raise ValueError('录像未上传')
                            if camera.get('stream'):
                                url = urlsplit(camera['stream'])
                                if url.scheme != 'rtsp' or not url.hostname or url.username is not None or url.password is not None:
                                    raise ValueError('请使用无账号密码的本机 RTSP 转发地址')
                        temporary = config.with_suffix('.tmp')
                        temporary.write_text(json.dumps(data, ensure_ascii=False))
                        temporary.replace(config)
                        cameras = data
                        self.output(cameras)
                    elif path == '/api/search':
                        if any(job['status'] == 'running' for job in jobs.values()):
                            raise ValueError('已有查找在运行')
                        if data['camera'] not in cameras:
                            raise ValueError('请选择起点摄像头')
                        key = uuid.uuid4().hex
                        job = jobs[key] = dict(status='running', clips=[], logs=[], reviews={})
                        threading.Thread(target=run, args=(job, data, cameras), daemon=True).start()
                        self.output({'id': key})
                    elif path == '/api/review':
                        job = jobs[data['job']]
                        if data['decision'] not in ('confirmed', 'excluded', 'pending'):
                            raise ValueError('审核状态无效')
                        if data['clip'] not in {clip['id'] for clip in job['clips']}:
                            raise ValueError('片段不存在')
                        job['reviews'][data['clip']] = data['decision']
                        self.output({'ok': True})
                    else:
                        self.output({'error': '路径不存在'}, 404)
            except (ValueError, KeyError, TypeError, OSError) as error:
                self.output({'error': str(error)}, 400)

    print(f'http://127.0.0.1:{args.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
