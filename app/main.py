"""Smash Score — FastAPI 서버.

    .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from . import analysis as A
from . import auth as AUTH
from . import court as C
from . import server_model as SM
from .render import make_preview, render_highlight, render_overlay

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "videos"
DATA.mkdir(parents=True, exist_ok=True)
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Smash Score", version="0.1")


@app.middleware("http")
async def no_stale_pages(request: Request, call_next):
    """화면 파일(html·js·css)은 매번 최신인지 확인하게 한다 (고친 뒤 예전 화면이 보이는 문제 방지)."""
    resp = await call_next(request)
    path = request.url.path
    if path in ("/", "/login", "/admin", "/sw.js", "/label", "/label/video", "/label/motion") or path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-cache"
    if path.startswith("/api/auth/") or path.startswith("/auth/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.middleware("http")
async def require_authenticated_owner(request: Request, call_next):
    path = request.url.path
    public = (
        path == "/login"
        or path == "/sw.js"
        or path.startswith("/static/")
        or path in {"/api/auth/me", "/api/auth/providers", "/auth/logout"}
        or path.startswith("/auth/login/")
        or path.startswith("/auth/callback/")
    )
    if public:
        return await call_next(request)

    user = await run_in_threadpool(AUTH.user_from_cookie, request.cookies.get(AUTH.SESSION_COOKIE))
    if user is None:
        if path.startswith("/api/"):
            return JSONResponse({"detail": "로그인이 필요해요"}, status_code=401)
        return RedirectResponse("/login", status_code=303)
    if user["status"] != "active":
        if path.startswith("/api/"):
            return JSONResponse({"detail": "관리자 승인이 필요해요", "status": user["status"]}, status_code=403)
        return RedirectResponse("/login", status_code=303)
    request.state.user = user

    if user["role"] != "admin":
        # 관리자 전용: 회원 관리 · 실험 · 정답 라벨. /api/court/fit 은 운영 화면 코트 지정이 쓰는 순수 계산이라 회원도 쓴다
        admin_page = path in {"/admin", "/lab", "/label"} or path.startswith("/label/")
        admin_api = (path.startswith("/api/auth/admin/") or path.startswith("/api/lab/")
                     or path.startswith("/api/img/") or (path.startswith("/api/court/") and path != "/api/court/fit"))
        if admin_page:
            return RedirectResponse("/", status_code=303)
        if admin_api:
            return JSONResponse({"detail": "관리자만 사용할 수 있어요"}, status_code=403)

    if request.method == "POST" and path == "/api/videos":
        try:
            size = int(request.headers.get("content-length") or 0)
        except ValueError:
            size = 0
        if size > MAX_UPLOAD + (1 << 20):
            return JSONResponse({"detail": UPLOAD_TOO_BIG}, status_code=413)

    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        if not AUTH.same_origin(request):
            return JSONResponse({"detail": "요청 출처를 확인할 수 없어요"}, status_code=403)

    if user["role"] != "admin":
        parts = path.split("/")
        video_id = None
        if len(parts) > 3 and parts[1:3] == ["api", "videos"]:
            video_id = parts[3]
        elif len(parts) > 3 and parts[1:3] == ["api", "lab"]:
            video_id = parts[3]
        elif len(parts) > 3 and parts[1:3] == ["api", "jobs"]:
            job = JOBS.get(parts[3])
            if job is not None:
                video_id = job.vid
        if video_id and await run_in_threadpool(AUTH.video_owner, video_id) != user["id"]:
            return JSONResponse({"detail": "이 영상에 접근할 권한이 없어요"}, status_code=404)
    return await call_next(request)

# ---------------------------------------------------------------- 저장소
# 영상 ID = data/videos 아래 폴더 이름. 영상 파일 이름에서 만든다 (예: match.mp4 → match)
ID_RE = re.compile(r"^[A-Za-z0-9가-힣][A-Za-z0-9가-힣_-]{0,63}$")


def name_id(filename: str) -> str:
    """파일 이름 → 폴더 이름. 영문·숫자·한글·-·_ 만 남기고, 이미 있으면 -2, -3 …을 붙인다."""
    stem = re.sub(r"[^A-Za-z0-9가-힣_-]+", "-", Path(filename or "video").stem).strip("-_")[:56] or "video"
    vid, n = stem, 2
    while (DATA / vid).exists():
        vid = f"{stem}-{n}"; n += 1
    return vid


def vdir(vid: str) -> Path:
    if not ID_RE.match(vid):
        raise HTTPException(400, "잘못된 영상 ID")
    d = DATA / vid
    if not d.exists():
        raise HTTPException(404, "영상을 찾을 수 없어요")
    return d


def read_json(p: Path, default=None):
    try:
        raw = p.read_bytes()
    except FileNotFoundError:
        return default
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp949", errors="replace")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return default


def write_json(p: Path, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def source_path(d: Path) -> Path:
    meta = read_json(d / "meta.json", {})
    return d / meta.get("file", "source.mp4")


_cap_lock = threading.Lock()
_caps: dict[str, cv2.VideoCapture] = {}


def read_frame(d: Path, idx: int) -> np.ndarray:
    key = str(d)
    with _cap_lock:
        cap = _caps.get(key)
        if cap is None:
            cap = cv2.VideoCapture(str(source_path(d)))
            _caps[key] = cap
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idx = max(0, min(idx, n - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
    if not ok:
        raise HTTPException(404, "프레임을 읽을 수 없어요")
    return img


def jpeg(img: np.ndarray, w: int | None = None, q: int = 88) -> bytes:
    if w and w < img.shape[1]:
        img = cv2.resize(img, (w, round(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


# ---------------------------------------------------------------- 작업(Job)
class Job:
    def __init__(self, kind: str, vid: str, stages: list[str]):
        self.id = uuid.uuid4().hex[:12]
        self.kind, self.vid = kind, vid
        self.stages = [{"name": s, "state": "wait", "progress": 0.0, "msg": ""} for s in stages]
        self.state = "queued"
        self.error = None
        self.created = time.time()
        self.stop = threading.Event()

    def stage(self, i: int, progress: float = 0.0, msg: str = ""):
        for j, s in enumerate(self.stages):
            if j < i:
                s["state"], s["progress"] = "done", 1.0
        s = self.stages[i]
        s["state"], s["progress"], s["msg"] = "run", float(progress), msg

    def finish_stage(self, i: int, msg: str = ""):
        self.stages[i].update(state="done", progress=1.0, msg=msg or self.stages[i]["msg"])

    @property
    def progress(self):
        return sum(s["progress"] for s in self.stages) / len(self.stages)

    def to_dict(self):
        return {"id": self.id, "kind": self.kind, "video_id": self.vid, "state": self.state, "error": self.error,
                "progress": round(self.progress, 4), "stages": self.stages}


JOBS: dict[str, Job] = {}
GPU_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")   # 분석은 한 번에 하나
CPU_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cpu")   # 렌더/변환


def submit(job: Job, fn, pool=GPU_POOL):
    JOBS[job.id] = job
    d = DATA / job.vid
    meta = read_json(d / "meta.json", {})
    meta.setdefault("jobs", {})[job.kind] = job.id
    write_json(d / "meta.json", meta)

    def run():
        job.state = "running"
        try:
            fn(job)
            job.state = "done"
        except InterruptedError:
            job.state, job.error = "cancelled", "취소했어요"
        except Exception as e:  # noqa: BLE001
            job.state, job.error = "error", f"{type(e).__name__}: {e}"
            traceback.print_exc()
            (d / f"{job.kind}_error.log").write_text(traceback.format_exc(), encoding="utf-8")
        finally:
            write_json(d / f"job_{job.kind}.json", job.to_dict())

    pool.submit(run)
    return job


def models():
    from .vision import get_models
    return get_models()


# ---------------------------------------------------------------- 정적 파일 / 상태
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/sw.js", include_in_schema=False)
def service_worker():
    return FileResponse(
        STATIC / "sw.js",
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/"},
    )


@app.get("/api/health")
def health():
    import onnxruntime as ort
    from . import scene as SC
    det = (ROOT / "Models/Detector/detect.i1120x640.onnx").exists()
    pose = any((ROOT / "Models/PoseEstimation").glob("*.onnx"))
    loaded = {}
    try:
        from .vision import _models
        if "det" in _models:
            loaded = {"detector": _models["det"].sess.get_providers()[0], "pose": _models["pose"].sess.get_providers()[0]}
    except Exception:
        pass
    return {"ok": det and pose, "detector": det, "pose": pose, "providers": ort.get_available_providers(),
            "loaded": loaded, "dino_device": str(SC.device())}


# ---------------------------------------------------------------- 영상
def probe(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise HTTPException(400, "영상을 열 수 없어요. mp4(H.264)나 mov 파일인지 확인해 주세요")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).strip("\x00").lower()
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(400, "첫 프레임을 읽을 수 없어요")
    return {"fps": round(fps, 3), "frames": n, "width": w, "height": h, "duration": round(n / fps, 2), "codec": codec}, img


MAX_UPLOAD = 1 << 30   # 영상 하나 최대 1GB
UPLOAD_TOO_BIG = "영상은 1GB까지 올릴 수 있어요"


def _busy(vid: str) -> bool:
    return any(j.vid == vid and j.state in {"queued", "running"} for j in list(JOBS.values()))


@app.post("/api/videos")
async def upload(request: Request, file: UploadFile = File(...)):
    """회원은 계정마다 가장 최근 영상 1개만 보관한다: 새 영상을 다 받으면 이전 영상은 기록까지 지운다 (관리자 제외)."""
    ext = Path(file.filename or "video.mp4").suffix.lower()
    if ext not in {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}:
        raise HTTPException(400, "mp4 · mov · mkv · avi · webm 파일만 올릴 수 있어요")
    user = request.state.user
    keep_one = user["role"] != "admin"
    old = AUTH.videos_of(user["id"]) if keep_one else []
    if any(_busy(v) for v in old):
        raise HTTPException(409, "이전 영상 작업(변환 · 분석 · 영상 만들기)이 끝난 뒤에 새 영상을 올려 주세요")
    with _reg_lock:
        vid = name_id(file.filename or "video")
        d = DATA / vid
        d.mkdir(parents=True)
    dst = d / f"source{ext}"
    try:
        size = 0
        with open(dst, "wb") as f:
            while chunk := await file.read(8 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, UPLOAD_TOO_BIG)
                f.write(chunk)
    except BaseException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    meta = _register(vid, d, dst, file.filename or dst.name)
    AUTH.assign_video(vid, user["id"])
    removed = []
    for v in old:   # 새 영상이 제대로 등록된 뒤에만 지운다 (업로드 실패로 이전 영상을 잃지 않게)
        if v != vid and not _busy(v):
            try:
                _remove_video(v)
                removed.append(v)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
    return {**meta, "removed": removed}


VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}
_reg_lock = threading.Lock()


def _register(vid: str, d: Path, dst: Path, name: str, **extra) -> dict:
    """영상 폴더에 메타·썸네일을 만들고, 필요하면 브라우저용 미리보기 변환을 건다."""
    ext = dst.suffix.lower()
    try:
        info, img = probe(dst)
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    cv2.imwrite(str(d / "thumb.jpg"), cv2.resize(img, (320, round(img.shape[0] * 320 / img.shape[1]))))
    meta = {"id": vid, "name": name, "file": dst.name, "created": time.time(), **info, "step": 1, **extra}
    write_json(d / "meta.json", meta)
    # 브라우저가 못 읽는 코덱이면 미리보기용 H.264 사본을 만든다
    if info["codec"] not in {"avc1", "h264", "x264"} or ext not in {".mp4", ".m4v", ".mov"}:
        job = Job("preview", vid, ["브라우저용 영상 변환"])
        def fn(job):
            job.stage(0)
            make_preview(str(dst), str(d / "preview.mp4"), lambda p, m: job.stage(0, p, m), info["frames"])
            job.finish_stage(0)
        submit(job, fn, CPU_POOL)
    return meta


def register_local_files():
    """data/videos 에 직접 넣어 둔 영상 파일을 등록한다 (복사 없이 원본을 가리키는 링크).

    폴더 이름은 파일 이름 (match.mp4 → data/videos/match/). 이미 등록된 파일은 건너뛴다.
    등록을 지워도 원본 파일은 남고, 원본이 남아 있으면 다음에 다시 등록된다.
    """
    with _reg_lock:
        done = set()
        for d in DATA.iterdir():
            if d.is_dir():
                m = read_json(d / "meta.json") or {}
                if m.get("local"):
                    done.add(Path(m["local"]).name)
        for f in sorted(DATA.iterdir()):
            if not f.is_file() or f.suffix.lower() not in VIDEO_EXT or f.name in done:
                continue
            vid = name_id(f.name)
            d = DATA / vid
            d.mkdir()
            dst = d / f"source{f.suffix.lower()}"
            try:
                if not dst.exists():
                    _link_source(f, dst)
                _register(vid, d, dst, f.name, local=str(f))
            except Exception:  # noqa: BLE001  (못 여는 파일은 건너뛴다)
                traceback.print_exc()
                shutil.rmtree(d, ignore_errors=True)


def _link_source(src: Path, dst: Path):
    """원본을 가리키는 링크. Windows는 심볼릭 링크에 관리자 권한(또는 개발자 모드)이 필요하므로
    하드 링크(같은 드라이브, 권한 불필요)로, 그것도 안 되면 복사로 대신한다."""
    try:
        dst.symlink_to(Path("..") / src.name)
    except OSError:
        try:
            dst.hardlink_to(src)
        except OSError:
            shutil.copy2(src, dst)


@app.get("/api/videos")
def list_videos(request: Request):
    user = request.state.user
    if user["role"] == "admin":
        register_local_files()
    out = []
    for d in sorted(DATA.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():  # data/videos 에 영상 파일을 직접 넣어 둔 경우 등
            continue
        meta = read_json(d / "meta.json")
        if meta:
            owner_id = AUTH.video_owner(meta.get("id", d.name))
            if owner_id is None and user["role"] == "admin":
                AUTH.assign_video(meta.get("id", d.name), user["id"])
                owner_id = user["id"]
            if user["role"] != "admin" and owner_id != user["id"]:
                continue
            meta["has_result"] = (d / "result.json").exists()
            out.append(meta)
    return out


@app.get("/api/videos/{vid}")
def get_video(vid: str):
    d = vdir(vid)
    meta = read_json(d / "meta.json", {})
    meta["config"] = read_json(d / "match.json")
    meta["has_result"] = (d / "result.json").exists()
    meta["has_overlay"] = (d / "overlay.mp4").exists()
    meta["has_preview"] = (d / "preview.mp4").exists()
    meta["has_public"] = (d / "public.mp4").exists()
    meta["has_tracks"] = (d / "tracks.npz").exists()
    meta["has_highlight"] = (d / "highlight.mp4").exists()
    meta["active_jobs"] = {k: JOBS[j].to_dict() for k, j in meta.get("jobs", {}).items() if j in JOBS}
    return meta


def _remove_video(vid: str):
    d = vdir(vid)
    with _cap_lock:
        cap = _caps.pop(str(d), None)
        if cap:
            cap.release()
    shutil.rmtree(d)
    AUTH.unassign_video(vid)


@app.delete("/api/videos/{vid}")
def delete_video(vid: str):
    _remove_video(vid)
    return {"ok": True}


@app.patch("/api/videos/{vid}/meta")
def patch_meta(vid: str, body: dict):
    d = vdir(vid)
    meta = read_json(d / "meta.json", {})
    for k in ("step", "name", "mode", "mstep"):   # mode: auto(AI 분석) | manual(직접 기록) · mstep: 직접 기록 단계
        if k in body:
            meta[k] = body[k]
    if "report_t" in body:   # 경기 리포트 배경 장면(초). None 이면 자동(가장 긴 랠리 가운데)
        v = body["report_t"]
        meta["report_t"] = None if v is None else max(0.0, float(v))
    # 방식을 바꾸면 점수 영상에 쓸 result.json 도 그 방식 것으로 (AI 결과 ↔ 직접 기록)
    cur = read_json(d / "result.json")
    cur_manual = bool(cur and (cur.get("setup") or {}).get("input") == "manual")
    if body.get("mode") == "auto" and cur_manual:
        ai = read_json(d / "result_ai.json")
        if ai:
            write_json(d / "result.json", ai); (d / "result_ai.json").unlink()
        else:
            (d / "result.json").unlink()
    elif body.get("mode") == "manual" and not cur_manual:
        m = read_json(d / "manual.json")
        if m and m.get("setup"):
            _manual_result(d, ManualReq(**{k: m[k] for k in ("setup", "points", "confirmed", "highlights") if k in m}))
    write_json(d / "meta.json", meta)
    return meta


@app.get("/api/videos/{vid}/thumb")
def thumb(vid: str):
    d = vdir(vid)
    p = d / "thumb.jpg"
    if not p.is_file():   # 예전에 등록한 영상 등 썸네일이 없으면 첫 프레임으로 다시 만든다
        try:
            img = read_frame(d, 0)
        except Exception:  # noqa: BLE001
            raise HTTPException(404, "썸네일을 만들 수 없어요")
        cv2.imwrite(str(p), cv2.resize(img, (320, round(img.shape[0] * 320 / img.shape[1]))))
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/videos/{vid}/frames/{idx}")
def frame(vid: str, idx: int, w: int | None = None):
    img = read_frame(vdir(vid), idx)
    return Response(jpeg(img, w), media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.get("/api/videos/{vid}/stream")
def stream(vid: str, request: Request, kind: str = "auto"):
    """영상 재생 (Range 지원). kind: auto | source | preview | overlay | public | truth_overlay(정답 라벨 기준 점수)"""
    d = vdir(vid)
    if kind in ("overlay", "public", "highlight"):
        p = d / f"{kind}.mp4"
    elif kind == "truth_overlay":   # tools/render_truth.py 결과 (폴더 이름.mp4)
        p = d / f"{vid}.mp4"
    elif kind == "preview" or (kind == "auto" and (d / "preview.mp4").exists()):
        p = d / "preview.mp4"
    else:
        p = source_path(d)
    if not p.exists():
        raise HTTPException(404, "파일이 아직 없어요")
    size = p.stat().st_size
    rng = request.headers.get("range")
    ctype = "video/mp4" if p.suffix in {".mp4", ".m4v"} else "video/quicktime" if p.suffix == ".mov" else "video/webm" if p.suffix == ".webm" else "application/octet-stream"
    if not rng:
        return FileResponse(p, media_type=ctype, headers={"Accept-Ranges": "bytes"})
    m = re.match(r"bytes=(\d*)-(\d*)", rng)
    start = int(m.group(1) or 0)
    end = min(int(m.group(2)) if m.group(2) else start + (4 << 20) - 1, size - 1)

    def it():
        with open(p, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                b = f.read(min(1 << 20, left))
                if not b:
                    break
                left -= len(b)
                yield b

    return StreamingResponse(it(), status_code=206, media_type=ctype, headers={
        "Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes", "Content-Length": str(end - start + 1)})


# ---------------------------------------------------------------- 검출
def _detect(img: np.ndarray, H=None):
    det, pose = models()
    b = det(img, conf=0.3)
    kp = pose(img, b) if len(b) else np.zeros((0, 17, 3))
    out = []
    for i, (bb, kk) in enumerate(zip(b, kp)):
        item = {"id": i + 1, "box": [round(float(v), 1) for v in bb[:4]], "conf": round(float(bb[4]), 3),
                "kps": [[round(float(x), 1), round(float(y), 1), round(float(c), 2)] for x, y, c in kk]}
        if H is not None:
            fx, fy = C.foot_point(bb, kk)
            xy = C.to_court(H, [[fx, fy]])[0]
            item["court"] = [round(float(xy[0]), 2), round(float(xy[1]), 2)]
            item["in_play"] = bool(C.in_play(xy))
            item["side"] = C.side_of(xy[1])
        out.append(item)
    return out


class DetectReq(BaseModel):
    frame: int
    corners: list[list[float]] | None = None


@app.post("/api/videos/{vid}/detect")
def detect(vid: str, req: DetectReq):
    d = vdir(vid)
    img = read_frame(d, req.frame)
    H = C.homography(req.corners) if req.corners and len(req.corners) == 4 else None
    return {"frame": req.frame, "people": _detect(img, H)}


class CourtAutoReq(BaseModel):
    frame: int


@app.post("/api/videos/{vid}/court/auto")
def court_auto(vid: str, req: CourtAutoReq):
    """이 프레임에서 코트를 자동으로 찾아 코트 지정 화면용 점·라인(1차 값)을 돌려준다. 사용자가 끌어서 고친다."""
    from . import court_auto as CA
    from . import vision as V
    d = vdir(vid)
    img = read_frame(d, req.frame)
    people_detection = V.DET_PATH.is_file() and any(V.POSE_DIR.glob("*.onnx"))
    feet = [C.foot_point(np.array(p["box"]), np.array(p["kps"])) for p in _detect(img)] if people_detection else []
    H, info = CA.find(img, feet)
    if H is None:
        raise HTTPException(422, f"코트를 자동으로 찾지 못했어요: {info['why']}. 직접 찍어 주세요")
    h, w = img.shape[:2]
    info["alts"] = [CA.handles(a, w, h) for a in info.get("alts", [])[1:]]   # 다른 후보 (고르기 화면용 · 첫째는 본 결과)
    # 확실: 선수가 양쪽 반코트에 3명 이상 들어가고, 화면 안 코트 라인의 절반 이상이 실제 라인 위
    return {"frame": req.frame, **CA.handles(H, w, h), **info,
            "sure": bool(info["players"] >= 3 and info["line_ratio"] >= 0.5),
            "people_detection": people_detection}


_MASKS: dict = {}   # (vid, frame) → 라인 후보 거리 변환 등 (반코트 찍는 동안 같은 프레임을 여러 번 쓴다)


def _court_masks(vid: str, frame: int):
    from . import court_auto as CA
    k = (vid, frame)
    if k not in _MASKS:
        if len(_MASKS) >= 4:
            _MASKS.pop(next(iter(_MASKS)))
        _MASKS[k] = CA.masks(read_frame(vdir(vid), frame))
    return _MASKS[k]


class HalfPoint(BaseModel):
    court: list[float]
    px: list[float]


class CourtHalfReq(BaseModel):
    frame: int
    half: str = "near"            # 사람이 찍은 반코트: near(카메라 쪽) | far(네트 너머)
    points: list[HalfPoint]       # 그 반코트의 교차점 4개 이상


@app.post("/api/videos/{vid}/court/half")
def court_half(vid: str, req: CourtHalfReq):
    """반코트 교차점만 찍으면 반대편 반코트까지: 찍은 점으로 코트를 구한 뒤, 찍은 점은 거의 그대로 두고
    반대편 라인을 영상의 실제 라인에 맞춘다. 반대편 끝 모서리 2곳(끌어서 고칠 손잡이)을 돌려준다."""
    from . import court_auto as CA
    from .lab import CourtPoint, fit_court
    if len(req.points) < 4:
        raise HTTPException(400, "교차점을 4개 이상 찍어 주세요")
    pts = [CourtPoint(court=p.court, px=p.px) for p in req.points]
    try:
        r = fit_court(pts)
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        raise HTTPException(400, "점 배치로 코트를 정할 수 없어요. 다른 줄의 교차점을 섞어 찍어 주세요")
    # 이름과 다른 교차점을 찍은 점 하나 찾기: 하나씩 빼고 맞춰 본다. 빼면 나머지가 서로 맞고(6개 이상일 때),
    # 카메라로 말이 되고, 코트 라인이 영상의 실제 라인에 더 많이 겹치고, 뺀 점만 크게 벗어나면 그 점
    mk = _court_masks(vid, req.frame)
    h, w = mk[0].shape
    allm = np.ones(len(CA.MS), bool)
    outlier, keep = None, list(range(len(pts)))
    if len(pts) >= 5 and r["mean_err"] > 4:
        H_all = np.asarray(r["h_court2px"], float)
        base = CA._on_ratio(H_all, mk[1], mk[2], allm)[0] if CA._cam_ok(H_all[None], w, h, CA.CAM_ASYM_HALF)[0] else 0.0
        best = None
        for i in range(len(pts)):
            sub = [p for j, p in enumerate(pts) if j != i]
            try:
                ri = fit_court(sub)
            except Exception:  # noqa: BLE001  (한 줄에 몰린 묶음 등)
                continue
            Hi = np.asarray(ri["h_court2px"], float)
            if (len(sub) >= 5 and ri["mean_err"] > 6) or not CA._sane(Hi[None], (h, w))[0] or not CA._cam_ok(Hi[None], w, h, CA.CAM_ASYM_HALF)[0]:
                continue
            off = float(np.linalg.norm(CA.project(Hi[None], np.array([pts[i].court], float))[0][0, 0] - np.array(pts[i].px)))
            ratio = CA._on_ratio(Hi, mk[1], mk[2], allm)[0]
            if off > 15 and (best is None or ratio > best[1]):
                best = (i, ratio)
        if best and best[1] >= base + 0.08:
            outlier = best[0]; keep = [j for j in range(len(pts)) if j != outlier]
            r = fit_court([pts[j] for j in keep])
    H0 = np.asarray(r["h_court2px"], float)
    H, info = CA.snap_half(H0, [pts[j].court for j in keep], [pts[j].px for j in keep], mk, req.half)
    corners = [(0.0, 0.0), (CA.W, 0.0)] if req.half == "near" else [(0.0, CA.L), (CA.W, CA.L)]
    q, wz = CA.project(H[None], np.array(corners))
    handles = [{"court": [float(c[0]), float(c[1])], "px": [round(float(v), 1) for v in q[0, i]]}
               for i, c in enumerate(corners) if wz[0, i] > 0]
    return {"handles": handles, "mean_err": r["mean_err"], "outlier": outlier, **info}


@app.get("/api/videos/{vid}/suggest-frames")
def suggest_frames(vid: str, n: int = 6, samples: int = 36):
    """선수 4명이 잘 보이는 프레임 추천 (사람 수가 4에 가깝고 확신도가 높은 프레임)."""
    d = vdir(vid)
    cache = d / "suggest.json"
    if (c := read_json(cache)) is not None:
        return c
    meta = read_json(d / "meta.json", {})
    total = meta.get("frames", 1)
    idxs = np.linspace(total * 0.03, total * 0.97, samples).astype(int)
    det, _ = models()
    cap = cv2.VideoCapture(str(source_path(d)))
    cands = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, img = cap.read()
        if not ok:
            continue
        b = det(img, conf=0.4)
        h = img.shape[0]
        big = [x for x in b if (x[3] - x[1]) > h * 0.06]
        cnt = len(big)
        score = -abs(cnt - 4) * 2 + (float(np.mean([x[4] for x in big])) if big else 0)
        cands.append({"frame": int(i), "people": cnt, "score": round(score, 3)})
    cap.release()
    cands.sort(key=lambda c: -c["score"])
    picked = []
    gap = total / (n * 3)
    for c in cands:
        if all(abs(c["frame"] - p["frame"]) > gap for p in picked):
            picked.append(c)
        if len(picked) == n:
            break
    picked.sort(key=lambda c: c["frame"])
    write_json(cache, picked)
    return picked


# ---------------------------------------------------------------- 설정 (match.json 형식 유지)
class TeamIn(BaseModel):
    name: str = ""
    bboxes: list[list[float]] = Field(default_factory=list)
    players: list[str] = Field(default_factory=list)   # 선수 이름 (bboxes 와 같은 순서). 비우면 'A팀-선수A' 식


class ConfigIn(BaseModel):
    ref_frame: int
    corners: list[list[float]] = Field(default_factory=list)   # 예전 방식 (꼭짓점 4개)
    points: list[dict] = Field(default_factory=list)            # 코트 점 [{court:[x,y] m, px:[x,y]}]
    lines: list[dict] = Field(default_factory=list)             # 코트 라인 [{line:[[x,y],[x,y]] m, px:[[x,y],...]}]
    teams: dict[str, TeamIn]      # "A" / "B"
    officials: list[list[float]] = Field(default_factory=list)   # 심판·선심 박스 (선수 후보에서 제외)
    match: dict = Field(default_factory=dict)


@app.put("/api/videos/{vid}/config")
def put_config(vid: str, body: ConfigIn):
    d = vdir(vid)
    meta = read_json(d / "meta.json", {})
    fit = None
    if body.points or body.lines:   # 점·라인으로 맞춘 코트 (꼭짓점이 화면 밖이어도 됨)
        from app.lab import fit_court, CourtPoint, CourtLine
        try:
            fit = fit_court([CourtPoint(**p) for p in body.points], [CourtLine(**l) for l in body.lines if len(l.get("px", [])) >= 2])
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"코트를 맞출 수 없어요: {e}")
        H = np.asarray(fit["homography"], np.float64)
        body.corners = C.to_px(H, C.COURT).round(1).tolist()
    elif len(body.corners) == 4:
        H = C.homography(body.corners)
    else:
        raise HTTPException(400, "코트 점·라인이 필요해요")
    teams = {}
    for key, num in (("A", "1"), ("B", "2")):
        t = body.teams.get(key, TeamIn())
        pos = [C.to_court(H, [[(b[0] + b[2]) / 2, b[3]]])[0].round(3).tolist() for b in t.bboxes]
        sides = [C.side_of(p[1]) for p in pos]
        side = max(set(sides), key=sides.count) if sides else ("far" if key == "A" else "near")
        teams[num] = {"name": t.name or f"팀 {key}", "bboxes": t.bboxes, "court_pos": pos, "side": side,
                      "players": [(n or "").strip()[:16] for n in t.players[:len(t.bboxes)]]}
    if teams["1"]["side"] == teams["2"]["side"]:
        raise HTTPException(400, "두 팀이 네트의 같은 쪽에 있어요. 선수 선택을 확인해 주세요")
    match = {"mode": "doubles", "first": "A", "scoreA": 0, "scoreB": 0, "target": 21, "ours": "A", "scoreboard": True, "game": 1}
    match.update(body.match)
    teams_far_first(teams, match)   # 팀 A = 처음 위 코트(먼 쪽), 팀 B = 아래 코트(가까운 쪽)
    cfg = {
        "video": f"data/videos/{vid}/{meta.get('file')}",
        "fps": meta.get("fps"), "frame_size": [meta.get("width"), meta.get("height")],
        "ref_frame": body.ref_frame,
        "court_corners_px": body.corners, "corner_order": C.CORNER_ORDER,
        "homography": H.tolist(),
        **({"points": body.points, "lines": body.lines, "h_court2px": np.asarray(fit["h_court2px"]).tolist(),
            "point_errors": fit["errors"], "line_errors": fit["line_errors"], "mirrored": fit["mirrored"]} if fit else {}),
        "teams": teams, "match": match,
        "officials": [{"bbox": b, "court_pos": C.to_court(H, [[(b[0] + b[2]) / 2, b[3]]])[0].round(3).tolist()}
                      for b in body.officials if len(b) >= 4],
        "saved": time.time(),
    }
    write_json(d / "match.json", cfg)
    return cfg


# ---------------------------------------------------------------- 움직임 분석 (app/movement.py)
@app.get("/api/videos/{vid}/movement")
def movement(vid: str):
    """선수별 이동 거리·속도·네트 앞 비율, 랠리별 이동량, 미니맵 위치. 추적·분석 결과가 있어야 한다."""
    from . import movement as MV
    d = vdir(vid)
    if not all((d / f).exists() for f in ("match.json", "tracks.npz", "result.json")):
        raise HTTPException(404, "움직임 분석은 AI 분석이 끝난 영상에서만 볼 수 있어요")
    return MV.compute(d, str(source_path(d)))


class PlayerNamesIn(BaseModel):
    A: list[str] = Field(default_factory=list)
    B: list[str] = Field(default_factory=list)


@app.patch("/api/videos/{vid}/players")
def set_player_names(vid: str, body: PlayerNamesIn):
    """선수 이름만 바꾼다 (분석은 다시 안 함). 순서 = 선수 선택 때 고른 순서. 빈 칸은 'A팀-선수A' 식 기본 이름"""
    from . import movement as MV
    d = vdir(vid)
    cfg = read_json(d / "match.json")
    if cfg is None:
        raise HTTPException(404, "아직 설정이 없어요")
    for num, names in (("1", body.A), ("2", body.B)):
        cfg["teams"][num]["players"] = [(n or "").strip()[:16] for n in names[:2]]
    write_json(d / "match.json", cfg)
    return {"names": MV.player_names(cfg)}


@app.get("/api/videos/{vid}/config")
def get_config(vid: str):
    cfg = read_json(vdir(vid) / "match.json")
    if cfg is None:
        raise HTTPException(404, "아직 설정이 없어요")
    return cfg


def teams_far_first(teams: dict, match: dict) -> bool:
    """팀 A = 경기 시작 때 카메라에서 먼 쪽(위 코트), 팀 B = 가까운 쪽으로 고정한다.
    A 로 고른 선수가 가까운 쪽이면 두 팀(선수·이름)을 맞바꾸고, 팀 글자를 쓰는 경기 설정(첫 서브·시작 점수·우리 팀·최종 점수)도 같이 바꾼다.
    바꿨으면 True."""
    if teams["1"]["side"] != "near":
        return False
    teams["1"], teams["2"] = teams["2"], teams["1"]
    ab = {"A": "B", "B": "A"}
    for k in ("first", "ours"):
        if match.get(k) in ab:
            match[k] = ab[match[k]]
    match["scoreA"], match["scoreB"] = match.get("scoreB", 0), match.get("scoreA", 0)
    if isinstance(match.get("final"), dict):
        match["final"] = {"A": match["final"].get("B"), "B": match["final"].get("A")}
    return True


# ---------------------------------------------------------------- 분석
def _setup_from(cfg: dict) -> tuple[dict, dict]:
    m = dict(cfg.get("match", {}))
    m["nameA"], m["nameB"] = cfg["teams"]["1"]["name"], cfg["teams"]["2"]["name"]
    sides = {"A": cfg["teams"]["1"]["side"], "B": cfg["teams"]["2"]["side"]}
    return m, sides


def fill_frames(events: list, fps) -> list:
    """프레임 번호가 빈 이벤트(직접 넣은 첫 서브 시각 start_mark 등)에 시각 × fps 로 채운다. 영상 만들기가 프레임으로 정렬한다."""
    fps = float(fps or 30.0)
    for e in events:
        if e.get("frame") is None and e.get("t") is not None:
            e["frame"] = int(round(float(e["t"]) * fps))
        if "frame_still" in e and e["frame_still"] is None:
            e["frame_still"] = e["frame"]
    return events


def _freeze(evs: list, prev: list, touched: set) -> None:
    """편집 목록에서 하나를 고치면 나머지는 지금 보이는 대로 고정: 센 서브는 keep=서버 팀, 안 쓴 후보는 keep_out.
    (예전엔 고칠 때마다 최종 점수에 맞추려고 손대지 않은 줄까지 바뀌었다.) 고친 이벤트는 고정하지 않는다."""
    by = {e.get("id"): e for e in prev}
    for e in evs:
        p = by.get(e.get("id"))
        if p is None or e.get("id") in touched or e.get("override") or e.get("removed") or e.get("kind") == "point":
            continue
        if p.get("server") and not p.get("skipped") and not p.get("removed"):
            e["keep"] = p["server"]; e.pop("keep_out", None)
        elif p.get("skipped") and not e.get("confirmed"):
            e["keep_out"] = True; e.pop("keep", None)


def _unfreeze(events: list) -> list:
    """최종 점수·서브 팀 판단·첫 서브 시각을 바꾸면 고정을 풀고 다시 전체를 맞춘다"""
    for e in events:
        e.pop("keep", None); e.pop("keep_out", None)
    return events


def _rescore(d: Path, events: list, cfg: dict) -> dict:
    setup, sides = _setup_from(cfg)
    judge = setup.get("server_judge") if setup.get("server_judge") in SM.JUDGES else "algorithm"
    SM.apply(events, judge, lambda: A.load_tracks(d / "tracks.npz") if (d / "tracks.npz").exists() else None)
    # 고정(keep · keep_out)은 계산에서만 '팀 지정·확정' · '뺌'으로 쓰고, 화면에는 사람이 고친 것으로 보이지 않게 되돌린다
    calc = []
    for e in events:
        c = dict(e)
        if c.get("keep") and not c.get("override"):
            c["override"] = c["keep"]; c["confirmed"] = True; c["_kept"] = True
        if c.get("keep_out") and not c.get("removed"):
            c["removed"] = True; c["_kept_out"] = True
        calc.append(c)
    scored, summary = A.score_events(calc, setup, sides)
    if summary.get("final_failed") and any(c.get("_kept") or c.get("_kept_out") for c in calc):
        # 고정(편집할 때 '그대로 두기')된 줄 때문에 최종 점수를 못 맞추면, 고정만 풀고 다시 맞춘다 (직접 고친 줄은 그대로)
        _unfreeze(events)
        scored, summary = A.score_events([dict(e) for e in events], setup, sides)
        summary["unfrozen"] = True
    for e in scored:
        if e.pop("_kept", None):
            e.pop("override", None); e.pop("confirmed", None); e["auto"] = e.get("server")
        if e.pop("_kept_out", None):
            e.pop("removed", None); e["skipped"] = True
    fill_frames(scored, cfg.get("fps"))
    summary["judge"] = judge
    res = {"events": scored, "summary": summary, "setup": setup, "sides": sides,
           "fps": cfg.get("fps"), "updated": time.time()}
    write_json(d / "result.json", res)
    with open(d / "events.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "frame", "game", "server_team", "server_name", "service_box", "score_A", "score_B",
                    "confidence", "manual", "removed", "flags"])
        for e in scored:
            nm = setup["nameA"] if e.get("server") == "A" else setup["nameB"] if e.get("server") == "B" else ""
            w.writerow([round(e["t"], 2), e["frame"], e.get("game"), e.get("server") or "", nm, e.get("box") or "",
                        e["score"]["A"], e["score"]["B"], e.get("conf"), bool(e.get("override") or e.get("kind") == "point"),
                        bool(e.get("removed")), " / ".join(e.get("flags", []))])
    return res


@app.post("/api/videos/{vid}/analyze")
def analyze(vid: str):
    d = vdir(vid)
    cfg = read_json(d / "match.json")
    if cfg is None:
        raise HTTPException(400, "먼저 코트와 선수를 지정해 주세요")
    meta = read_json(d / "meta.json", {})
    running = meta.get("jobs", {}).get("analyze")
    if running in JOBS and JOBS[running].state in {"queued", "running"}:
        return JOBS[running].to_dict()
    job = Job("analyze", vid, ["모델 준비", "선수 추적 · 자세 추정", "서브 장면 찾기", "점수 계산"])

    def fn(job: Job):
        job.stage(0, 0.3, "Detector · Pose 불러오는 중")
        ms = models()
        job.finish_stage(0, "GPU" if "CUDA" in ms[0].sess.get_providers()[0] else "CPU")
        job.stage(1)
        t0 = time.time()

        def prog(p, msg):
            el = time.time() - t0
            eta = el / max(p, 1e-3) * (1 - p)
            job.stage(1, p, f"{msg} · 남은 시간 약 {int(eta // 60)}분 {int(eta % 60)}초")

        from . import camera as CAM   # 중간에 카메라가 움직였으면 구간마다 코트를 다시 맞춘다 (camera.json)
        cam = CAM.load_or_solve(str(source_path(d)), cfg, d / "camera.json", lambda p, m: prog(0.02 * p, m))
        tr = A.track(str(source_path(d)), cfg, ms, prog, stop=job.stop, cam=cam)
        A.save_tracks(tr, d / "tracks.npz")
        A.write_players_csv(tr, d / "players.csv")
        job.finish_stage(1, f"{len(tr['frames']):,}개 프레임 분석")
        job.stage(2, 0.5)
        cands = A.find_serves(tr, cfg.get("match", {}).get("mode", "doubles"))
        job.stage(2, 0.7, "코트 교대 찾기 (옷 색)")
        A.serve_looks(str(source_path(d)), tr, cfg, cands)
        # 경기 상태 모델: 서브 후보마다 진짜 서브일 확률(p_serve) → 점수 계산이 쓰기·빼기를 저울질 (가짜 서브 줄임)
        job.stage(2, 0.9, "서브 장면 확인 (상태 모델)")
        try:
            from . import state_net as SN
            scene = None
            if SN.IMG_MODEL.exists():   # 화면 이미지 특징 (DINOv2) — 실패하면 관절 모델만
                try:
                    from . import scene as SC
                    job.stage(2, 0.75, "화면 장면 특징 뽑는 중 (이미지 모델)")
                    scene = SC.load_or_embed(str(source_path(d)), d / "scene.npz",
                                             lambda p: job.stage(2, 0.75 + 0.15 * p, "화면 장면 특징 뽑는 중 (이미지 모델)"), job.stop)
                except Exception:   # noqa: BLE001
                    traceback.print_exc()
            job.stage(2, 0.9, "서브 장면 확인 (상태 모델)")
            SN.add_p_serve(tr, cands, scene=scene)
        except Exception:   # noqa: BLE001  모델이 없거나 실패하면 예전처럼 규칙만
            traceback.print_exc()
        for i, c in enumerate(cands):
            c["id"] = f"e{i:04d}"
        write_json(d / "serves_raw.json", cands)
        job.finish_stage(2, f"서브 {len(cands)}개 찾음")
        job.stage(3, 0.5)
        _rescore(d, cands, cfg)
        job.finish_stage(3)
        meta2 = read_json(d / "meta.json", {})
        meta2["step"] = 6
        write_json(d / "meta.json", meta2)

    return submit(job, fn).to_dict()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "작업을 찾을 수 없어요 (서버가 다시 시작됐을 수 있어요)")
    return job.to_dict()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "작업을 찾을 수 없어요")
    job.stop.set()
    return job.to_dict()


@app.get("/api/videos/{vid}/result")
def result(vid: str):
    res = read_json(vdir(vid) / "result.json")
    if res is None:
        raise HTTPException(404, "아직 분석 결과가 없어요")
    return res


SAME_RALLY_S = 3.0   # s, 이미 센 득점과 이보다 가까운 시각은 같은 랠리 → 득점으로 더 넣지 않음


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


class EventPatch(BaseModel):
    id: str | None = None
    action: str                     # set_server | clear | remove | restore | add_serve | add_point | confirm | unconfirm
    team: str | None = None
    t: float | None = None
    frame: int | None = None


@app.patch("/api/videos/{vid}/events")
def patch_events(vid: str, body: list[EventPatch]):
    d = vdir(vid)
    cfg = read_json(d / "match.json")
    res = read_json(d / "result.json")
    if res is None or cfg is None:
        raise HTTPException(404, "아직 분석 결과가 없어요")
    keep = ("id", "t", "frame", "t_still", "frame_still", "box", "boxes", "p_near", "view", "seen", "front", "pos", "cues", "no_rally", "retry",
            "p_near_alg", "box_alg", "p_near_model", "model_server",   # 서브 팀 판단: 원래 알고리즘 값을 잃지 않게
            "override", "removed", "kind", "winner", "look", "pre_rally", "confirmed", "manual", "rescued", "t_end", "last_won",
            "keep", "keep_out", "p_serve", "p_state", "rally_end", "in_rally", "tcn")
    evs = [{k: e[k] for k in keep if k in e} for e in res["events"]]
    _freeze(evs, res["events"], {p.id for p in body if p.id})
    by = {e["id"]: e for e in evs}
    fps = cfg.get("fps") or 30
    for p in body:
        e = by.get(p.id) if p.id else None
        if p.action in {"set_server", "clear", "remove", "restore", "confirm", "unconfirm", "set_last_won"} and e is None:
            raise HTTPException(404, f"이벤트 {p.id} 없음")
        if p.action == "set_server":
            if p.team not in {"A", "B"}:
                raise HTTPException(400, "team은 A 또는 B")
            e["override"] = p.team
            if e.get("kind") == "point":
                e["winner"] = p.team
        elif p.action == "clear":
            e.pop("override", None)
        elif p.action == "remove":
            e["removed"] = True
        elif p.action == "restore":
            e.pop("removed", None)
        elif p.action == "confirm":     # 사람이 보고 '진짜 서브 맞음' (최종 점수 맞추기에서 빼지 않고, 의심 목록에서도 내림)
            e["confirmed"] = True; e.pop("removed", None)
        elif p.action == "unconfirm":
            e.pop("confirmed", None)
        elif p.action == "set_last_won":   # 마지막 랠리(다음 서브가 없음) 득점 팀. team 없으면 해제
            for x in evs:
                x.pop("last_won", None)
            if p.team in {"A", "B"}:
                e["last_won"] = p.team
        elif p.action in {"add_serve", "add_point"}:
            t = p.t if p.t is not None else (p.frame or 0) / fps
            fr = p.frame if p.frame is not None else int(round(t * fps))
            new = {"id": f"m{uuid.uuid4().hex[:6]}", "t": t, "frame": fr, "t_still": t, "frame_still": fr,
                   "box": None, "p_near": 0.5, "manual": True}
            if p.team in {"A", "B"}:
                new["override"] = p.team
            if p.action == "add_point":
                new["kind"] = "point"; new["winner"] = p.team or "A"; new["override"] = p.team or "A"
            evs.append(new); by[new["id"]] = new
        else:
            raise HTTPException(400, f"알 수 없는 action: {p.action}")
    # 한 랠리는 한 번만: 이번에 넣거나 되살린 서브가 이미 센 득점과 SAME_RALLY_S 안이면 막는다
    prev_live = {e.get("id") for e in res["events"] if not e.get("removed") and not e.get("skipped") and e.get("server")}
    added = {p.id for p in body if p.action in ("restore", "set_server") and p.id and p.id not in prev_live}
    added |= {e["id"] for e in evs if e["id"].startswith("m") and e["id"] not in {x.get("id") for x in res["events"]}}
    live_t = [e["t"] for e in res["events"] if e.get("id") in prev_live and e.get("id") not in {p.id for p in body if p.action == "remove"}]
    for e in evs:
        if e["id"] in added and not e.get("removed"):
            near = [t for t in live_t if abs(t - e["t"]) < SAME_RALLY_S]
            if near:
                raise HTTPException(409, f"같은 시간에 이미 득점이 있어요 ({_mmss(near[0])}). 한 랠리는 한 팀 득점만 될 수 있어요")
    # 수동 추가 이벤트는 manual 표시 유지
    for e in evs:
        if e["id"].startswith("m"):
            e["manual"] = True
    return _rescore(d, evs, cfg)


class FinalReq(BaseModel):
    A: int | None = None
    B: int | None = None


@app.patch("/api/videos/{vid}/final")
def patch_final(vid: str, body: FinalReq):
    """실제 최종 점수를 알면 넣는다. 그 점수에 맞는 흐름(가짜 서브는 빼고) 중 가장 그럴듯한 것으로 다시 계산. 비우면 해제."""
    d = vdir(vid)
    cfg = read_json(d / "match.json")
    res = read_json(d / "result.json")
    if res is None or cfg is None:
        raise HTTPException(404, "아직 분석 결과가 없어요")
    m = cfg.setdefault("match", {})
    if body.A is None or body.B is None:
        m.pop("final", None)
    else:
        if body.A < 0 or body.B < 0 or body.A > 40 or body.B > 40:
            raise HTTPException(400, "점수가 이상해요")
        m["final"] = {"A": body.A, "B": body.B}
    write_json(d / "match.json", cfg)
    return _rescore(d, _unfreeze(res["events"]), cfg)


class JudgeReq(BaseModel):
    judge: str   # "algorithm" | "model" | "both"


@app.patch("/api/videos/{vid}/judge")
def patch_judge(vid: str, body: JudgeReq):
    """서브 팀 판단 방법: 알고리즘 / 모델(이미지로 학습한 서버 고르기) / 둘 다(같으면 강하게, 다르면 보류). 추적은 그대로 두고 점수만 다시."""
    if body.judge not in SM.JUDGES:
        raise HTTPException(400, "판단 방법이 이상해요")
    if body.judge != "algorithm" and SM.load() is None:
        raise HTTPException(400, "모델 파일이 없어요 (tools/pseudo_server.py --save-model)")
    d = vdir(vid)
    cfg = read_json(d / "match.json")
    res = read_json(d / "result.json")
    if res is None or cfg is None:
        raise HTTPException(404, "아직 분석 결과가 없어요")
    cfg.setdefault("match", {})["server_judge"] = body.judge
    write_json(d / "match.json", cfg)
    return _rescore(d, _unfreeze(res["events"]), cfg)


class StartReq(BaseModel):
    t: float | None = None   # 첫 서브(경기 시작) 시각, 초. None 이면 해제


@app.patch("/api/videos/{vid}/start")
def patch_start(vid: str, body: StartReq):
    """첫 서브 시각을 알면 넣는다. 그 전 장면(경기 전 준비)은 서브에서 빼고, 그 근처에 잡힌 서브가 없으면 첫 서브를 넣는다."""
    d = vdir(vid)
    cfg = read_json(d / "match.json")
    res = read_json(d / "result.json")
    if res is None or cfg is None:
        raise HTTPException(404, "아직 분석 결과가 없어요")
    m = cfg.setdefault("match", {})
    if body.t is None:
        m.pop("start_t", None)
    else:
        if body.t < 0:
            raise HTTPException(400, "시각이 이상해요")
        m["start_t"] = round(float(body.t), 2)
    write_json(d / "match.json", cfg)
    return _rescore(d, _unfreeze(res["events"]), cfg)


# ---------------------------------------------------------------- 직접 기록 (코트·선수 지정 없이 득점 시각만)
class ManualReq(BaseModel):
    setup: dict = Field(default_factory=dict)     # nameA nameB target(None=자유·제한 없음) games_to_win first scoreA scoreB game ours ours_row 대회…
    points: list[dict] = Field(default_factory=list)   # [{t: 누른 시각(초), team: 'A'|'B'}]
    confirmed: bool = False                       # 점수 규칙과 안 맞아도 이대로 저장한다고 확인함
    highlights: list[dict] = Field(default_factory=list)   # [{t0, t1}] 하이라이트 구간 (S 시작 · E 끝)


def manual_play(setup: dict, points: list) -> tuple[list, dict]:
    """득점 목록 → (득점마다 표시 상태, 요약). static/app.js 의 manualPlay 와 같은 규칙.
    득점을 누른 시각에 점수가 바뀌고, 서브는 득점한 팀으로 넘어간다. 게임이 끝나면 그 점수를 보여 주고 다음 득점부터 새 게임.
    경기가 끝난 뒤에도 득점을 누르면 점수는 계속 올리고 over_extra 로 센다 (저장할 때 알림)."""
    target = setup.get("target")
    target = int(target) if isinstance(target, (int, float)) and target > 0 else None
    rules = A.rules_for(target, setup) if target else None
    gtw = 1   # 늘 단판
    score = {"A": int(setup.get("scoreA") or 0), "B": int(setup.get("scoreB") or 0)}
    game, games, server, over, extra = int(setup.get("game") or 1), [], setup.get("first") or "A", False, 0
    out = []
    for p in sorted(points, key=lambda p: p["t"]):
        w = p["team"]
        score = dict(score); score[w] += 1; server = w
        shown = {"score": dict(score), "server": server, "game": game, "game_end": False}
        if over:
            extra += 1
        elif target and A.game_over(score["A"], score["B"], target, rules):
            games.append({**score, "winner": w}); shown["game_end"] = True
            if sum(g["winner"] == w for g in games) >= gtw:
                over = True
            else:
                game += 1; score = {"A": 0, "B": 0}
        out.append({**p, **shown})
    summ = {"score": out[-1]["score"] if out else score, "game": game, "games": games, "over": over, "over_extra": extra,
            "rallies": len(out), "target": target, "games_to_win": gtw}
    return out, summ


def _manual_result(d: Path, req: "ManualReq") -> dict:
    meta = read_json(d / "meta.json", {})
    fps = float(meta.get("fps") or 30.0)
    st = {"mode": "doubles", "ours": "A", "ours_row": "bottom", "scoreboard": True, **req.setup}
    st["nameA"] = (st.get("nameA") or "팀 A").strip()[:12]; st["nameB"] = (st.get("nameB") or "팀 B").strip()[:12]
    pts = [{"t": round(float(p["t"]), 2), "team": p["team"]} for p in req.points
           if p.get("team") in ("A", "B") and isinstance(p.get("t"), (int, float)) and p["t"] >= 0]
    play, summ = manual_play(st, pts)
    events = [{"id": f"m{i:04d}", "kind": "serve", "manual": True, "t": e["t"], "t_still": e["t"],
               "frame": int(round(e["t"] * fps)), "frame_still": int(round(e["t"] * fps)),
               "server": e["server"], "score": e["score"], "game": e["game"], "won": e["team"], "flags": []} for i, e in enumerate(play)]
    setup = {**st, "input": "manual", "target": summ["target"] or 0}
    res = {"events": events, "summary": summ, "setup": setup, "sides": {}, "fps": fps, "updated": time.time()}
    hls = sorted(({"t0": round(float(h["t0"]), 2), "t1": round(float(h["t1"]), 2)} for h in req.highlights
                  if isinstance(h.get("t0"), (int, float)) and isinstance(h.get("t1"), (int, float)) and h["t1"] - h["t0"] >= 0.3),
                 key=lambda h: h["t0"])
    write_json(d / "manual.json", {"setup": st, "points": pts, "highlights": hls, "confirmed": req.confirmed, "updated": time.time()})
    old = read_json(d / "result.json")
    if old and (old.get("setup") or {}).get("input") != "manual":   # AI 분석 결과는 따로 보관 (AI 로 돌아오면 되살림)
        write_json(d / "result_ai.json", old)
    write_json(d / "result.json", res)
    with open(d / "events.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "frame", "game", "point_team", "point_name", "score_A", "score_B"])
        for e in events:
            w.writerow([e["t"], e["frame"], e["game"], e["won"], st["name" + e["won"]], e["score"]["A"], e["score"]["B"]])
    return res


@app.get("/api/videos/{vid}/manual")
def get_manual(vid: str):
    return read_json(vdir(vid) / "manual.json") or {"setup": None, "points": [], "highlights": [], "confirmed": False}


class HighlightReq(BaseModel):
    segments: list[dict] = Field(default_factory=list)   # [{t0, t1}] AI 분석 결과 페이지에서 고른 구간. 비우면 직접 기록의 구간


@app.post("/api/videos/{vid}/highlight")
def make_highlight(vid: str, body: HighlightReq | None = None):
    """하이라이트 구간들을 점수판과 함께 잘라 이어 붙인 영상 (highlight.mp4).
    구간: 요청에 segments 가 있으면 그것(결과 페이지 자동 하이라이트), 없으면 직접 기록의 S·E 구간."""
    d = vdir(vid)
    m, res = read_json(d / "manual.json"), read_json(d / "result.json")
    if res:
        fill_frames(res.get("events") or [], res.get("fps"))
    segs = [{"t0": max(0.0, float(x["t0"])), "t1": float(x["t1"])} for x in (body.segments if body else [])
            if isinstance(x, dict) and "t0" in x and "t1" in x and float(x["t1"]) > float(x["t0"]) + 0.5]
    if segs:
        m = {"highlights": segs[:40]}
    if not m or not m.get("highlights"):
        raise HTTPException(400, "하이라이트 구간이 없어요. 점수 기록 화면에서 S(시작) · E(끝)로 골라 주세요")
    if res is None:
        raise HTTPException(404, "아직 기록이 없어요")
    meta = read_json(d / "meta.json", {})
    running = meta.get("jobs", {}).get("highlight")
    if running in JOBS and JOBS[running].state in {"queued", "running"}:
        return JOBS[running].to_dict()
    job = Job("highlight", vid, ["하이라이트 영상 만들기"])

    def fn(job: Job):
        job.stage(0, 0.0, "준비 중")
        tmp = d / "highlight.mp4.tmp.mp4"
        render_highlight(str(source_path(d)), str(tmp), m["highlights"], res["events"], res["setup"],
                         lambda p, msg: job.stage(0, p, msg), stop=job.stop)
        tmp.replace(d / "highlight.mp4")
        job.finish_stage(0, f"{len(m['highlights'])}개 구간")

    return submit(job, fn, CPU_POOL).to_dict()


@app.put("/api/videos/{vid}/manual")
def put_manual(vid: str, req: ManualReq):
    """직접 기록 저장 → manual.json + 점수 영상용 result.json (득점 시각마다 점수가 바뀐다)."""
    d = vdir(vid)
    res = _manual_result(d, req)
    meta = read_json(d / "meta.json", {})
    meta["mode"] = "manual"
    write_json(d / "meta.json", meta)
    return {"summary": res["summary"], "updated": res["updated"]}



@app.post("/api/videos/{vid}/rescore")
def rescore(vid: str):
    """설정(시작 점수, 첫 서브 등)을 바꾼 뒤 추적은 그대로 두고 점수만 다시 계산."""
    d = vdir(vid)
    cfg = read_json(d / "match.json")
    res = read_json(d / "result.json")
    if res is None or cfg is None:
        raise HTTPException(404, "아직 분석 결과가 없어요")
    return _rescore(d, _unfreeze(res["events"]), cfg)


@app.get("/api/videos/{vid}/tracks")
def tracks(vid: str, start: int = 0, end: int | None = None):
    """결과 화면용 선수 위치/관절 (프레임 범위)."""
    d = vdir(vid)
    p = d / "tracks.npz"
    if not p.exists():
        raise HTTPException(404, "추적 결과가 없어요")
    tr = A.load_tracks(p)
    fr = tr["frames"]
    i0 = int(np.searchsorted(fr, start)); i1 = int(np.searchsorted(fr, end if end is not None else fr[-1] + 1))
    i1 = min(i1, i0 + 2000)
    out = {"slots": tr["slots"].tolist(), "frames": fr[i0:i1].tolist(),
           "box": np.round(np.nan_to_num(tr["box"][i0:i1], nan=-1), 1).tolist(),
           "kps": np.round(tr["kps"][i0:i1], 1).tolist()}
    return JSONResponse(out)


class BoardReq(BaseModel):
    ours: str | None = None         # "A" / "B"
    ours_row: str | None = None     # "top" / "bottom"
    scoreboard_scale: float | None = None  # 점수판 배율 (0.6~1.6)
    tournament: str | None = None   # 대회명 (오른쪽 위 · 파일 이름)
    event: str | None = None        # 종목: 남복 · 여복 · 혼복 · 남단 · 여단
    division: str | None = None     # 급수/조 (예: D조)
    colorA: str | None = None       # 팀 색 #rrggbb
    colorB: str | None = None


@app.patch("/api/videos/{vid}/board")
def patch_board(vid: str, body: BoardReq):
    """스코어보드 표시(우리 팀, 우리 팀 줄 위/아래)만 바꾼다. 점수는 그대로."""
    d = vdir(vid)
    upd = {k: v for k, v in (("ours", body.ours), ("ours_row", body.ours_row)) if v is not None}
    if body.scoreboard_scale is not None:
        if not 0.6 <= body.scoreboard_scale <= 1.6:
            raise HTTPException(400, "스코어보드 크기는 60~160% 사이로 설정해 주세요")
        upd["scoreboard_scale"] = round(body.scoreboard_scale, 2)
    for k in ("tournament", "event", "division"):
        v = getattr(body, k)
        if v is not None:
            upd[k] = str(v).strip()[:40]
    for k in ("colorA", "colorB"):
        v = getattr(body, k)
        if v is not None:
            if not re.fullmatch(r"#[0-9a-fA-F]{6}", v):
                raise HTTPException(400, "잘못된 색이에요")
            upd[k] = v.lower()
    if upd.get("ours", "A") not in ("A", "B") or upd.get("ours_row", "top") not in ("top", "bottom"):
        raise HTTPException(400, "잘못된 값이에요")
    res, cfg = read_json(d / "result.json"), read_json(d / "match.json")
    saved = time.time()
    if res is not None:
        res["setup"].update(upd)
        res["updated"] = saved
        write_json(d / "result.json", res)
    if cfg is not None:
        cfg.setdefault("match", {}).update(upd)
        cfg["saved"] = saved
        write_json(d / "match.json", cfg)
    return res["setup"] if res else upd


PUBLIC_LEAD_S = 5.0   # 공개용 영상은 첫 서브 몇 초 전부터


class RenderReq(BaseModel):
    mask: bool = False              # 공개용: 머리(head) 모자이크
    exclude: list[int] = Field(default_factory=list)   # 마스킹하지 않을 선수 번호
    scoreboard: bool = True


@app.get("/api/videos/{vid}/players")
def players(vid: str):
    """선수 번호 목록 (복식: 1·2 팀 A, 3·4 팀 B)."""
    from .privacy import players_of
    d = vdir(vid)
    cfg = read_json(d / "match.json")
    if cfg is None:
        raise HTTPException(404, "아직 설정이 없어요")
    return [{k: p[k] for k in ("no", "team", "name", "player")} | {"has_thumb": p["bbox"] is not None} for p in players_of(cfg)]


@app.get("/api/videos/{vid}/players/{no}/thumb")
def player_thumb(vid: str, no: int):
    from .privacy import players_of
    d = vdir(vid)
    cfg = read_json(d / "match.json")
    p = next((p for p in players_of(cfg or {"teams": {}}) if p["no"] == no), None) if cfg else None
    if p is None or p["bbox"] is None:
        raise HTTPException(404, "선수를 찾을 수 없어요")
    img = read_frame(d, cfg["ref_frame"])
    x1, y1, x2, y2 = p["bbox"]
    w, h = x2 - x1, y2 - y1
    x1, y1 = max(0, int(x1 - w * .15)), max(0, int(y1 - h * .08))
    x2, y2 = min(img.shape[1], int(x2 + w * .15)), min(img.shape[0], int(y1 + h * .62))  # 상반신 위주
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        raise HTTPException(404, "선수 영역이 비어 있어요")
    s = 160 / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return Response(jpeg(crop, q=90), media_type="image/jpeg", headers={"Cache-Control": "max-age=600"})


@app.post("/api/videos/{vid}/render")
def render(vid: str, req: RenderReq | None = None):
    """점수 합성 영상(overlay.mp4) 또는 공개용 마스킹 영상(public.mp4) 만들기."""
    req = req or RenderReq()
    d = vdir(vid)
    res = read_json(d / "result.json")
    cfg = read_json(d / "match.json")
    manual = (res or {}).get("setup", {}).get("input") == "manual"
    if res is None or (cfg is None and not manual):
        raise HTTPException(404, "아직 분석 결과가 없어요")
    kind = "public" if req.mask else "render"
    name = "public.mp4" if req.mask else "overlay.mp4"
    meta = read_json(d / "meta.json", {})
    fill_frames(res["events"], res.get("fps") or meta.get("fps"))
    running = meta.get("jobs", {}).get(kind)
    if running in JOBS and JOBS[running].state in {"queued", "running"}:
        return JOBS[running].to_dict()
    job = Job(kind, vid, ["공개용 영상 만들기 (얼굴 모자이크)" if req.mask else "스코어보드 영상 만들기"])

    def fn(job: Job):
        job.stage(0, 0.0, "준비 중")
        masker = None
        if req.mask:
            from .privacy import HeadMasker
            det, _ = models()
            tp = d / "tracks.npz"
            tracks = A.load_tracks(tp) if tp.exists() and cfg else None
            mres = _manual_sides(res, cfg) if manual and cfg else res
            masker = HeadMasker(det, cfg if tracks is not None else None, mres, tracks, req.exclude if tracks is not None else [],
                                meta.get("fps") or 30.0)
        tmp = d / f"{name}.tmp.mp4"
        start_f = 0
        if req.mask:   # 공개용: 첫 서브 PUBLIC_LEAD_S 초 전부터 저장 (경기 전 준비 장면은 뺀다)
            fps = float(res.get("fps") or meta.get("fps") or 30.0)
            ts = [float(e["t"]) for e in res["events"] if not e.get("removed") and e.get("server") is not None and e.get("t") is not None]
            if ts:
                start_f = int(max(0.0, min(ts) - PUBLIC_LEAD_S) * fps)
        render_overlay(str(source_path(d)), str(tmp), res["events"], res["setup"],
                       lambda p, m: job.stage(0, p, m), stop=job.stop, masker=masker, scoreboard_on=req.scoreboard,
                       start_frame=start_f)
        tmp.replace(d / name)
        if masker is not None:
            m2 = read_json(d / "meta.json", {})
            m2["public"] = {"exclude": req.exclude, "scoreboard": req.scoreboard, "masked_heads": masker.count, "start_t": round(start_f / fps, 2) if start_f else 0,
                            "updated": time.time()}
            write_json(d / "meta.json", m2)
        job.finish_stage(0, f"머리 {masker.count:,}개 가림" if masker else "")

    return submit(job, fn, GPU_POOL if req.mask else CPU_POOL).to_dict()


def _manual_sides(res: dict, cfg: dict) -> dict:
    """직접 기록 결과에 코트 위치(sides)를 붙인다: 설정 때 위치에서 시작해, 한 팀이 교대 점수(21점 → 11, 25점 → 13)에
    처음 닿은 득점 뒤로 두 팀이 자리를 바꾼다. 공개용 영상에서 얼굴을 보일 선수를 추적 슬롯으로 찾는 데 쓴다 (팀 글자는 설정 기준)."""
    base = {"A": cfg["teams"]["1"]["side"], "B": cfg["teams"]["2"]["side"]}
    st = res.get("setup") or {}
    tgt = st.get("target") or 0
    sw_at = A.rules_for(tgt, st).get("switch_at") if tgt else None
    evs, swapped = [], False
    for e in res.get("events", []):
        e = dict(e)
        e["sides"] = {"A": base["B"], "B": base["A"]} if swapped else dict(base)
        if sw_at and not swapped and max(e["score"].values()) >= sw_at:
            swapped = True   # 이 득점(랠리 끝) 뒤로 자리 바꿈 → 다음 득점부터
        evs.append(e)
    if swapped:   # 바꾼 때를 그 득점 시각으로: 득점마다 '그 시각부터의 위치' 이므로 한 칸 당긴다
        for i in range(len(evs) - 1):
            evs[i]["sides"] = evs[i + 1]["sides"]
    return {**res, "events": evs}


@app.post("/api/videos/{vid}/track")
def track_only(vid: str):
    """선수 추적만 (점수 계산 안 함). 직접 기록 영상에서 공개용 영상에 얼굴을 보일 선수를 따라가는 데 쓴다."""
    d = vdir(vid)
    cfg = read_json(d / "match.json")
    if cfg is None:
        raise HTTPException(400, "먼저 코트와 선수를 지정해 주세요")
    meta = read_json(d / "meta.json", {})
    running = meta.get("jobs", {}).get("track")
    if running in JOBS and JOBS[running].state in {"queued", "running"}:
        return JOBS[running].to_dict()
    job = Job("track", vid, ["선수 추적"])

    def fn(job: Job):
        job.stage(0, 0.0, "Detector · Pose 불러오는 중")
        ms = models()
        t0 = time.time()

        def prog(p, msg):
            el = time.time() - t0
            eta = el / max(p, 1e-3) * (1 - p)
            job.stage(0, p, f"{msg} · 남은 시간 약 {int(eta // 60)}분 {int(eta % 60)}초")
        from . import camera as CAM
        cam = CAM.load_or_solve(str(source_path(d)), cfg, d / "camera.json", lambda p, m: prog(0.02 * p, m))
        tr = A.track(str(source_path(d)), cfg, ms, prog, stop=job.stop, cam=cam)
        A.save_tracks(tr, d / "tracks.npz")
        A.write_players_csv(tr, d / "players.csv")
        job.finish_stage(0, f"{len(tr['frames']):,}개 프레임")

    return submit(job, fn).to_dict()


@app.get("/api/videos/{vid}/download/{name}")
def download(vid: str, name: str):
    d = vdir(vid)
    allowed = {"result.json": "application/json", "events.csv": "text/csv", "players.csv": "text/csv",
               "match.json": "application/json", "overlay.mp4": "video/mp4", "public.mp4": "video/mp4", "highlight.mp4": "video/mp4"}
    if name not in allowed or not (d / name).exists():
        raise HTTPException(404, "파일이 없어요")
    meta = read_json(d / "meta.json", {})
    base = save_name(meta, vid, (read_json(d / "result.json", {}) or {}).get("setup") or (read_json(d / "match.json", {}) or {}).get("match") or {})
    fn = f"{base}.mp4" if name == "overlay.mp4" else f"{base}_공개용.mp4" if name == "public.mp4" else f"{base}_하이라이트.mp4" if name == "highlight.mp4" else f"{base}_{name}"
    return FileResponse(d / name, media_type=allowed[name], filename=fn)


def save_name(meta: dict, vid: str, setup: dict) -> str:
    """받을 파일 이름: 날짜_대회명_종목_영상이름 (예: 20261108_한국건강관리협회_혼복_match1).
    날짜는 영상 이름 앞 8자리 숫자, 없으면 올린 날."""
    stem = Path(meta.get("name") or vid).stem
    m = re.match(r"^(\d{8})[_\-\s]*(.*)$", stem)
    date, rest = (m.group(1), m.group(2)) if m else (time.strftime("%Y%m%d", time.localtime(meta.get("created") or time.time())), stem)
    parts = [date, str(setup.get("tournament") or "").strip(), str(setup.get("event") or "").strip(), rest.strip()]
    clean = [re.sub(r'[\\/:*?"<>|\s]+', "", x) for x in parts]
    return "_".join(x for x in clean if x) or vid


# ---------------------------------------------------------------- 실험 페이지 (/lab)
from .lab import router as lab_router  # noqa: E402  (main의 함수들을 쓰므로 마지막에 불러온다)

app.include_router(lab_router)
from .imglabel import router as img_router  # noqa: E402  (/label: 비디오·이미지 서브 라벨)
app.include_router(img_router)
app.include_router(AUTH.router)
