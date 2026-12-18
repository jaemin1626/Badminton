from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request as URLRequest, urlopen

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
STATIC = ROOT / "app" / "static"
DB_PATH = DATA / "accounts.sqlite3"
SESSION_COOKIE = "smash_session"
SESSION_DAYS = 30


def _load_local_env():
    path = DATA / "auth.env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key.startswith(("SMASH_SCORE_", "GOOGLE_")):
            os.environ.setdefault(key, value)


_load_local_env()
router = APIRouter()


@contextmanager
def db():
    DATA.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA busy_timeout=10000")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db():
    with db() as con:
        con.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                provider TEXT NOT NULL,
                provider_sub TEXT NOT NULL,
                email TEXT,
                email_verified INTEGER NOT NULL DEFAULT 0,
                display_name TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending','active','rejected','suspended')),
                role TEXT NOT NULL CHECK(role IN ('member','admin')),
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                UNIQUE(provider, provider_sub)
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at REAL NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS sessions_user_id ON sessions(user_id);
            CREATE TABLE IF NOT EXISTS video_owners (
                video_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at REAL NOT NULL
            );
        """)


init_db()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _user_dict(row):
    if row is None:
        return None
    return {k: row[k] for k in ("id", "provider", "email", "display_name", "status", "role", "created_at")}


_PURGE_EVERY = 600   # s, 만료 세션 정리 간격 (영상 Range 요청마다 DB에 쓰지 않도록)
_last_purge = 0.0


def user_from_cookie(token: str | None):
    global _last_purge
    if not token:
        return None
    now = time.time()
    with db() as con:
        if now - _last_purge > _PURGE_EVERY:
            _last_purge = now
            con.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        row = con.execute(
            """SELECT u.id, u.provider, u.email, u.display_name, u.status, u.role, u.created_at
               FROM sessions s JOIN users u ON u.id=s.user_id
               WHERE s.token_hash=? AND s.expires_at>?""",
            (_hash_token(token), now),
        ).fetchone()
    return _user_dict(row)


def _cookie_secure(request: Request) -> bool:
    public_url = os.environ.get("SMASH_SCORE_PUBLIC_URL", "").strip()
    if public_url:
        return public_url.lower().startswith("https://")
    return request.url.hostname not in {"localhost", "127.0.0.1", "::1"}


def _base_url(request: Request) -> str:
    configured = os.environ.get("SMASH_SCORE_PUBLIC_URL", "").strip().rstrip("/")
    if configured:
        parsed = urlsplit(configured)
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if (parsed.scheme != "https" and not local) or parsed.username or parsed.password or parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
            raise HTTPException(503, "공개 주소는 HTTPS 원본 주소만 설정할 수 있어요")
        return f"{parsed.scheme}://{parsed.netloc}"
    base = str(request.base_url).rstrip("/")
    if request.url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise HTTPException(503, "외부 로그인에는 SMASH_SCORE_PUBLIC_URL HTTPS 주소 설정이 필요해요")
    return base


def providers():
    return {
        "google": bool(os.environ.get("GOOGLE_CLIENT_ID") and os.environ.get("GOOGLE_CLIENT_SECRET")),
        "admin_ready": bool(os.environ.get("SMASH_SCORE_ADMIN_EMAIL")),
    }


def _oauth_config(provider: str):
    if provider == "google":
        client_id = os.environ.get("GOOGLE_CLIENT_ID")
        client_secret = os.environ.get("GOOGLE_CLIENT_SECRET")
        if client_id and client_secret:
            return client_id, client_secret
    raise HTTPException(503, "이 로그인 서비스가 아직 설정되지 않았어요")


def _json_request(url: str, data: dict | None = None, headers: dict | None = None):
    payload = urlencode(data).encode("utf-8") if data is not None else None
    request = URLRequest(url, data=payload, headers=headers or {})
    if payload is not None:
        request.add_header("Content-Type", "application/x-www-form-urlencoded")
    try:
        with urlopen(request, timeout=15) as response:
            return json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise ValueError("로그인 제공자와 통신하지 못했어요") from exc


def _google_identity(code: str, redirect_uri: str):
    client_id, client_secret = _oauth_config("google")
    token = _json_request("https://oauth2.googleapis.com/token", {
        "code": code,
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
    })
    id_token = token.get("id_token")
    if not id_token:
        raise ValueError("Google에서 로그인 정보를 받지 못했어요")
    claims = _json_request("https://oauth2.googleapis.com/tokeninfo?" + urlencode({"id_token": id_token}))
    try:
        exp = int(claims.get("exp", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError("Google 로그인 정보가 올바르지 않아요") from exc
    if (claims.get("aud") != client_id or claims.get("iss") not in {"accounts.google.com", "https://accounts.google.com"}
            or exp <= time.time() or claims.get("email_verified") not in (True, "true")):
        raise ValueError("Google 계정 확인에 실패했어요")
    subject, email = claims.get("sub"), claims.get("email")
    if not subject or not email:
        raise ValueError("Google 계정에서 사용자 정보를 확인하지 못했어요")
    return {"provider": "google", "sub": str(subject), "email": email.strip().lower(),
            "email_verified": True, "name": claims.get("name") or email}


def _upsert_user(identity: dict):
    now = time.time()
    email = identity.get("email")
    admin_email = os.environ.get("SMASH_SCORE_ADMIN_EMAIL", "").strip().lower()
    is_bootstrap_admin = bool(admin_email and identity.get("email_verified") and email == admin_email)
    with db() as con:
        row = con.execute(
            "SELECT id, status, role FROM users WHERE provider=? AND provider_sub=?",
            (identity["provider"], identity["sub"]),
        ).fetchone()
        if row:
            role = "admin" if is_bootstrap_admin else row["role"]
            status = "active" if is_bootstrap_admin else row["status"]
            con.execute(
                """UPDATE users SET email=?, email_verified=?, display_name=?, role=?, status=?, updated_at=?
                   WHERE id=?""",
                (email, int(identity["email_verified"]), str(identity["name"])[:80], role, status, now, row["id"]),
            )
            user_id = row["id"]
        else:
            role = "admin" if is_bootstrap_admin else "member"
            status = "active" if is_bootstrap_admin else "pending"
            cur = con.execute(
                """INSERT INTO users(provider, provider_sub, email, email_verified, display_name, status, role, created_at, updated_at)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (identity["provider"], identity["sub"], email, int(identity["email_verified"]),
                 str(identity["name"])[:80], status, role, now, now),
            )
            user_id = cur.lastrowid
        if role == "admin":
            # 기존 PC 영상은 첫 관리자의 소유로 연결한다.
            for item in DATA.joinpath("videos").iterdir() if DATA.joinpath("videos").is_dir() else ():
                if item.is_dir():
                    con.execute(
                        "INSERT OR IGNORE INTO video_owners(video_id, user_id, created_at) VALUES(?,?,?)",
                        (item.name, user_id, now),
                    )
        return user_id


def assign_video(video_id: str, user_id: int):
    with db() as con:
        con.execute(
            "INSERT INTO video_owners(video_id, user_id, created_at) VALUES(?,?,?) "
            "ON CONFLICT(video_id) DO UPDATE SET user_id=excluded.user_id",
            (video_id, user_id, time.time()),
        )


def unassign_video(video_id: str):
    with db() as con:
        con.execute("DELETE FROM video_owners WHERE video_id=?", (video_id,))


def videos_of(user_id: int) -> list[str]:
    with db() as con:
        rows = con.execute("SELECT video_id FROM video_owners WHERE user_id=?", (user_id,)).fetchall()
    return [r["video_id"] for r in rows]


def video_owner(video_id: str):
    with db() as con:
        row = con.execute("SELECT user_id FROM video_owners WHERE video_id=?", (video_id,)).fetchone()
    return row["user_id"] if row else None


def create_session(user_id: int):
    token = secrets.token_urlsafe(40)
    now = time.time()
    with db() as con:
        con.execute("INSERT INTO sessions(token_hash, user_id, expires_at, created_at) VALUES(?,?,?,?)",
                    (_hash_token(token), user_id, now + SESSION_DAYS * 86400, now))
    return token


def clear_session(token: str | None):
    if token:
        with db() as con:
            con.execute("DELETE FROM sessions WHERE token_hash=?", (_hash_token(token),))


def same_origin(request: Request):
    origin = request.headers.get("origin")
    host = request.headers.get("host")
    if not origin or not host:
        return False
    try:
        origin_url = urlsplit(origin)
        request_host = urlsplit("//" + host)
        if (origin_url.scheme not in {"http", "https"} or origin_url.path or origin_url.query or origin_url.fragment
                or origin_url.username or origin_url.password or not origin_url.hostname or not request_host.hostname):
            return False
        origin_port = origin_url.port or (443 if origin_url.scheme == "https" else 80)
        request_port = request_host.port or (443 if origin_url.scheme == "https" else 80)
    except ValueError:
        return False
    return origin_url.hostname.lower() == request_host.hostname.lower() and origin_port == request_port


def _authorize_origin(request: Request):
    if not same_origin(request):
        raise HTTPException(403, "요청 출처를 확인할 수 없어요")


def _json_safe_error(code: str):
    return RedirectResponse(f"/login?error={code}", status_code=303)


@router.get("/login", include_in_schema=False)
def login_page():
    return FileResponse(STATIC / "login.html")


@router.get("/admin", include_in_schema=False)
def admin_page():
    return FileResponse(STATIC / "admin.html")


@router.get("/api/auth/providers")
def auth_providers():
    return providers()


@router.get("/api/auth/me")
def auth_me(request: Request):
    user = user_from_cookie(request.cookies.get(SESSION_COOKIE))
    return {"authenticated": bool(user), "user": user}


@router.get("/auth/login/{provider}", include_in_schema=False)
def oauth_login(provider: str, request: Request):
    if provider != "google":
        raise HTTPException(404, "지원하지 않는 로그인 서비스예요")
    try:
        client_id, _ = _oauth_config(provider)
        base = _base_url(request)
    except HTTPException as exc:
        return _json_safe_error("setup" if exc.status_code == 503 else "provider")
    state = secrets.token_urlsafe(32)
    redirect_uri = f"{base}/auth/callback/{provider}"
    query = urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "prompt": "select_account",
    })
    location = "https://accounts.google.com/o/oauth2/v2/auth?" + query
    response = RedirectResponse(location, status_code=302)
    response.set_cookie(
        f"oauth_state_{provider}", state, max_age=600, httponly=True,
        secure=_cookie_secure(request), samesite="lax", path=f"/auth/callback/{provider}",
    )
    return response


@router.get("/auth/callback/{provider}", include_in_schema=False)
def oauth_callback(provider: str, request: Request, code: str | None = None,
                   state: str | None = None, error: str | None = None):
    if provider != "google":
        raise HTTPException(404, "지원하지 않는 로그인 서비스예요")
    state_cookie = f"oauth_state_{provider}"
    cookie_state = request.cookies.get(state_cookie)
    if error or not code or not state or not cookie_state or not secrets.compare_digest(state, cookie_state):
        response = _json_safe_error("cancelled" if error == "access_denied" else "state")
        response.delete_cookie(state_cookie, path=f"/auth/callback/{provider}")
        return response
    try:
        base = _base_url(request)
        redirect_uri = f"{base}/auth/callback/{provider}"
        identity = _google_identity(code, redirect_uri)
        if not identity["sub"]:
            raise ValueError("로그인 계정을 확인하지 못했어요")
        if not os.environ.get("SMASH_SCORE_ADMIN_EMAIL", "").strip():
            response = _json_safe_error("admin_setup")
            response.delete_cookie(state_cookie, path=f"/auth/callback/{provider}")
            return response
        user_id = _upsert_user(identity)
        token = create_session(user_id)
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(
            SESSION_COOKIE, token, max_age=SESSION_DAYS * 86400, httponly=True,
            secure=_cookie_secure(request), samesite="lax", path="/",
        )
    except (HTTPException, ValueError, OSError) as exc:
        if isinstance(exc, HTTPException):
            code = "setup" if exc.status_code == 503 else "callback"
        else:
            code = "callback"
        response = _json_safe_error(code)
    response.delete_cookie(state_cookie, path=f"/auth/callback/{provider}")
    return response


@router.post("/auth/logout")
def logout(request: Request):
    _authorize_origin(request)
    clear_session(request.cookies.get(SESSION_COOKIE))
    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie(SESSION_COOKIE, path="/", secure=_cookie_secure(request), httponly=True, samesite="lax")
    return response


class UserDecision(BaseModel):
    status: str


@router.get("/api/auth/admin/users")
def admin_users():
    with db() as con:
        rows = con.execute(
            """SELECT id, provider, email, display_name, status, role, created_at
               FROM users ORDER BY CASE status WHEN 'pending' THEN 0 ELSE 1 END, created_at DESC"""
        ).fetchall()
    return [_user_dict(row) for row in rows]


@router.post("/api/auth/admin/users/{user_id}")
def admin_decide_user(user_id: int, body: UserDecision, request: Request):
    _authorize_origin(request)
    if body.status not in {"active", "rejected", "suspended"}:
        raise HTTPException(400, "계정 상태가 올바르지 않아요")
    actor = request.state.user
    if user_id == actor["id"] and body.status != "active":
        raise HTTPException(400, "현재 로그인한 관리자 계정은 변경할 수 없어요")
    with db() as con:
        cur = con.execute("UPDATE users SET status=?, updated_at=? WHERE id=? AND role!='admin'",
                          (body.status, time.time(), user_id))
        if cur.rowcount == 0:
            raise HTTPException(404, "변경할 회원을 찾을 수 없어요")
        if body.status in {"rejected", "suspended"}:
            con.execute("DELETE FROM sessions WHERE user_id=?", (user_id,))
    return {"ok": True, "status": body.status}
