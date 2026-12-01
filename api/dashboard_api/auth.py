"""Local user, session, and role management for the dashboard."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
from datetime import datetime, timedelta, timezone

import psycopg
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field


router = APIRouter(prefix="/api/v1/auth", tags=["authentication"])
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,64}$")
VALID_ROLES = {"admin", "technician", "viewer"}
ALL_TABS = ["health", "diagnosis", "quality", "kpis", "maintenance", "energy", "alerts", "data", "admin"]
SESSION_HOURS = int(os.getenv("PDM_SESSION_HOURS", "12"))


def _connect():
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL is not configured")
    return psycopg.connect(database_url, connect_timeout=5)


def _hash_password(password: str, salt: bytes | None = None) -> tuple[str, str]:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return base64.b64encode(salt).decode(), base64.b64encode(digest).decode()


def _verify_password(password: str, salt_text: str, digest_text: str) -> bool:
    _, candidate = _hash_password(password, base64.b64decode(salt_text))
    return hmac.compare_digest(candidate, digest_text)


def ensure_auth_schema() -> None:
    schema = """
    CREATE TABLE IF NOT EXISTS pdm_users (
      id BIGSERIAL PRIMARY KEY,
      username TEXT NOT NULL UNIQUE,
      password_salt TEXT NOT NULL,
      password_hash TEXT NOT NULL,
      role TEXT NOT NULL CHECK (role IN ('admin','technician','viewer')),
      allowed_tabs JSONB NOT NULL DEFAULT '[]'::jsonb,
      allowed_machines JSONB NOT NULL DEFAULT '[]'::jsonb,
      active BOOLEAN NOT NULL DEFAULT TRUE,
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
      updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    CREATE TABLE IF NOT EXISTS pdm_user_sessions (
      token_hash TEXT PRIMARY KEY,
      user_id BIGINT NOT NULL REFERENCES pdm_users(id) ON DELETE CASCADE,
      expires_at TIMESTAMPTZ NOT NULL,
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    CREATE INDEX IF NOT EXISTS idx_pdm_user_sessions_expiry ON pdm_user_sessions(expires_at);
    """
    with _connect() as connection:
        connection.execute(schema)
        for username, password, role, tabs in (
            (os.getenv("PDM_ADMIN_USERNAME", "admin"), os.getenv("PDM_ADMIN_PASSWORD"), "admin", ALL_TABS),
            (os.getenv("PDM_TEST_USERNAME", "test"), os.getenv("PDM_TEST_PASSWORD"), "viewer", [tab for tab in ALL_TABS if tab != "admin"]),
        ):
            if not password:
                continue
            exists = connection.execute("SELECT 1 FROM pdm_users WHERE lower(username)=lower(%s)", (username,)).fetchone()
            if not exists:
                salt, digest = _hash_password(password)
                connection.execute(
                    "INSERT INTO pdm_users(username,password_salt,password_hash,role,allowed_tabs,allowed_machines) VALUES(%s,%s,%s,%s,%s::jsonb,%s::jsonb)",
                    (username, salt, digest, role, __import__("json").dumps(tabs), '["arburg_01","frais_01"]'),
                )


def session_user(token: str | None) -> dict | None:
    if not token:
        return None
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with _connect() as connection:
        row = connection.execute(
            """SELECT u.id,u.username,u.role,u.allowed_tabs,u.allowed_machines,u.active
               FROM pdm_user_sessions s JOIN pdm_users u ON u.id=s.user_id
               WHERE s.token_hash=%s AND s.expires_at>NOW()""",
            (token_hash,),
        ).fetchone()
    if not row or not row[5]:
        return None
    return {"id": row[0], "username": row[1], "role": row[2], "allowed_tabs": row[3], "allowed_machines": row[4]}


def require_admin(request: Request) -> dict:
    user = getattr(request.state, "user", None)
    if not user or user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required.")
    return user


class LoginRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=8, max_length=256)


class UserRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str | None = Field(default=None, min_length=8, max_length=256)
    role: str = "viewer"
    allowed_tabs: list[str] = []
    allowed_machines: list[str] = []
    active: bool = True


@router.post("/login")
def login(payload: LoginRequest, response: Response):
    with _connect() as connection:
        row = connection.execute(
            "SELECT id,username,password_salt,password_hash,role,allowed_tabs,allowed_machines,active FROM pdm_users WHERE lower(username)=lower(%s)",
            (payload.username,),
        ).fetchone()
        if not row or not row[7] or not _verify_password(payload.password, row[2], row[3]):
            raise HTTPException(status_code=401, detail="Benutzername oder Passwort ist falsch.")
        token = secrets.token_urlsafe(48)
        connection.execute("DELETE FROM pdm_user_sessions WHERE expires_at<=NOW()")
        connection.execute(
            "INSERT INTO pdm_user_sessions(token_hash,user_id,expires_at) VALUES(%s,%s,%s)",
            (hashlib.sha256(token.encode()).hexdigest(), row[0], datetime.now(timezone.utc) + timedelta(hours=SESSION_HOURS)),
        )
    response.set_cookie("pdm_session", token, httponly=True, secure=os.getenv("PDM_COOKIE_SECURE", "false").lower() == "true", samesite="strict", max_age=SESSION_HOURS * 3600, path="/")
    return {"user": {"id": row[0], "username": row[1], "role": row[4], "allowed_tabs": row[5], "allowed_machines": row[6]}}


@router.post("/logout")
def logout(request: Request, response: Response):
    token = request.cookies.get("pdm_session")
    if token:
        with _connect() as connection:
            connection.execute("DELETE FROM pdm_user_sessions WHERE token_hash=%s", (hashlib.sha256(token.encode()).hexdigest(),))
    response.delete_cookie("pdm_session", path="/")
    return {"logged_out": True}


@router.get("/me")
def me(request: Request):
    return {"user": request.state.user}


@router.get("/users")
def list_users(request: Request):
    require_admin(request)
    with _connect() as connection:
        rows = connection.execute("SELECT id,username,role,allowed_tabs,allowed_machines,active,created_at,updated_at FROM pdm_users ORDER BY username").fetchall()
    return {"users": [{"id": r[0], "username": r[1], "role": r[2], "allowed_tabs": r[3], "allowed_machines": r[4], "active": r[5], "created_at": r[6], "updated_at": r[7]} for r in rows]}


def _validate_user_payload(payload: UserRequest, creating: bool) -> None:
    if not USERNAME_PATTERN.fullmatch(payload.username):
        raise HTTPException(status_code=422, detail="Invalid username.")
    if payload.role not in VALID_ROLES:
        raise HTTPException(status_code=422, detail="Invalid role.")
    if creating and not payload.password:
        raise HTTPException(status_code=422, detail="Password is required.")
    if any(tab not in ALL_TABS for tab in payload.allowed_tabs):
        raise HTTPException(status_code=422, detail="Invalid dashboard tab.")


@router.post("/users")
def create_user(payload: UserRequest, request: Request):
    require_admin(request)
    _validate_user_payload(payload, True)
    salt, digest = _hash_password(payload.password or "")
    try:
        with _connect() as connection:
            row = connection.execute(
                "INSERT INTO pdm_users(username,password_salt,password_hash,role,allowed_tabs,allowed_machines,active) VALUES(%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s) RETURNING id",
                (payload.username, salt, digest, payload.role, __import__("json").dumps(payload.allowed_tabs), __import__("json").dumps(payload.allowed_machines), payload.active),
            ).fetchone()
    except psycopg.errors.UniqueViolation as error:
        raise HTTPException(status_code=409, detail="Username already exists.") from error
    return {"id": row[0], "created": True}


@router.put("/users/{user_id}")
def update_user(user_id: int, payload: UserRequest, request: Request):
    admin = require_admin(request)
    _validate_user_payload(payload, False)
    if user_id == admin["id"] and (not payload.active or payload.role != "admin"):
        raise HTTPException(status_code=422, detail="You cannot remove your own administrator access.")
    with _connect() as connection:
        if payload.password:
            salt, digest = _hash_password(payload.password)
            result = connection.execute("UPDATE pdm_users SET username=%s,password_salt=%s,password_hash=%s,role=%s,allowed_tabs=%s::jsonb,allowed_machines=%s::jsonb,active=%s,updated_at=NOW() WHERE id=%s", (payload.username, salt, digest, payload.role, __import__("json").dumps(payload.allowed_tabs), __import__("json").dumps(payload.allowed_machines), payload.active, user_id))
        else:
            result = connection.execute("UPDATE pdm_users SET username=%s,role=%s,allowed_tabs=%s::jsonb,allowed_machines=%s::jsonb,active=%s,updated_at=NOW() WHERE id=%s", (payload.username, payload.role, __import__("json").dumps(payload.allowed_tabs), __import__("json").dumps(payload.allowed_machines), payload.active, user_id))
        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail="User not found.")
        if not payload.active:
            connection.execute("DELETE FROM pdm_user_sessions WHERE user_id=%s", (user_id,))
    return {"updated": True}


@router.delete("/users/{user_id}")
def delete_user(user_id: int, request: Request):
    admin = require_admin(request)
    if user_id == admin["id"]:
        raise HTTPException(status_code=422, detail="You cannot delete your own account.")
    with _connect() as connection:
        result = connection.execute("DELETE FROM pdm_users WHERE id=%s", (user_id,))
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail="User not found.")
    return {"deleted": True}
