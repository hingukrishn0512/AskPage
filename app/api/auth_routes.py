"""Authentication & Account Management endpoints: register, login, profile, password, export, delete."""

from __future__ import annotations

import base64
import binascii
import re
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.google import verify_google_id_token
from app.auth.rate_limit import enforce_rate_limit
from app.auth.rate_limit import reset_rate_limits as reset_auth_rate_limits  # noqa: F401
from app.auth.security import (
    constant_time_dummy_verify,
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from app.config import get_settings
from app.db.database import get_db
from app.db.models import Document, QueryHistory, User
from app.observability.telemetry import get_metrics_store

router = APIRouter(prefix="/auth", tags=["Authentication"])

GOOGLE_ONLY_PASSWORD_SENTINEL = "!google-oauth-only!"
ALLOWED_AVATAR_COLORS = {
    "#d9531e",
    "#f59e0b",
    "#0f766e",
    "#2563eb",
    "#7c3aed",
    "#be123c",
    "#374151",
}
ALLOWED_AVATAR_ICONS = {"initials", "shield", "compass", "spark", "terminal", "book"}
_AVATAR_DATA_URL_RE = re.compile(
    r"^data:image/(png|jpeg|webp);base64,([A-Za-z0-9+/=]+)$"
)
MAX_AVATAR_DATA_URL_CHARS = 220_000


def _validate_avatar_image(data_url: str) -> str:
    """Validate base64 raster avatar data URL against strict allowlist and magic bytes."""
    if len(data_url) > MAX_AVATAR_DATA_URL_CHARS:
        raise HTTPException(
            status_code=400,
            detail="Profile photo is too large. Please choose a smaller image.",
        )
    match = _AVATAR_DATA_URL_RE.fullmatch(data_url.strip())
    if not match:
        raise HTTPException(
            status_code=400,
            detail="Unsupported profile image format. Use PNG, JPEG, or WebP.",
        )
    fmt, b64_payload = match.group(1), match.group(2)
    try:
        raw = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid encoded profile image.") from exc

    valid_magic = (
        (fmt == "png" and raw.startswith(b"\x89PNG\r\n\x1a\n"))
        or (fmt == "jpeg" and raw.startswith(b"\xff\xd8\xff"))
        or (fmt == "webp" and len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP")
    )
    if not valid_magic:
        raise HTTPException(status_code=400, detail="Profile image content does not match format.")
    return match.group(0)

def _enforce_rate_limit(key: str, max_attempts: int, window_sec: float = 60.0) -> None:
    """Sliding-window auth rate limiter returning HTTP 429 on brute-force bursts."""
    enforce_rate_limit(
        key=key,
        max_attempts=max_attempts,
        window_sec=window_sec,
        detail="Too many authentication attempts. Please wait a minute and try again.",
    )


class RegisterRequest(BaseModel):
    """Account registration payload."""

    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=6, max_length=72)


class LoginRequest(BaseModel):
    """User sign-in payload."""

    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=1, max_length=72)


class ProfileUpdateRequest(BaseModel):
    """Profile & avatar customization update payload."""

    full_name: str | None = Field(default=None, min_length=2, max_length=120)
    avatar_color: str | None = Field(default=None, max_length=24)
    avatar_icon: str | None = Field(default=None, max_length=24)
    avatar_image: str | None = Field(default=None, max_length=250_000)


class GoogleAuthRequest(BaseModel):
    """Google Identity Services ID token payload."""

    id_token: str = Field(..., min_length=20, max_length=4096)


class ChangePasswordRequest(BaseModel):
    """Password change/setup payload (current_password required if user already has a local password)."""

    current_password: str | None = Field(default=None, max_length=72)
    new_password: str = Field(..., min_length=6, max_length=72)


class DeleteAccountRequest(BaseModel):
    """Explicit confirmation payload for permanent account deletion."""

    password: str | None = Field(default=None, max_length=72)
    confirm_email: str | None = Field(default=None, max_length=255)
    confirm_text: str = Field(..., min_length=1, max_length=32)


class UserProfile(BaseModel):
    """Public user profile returned to authenticated clients."""

    user_id: str
    full_name: str
    email: str
    role: str
    auth_provider: str = "local"
    email_verified: bool = False
    has_password: bool = True
    avatar_color: str = "#d9531e"
    avatar_icon: str = "initials"
    avatar_image: str | None = None
    created_at: str


def _user_has_password(user: User) -> bool:
    pw_hash = getattr(user, "password_hash", None)
    return bool(isinstance(pw_hash, str) and pw_hash and not pw_hash.startswith("!"))


def _to_profile(user: User) -> UserProfile:
    color = getattr(user, "avatar_color", None) or "#d9531e"
    icon = getattr(user, "avatar_icon", None) or "initials"
    image = getattr(user, "avatar_image", None)
    return UserProfile(
        user_id=str(user.id),
        full_name=user.full_name,
        email=user.email,
        role=user.role,
        auth_provider=getattr(user, "auth_provider", "local") or "local",
        email_verified=bool(getattr(user, "email_verified", False)),
        has_password=_user_has_password(user),
        avatar_color=color if color in ALLOWED_AVATAR_COLORS else "#d9531e",
        avatar_icon=icon if icon in ALLOWED_AVATAR_ICONS else "initials",
        avatar_image=image if isinstance(image, str) and _AVATAR_DATA_URL_RE.fullmatch(image) else None,
        created_at=user.created_at.isoformat(),
    )


class AuthResponse(BaseModel):
    """JWT token + profile returned on register/login."""

    access_token: str
    token_type: str = "bearer"
    user: UserProfile


@router.get("/config")
async def get_auth_config():
    """Return public authentication capabilities (Google Sign-In client ID and signup policy)."""
    settings = get_settings()
    google_id = (settings.google_client_id or "").strip() or None
    return {
        "google_enabled": bool(google_id),
        "google_client_id": google_id,
        "password_signup_enabled": (not google_id) or settings.allow_password_signup_with_google,
    }


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
async def register_user(
    req: RegisterRequest, request: Request, db: Annotated[AsyncSession, Depends(get_db)]
):
    """Create a new user account and return an active JWT token."""
    settings = get_settings()
    if settings.google_client_id and not settings.allow_password_signup_with_google:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Please join using Continue with Google so we can verify your email address.",
        )

    client_ip = request.client.host if request.client else "unknown"
    _enforce_rate_limit(f"reg:{client_ip}", max_attempts=10, window_sec=60.0)

    normalized_email = req.email.strip().lower()
    if "@" not in normalized_email or "." not in normalized_email.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")

    existing = (
        await db.execute(select(User).where(User.email == normalized_email))
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    try:
        pw_hash = hash_password(req.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    user = User(
        full_name=req.full_name.strip(),
        email=normalized_email,
        password_hash=pw_hash,
        role="user",
        auth_provider="local",
        email_verified=False,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)

    token = create_access_token(user.id, user.email, user.role)
    return AuthResponse(access_token=token, user=_to_profile(user))


@router.post("/google", response_model=AuthResponse)
async def google_sign_in(
    req: GoogleAuthRequest, request: Request, db: Annotated[AsyncSession, Depends(get_db)]
):
    """Verify Google ID token and sign in or create a verified AskPage account."""
    settings = get_settings()
    client_ip = request.client.host if request.client else "unknown"
    _enforce_rate_limit(f"google:{client_ip}", max_attempts=15, window_sec=60.0)

    identity = await verify_google_id_token(req.id_token, settings.google_client_id)

    user = (
        await db.execute(
            select(User).where(or_(User.google_sub == identity.sub, User.email == identity.email))
        )
    ).scalar_one_or_none()

    if user is not None:
        if not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Account is deactivated.",
            )
        # Prevent pre-hijacking: if an attacker previously created an unverified local
        # password for this email before Google Auth verified ownership, invalidate it.
        if not user.email_verified and _user_has_password(user):
            user.password_hash = GOOGLE_ONLY_PASSWORD_SENTINEL
            user.auth_provider = "google"
        elif _user_has_password(user):
            user.auth_provider = "both"
        else:
            user.auth_provider = "google"

        user.google_sub = identity.sub
        user.email = identity.email
        user.email_verified = True
        if not user.full_name:
            user.full_name = identity.full_name
        db.add(user)
        await db.commit()
        await db.refresh(user)
    else:
        user = User(
            full_name=identity.full_name,
            email=identity.email,
            password_hash=GOOGLE_ONLY_PASSWORD_SENTINEL,
            role="user",
            auth_provider="google",
            google_sub=identity.sub,
            email_verified=True,
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)

    token = create_access_token(user.id, user.email, user.role)
    return AuthResponse(access_token=token, user=_to_profile(user))


@router.post("/login", response_model=AuthResponse)
async def login_user(
    req: LoginRequest, request: Request, db: Annotated[AsyncSession, Depends(get_db)]
):
    """Authenticate credentials and issue a JWT token."""
    client_ip = request.client.host if request.client else "unknown"
    normalized_email = req.email.strip().lower()
    _enforce_rate_limit(f"login:{client_ip}:{normalized_email}", max_attempts=12, window_sec=60.0)

    user = (
        await db.execute(select(User).where(User.email == normalized_email))
    ).scalar_one_or_none()
    if user is None:
        constant_time_dummy_verify()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    if not _user_has_password(user):
        constant_time_dummy_verify()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="This account uses Google Sign-In. Click Continue with Google to sign in.",
        )
    if not verify_password(req.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is deactivated.",
        )

    token = create_access_token(user.id, user.email, user.role)
    return AuthResponse(access_token=token, user=_to_profile(user))


@router.get("/me", response_model=UserProfile)
async def get_me(current_user: Annotated[User, Depends(get_current_user)]):
    """Return the authenticated user's profile."""
    return _to_profile(current_user)


@router.patch("/me", response_model=UserProfile)
async def update_profile(
    req: ProfileUpdateRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Update authenticated user's display name and curated avatar appearance."""
    if req.full_name is not None:
        cleaned_name = req.full_name.strip()
        if len(cleaned_name) < 2:
            raise HTTPException(status_code=400, detail="Display name must be at least 2 characters.")
        current_user.full_name = cleaned_name

    if req.avatar_color is not None:
        if req.avatar_color not in ALLOWED_AVATAR_COLORS:
            raise HTTPException(status_code=400, detail="Unsupported avatar color choice.")
        current_user.avatar_color = req.avatar_color

    if req.avatar_icon is not None:
        if req.avatar_icon not in ALLOWED_AVATAR_ICONS:
            raise HTTPException(status_code=400, detail="Unsupported avatar icon choice.")
        current_user.avatar_icon = req.avatar_icon

    if "avatar_image" in req.model_fields_set:
        if not req.avatar_image:
            current_user.avatar_image = None
        else:
            current_user.avatar_image = _validate_avatar_image(req.avatar_image)

    db.add(current_user)
    await db.commit()
    await db.refresh(current_user)
    return _to_profile(current_user)


@router.post("/change-password")
async def change_password(
    req: ChangePasswordRequest,
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Change local password (or set an initial local password for Google-only accounts)."""
    client_ip = request.client.host if request.client else "unknown"
    _enforce_rate_limit(f"pw:{client_ip}:{current_user.id}", max_attempts=6, window_sec=60.0)

    if _user_has_password(current_user):
        if not req.current_password or not verify_password(
            req.current_password, current_user.password_hash
        ):
            raise HTTPException(status_code=403, detail="Current password is incorrect.")
        if req.current_password == req.new_password:
            raise HTTPException(
                status_code=400, detail="New password must be different from your current password."
            )

    try:
        current_user.password_hash = hash_password(req.new_password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if getattr(current_user, "google_sub", None):
        current_user.auth_provider = "both"

    db.add(current_user)
    await db.commit()
    return {"status": "password_updated"}


@router.get("/export")
async def export_account_data(
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Export the authenticated user's profile, document metadata, and query history."""
    docs = (
        await db.execute(
            select(Document)
            .where(Document.user_id == current_user.id)
            .order_by(Document.created_at.desc())
        )
    ).scalars().all()
    history = (
        await db.execute(
            select(QueryHistory)
            .where(QueryHistory.user_id == current_user.id)
            .order_by(QueryHistory.created_at.desc())
        )
    ).scalars().all()

    return {
        "profile": _to_profile(current_user).model_dump(),
        "documents": [
            {
                "document_id": str(d.id),
                "filename": d.filename,
                "content_type": d.content_type,
                "page_count": d.page_count,
                "chunk_count": d.chunk_count,
                "created_at": d.created_at.isoformat(),
            }
            for d in docs
        ],
        "query_history": [
            {
                "id": str(h.id),
                "query": h.query,
                "mode": h.mode,
                "answer": h.answer,
                "abstained": h.abstained,
                "citations": h.citations_json or [],
                "telemetry": h.telemetry_json or {},
                "created_at": h.created_at.isoformat(),
            }
            for h in history
        ],
    }


@router.delete("/me")
async def delete_account(
    req: DeleteAccountRequest,
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Permanently delete account, documents, embeddings, and query history after verification."""
    client_ip = request.client.host if request.client else "unknown"
    _enforce_rate_limit(f"del:{client_ip}:{current_user.id}", max_attempts=5, window_sec=60.0)

    if req.confirm_text.strip() != "DELETE":
        raise HTTPException(status_code=400, detail="Please type DELETE to confirm account removal.")
    if _user_has_password(current_user):
        if not req.password or not verify_password(req.password, current_user.password_hash):
            raise HTTPException(status_code=403, detail="Incorrect password.")
    else:
        if (req.confirm_email or "").strip().lower() != current_user.email.lower():
            raise HTTPException(
                status_code=403,
                detail="Please enter your account email address to confirm.",
            )

    user_id_str = str(current_user.id)
    await db.delete(current_user)
    await db.commit()
    get_metrics_store().clear_user(user_id_str)
    return {"status": "account_deleted"}
