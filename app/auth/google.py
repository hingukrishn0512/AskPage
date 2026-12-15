"""Cryptographic Google Identity Services (ID token) verification via Google JWKS."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import jwt
from fastapi import HTTPException, status

logger = logging.getLogger(__name__)

GOOGLE_JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
GOOGLE_ISSUERS = ["accounts.google.com", "https://accounts.google.com"]

_jwks_client: jwt.PyJWKClient | None = None


def _get_jwks_client() -> jwt.PyJWKClient:
    global _jwks_client
    if _jwks_client is None:
        _jwks_client = jwt.PyJWKClient(
            GOOGLE_JWKS_URL,
            cache_jwk_set=True,
            lifespan=3600,
        )
    return _jwks_client


@dataclass(slots=True)
class GoogleIdentity:
    """Verified user identity extracted from a Google ID token."""

    sub: str
    email: str
    full_name: str
    email_verified: bool


def _decode_google_token_sync(id_token: str, client_id: str) -> dict:
    client = _get_jwks_client()
    signing_key = client.get_signing_key_from_jwt(id_token)
    return jwt.decode(
        id_token,
        signing_key.key,
        algorithms=["RS256"],
        audience=client_id,
        issuer=GOOGLE_ISSUERS,
    )


async def verify_google_id_token(id_token: str, client_id: str | None) -> GoogleIdentity:
    """Verify a Google Identity Services ID token and enforce email verification."""
    if not client_id:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google Sign-In is not configured on this server.",
        )
    try:
        claims = await asyncio.to_thread(_decode_google_token_sync, id_token, client_id)
    except jwt.PyJWKClientError as exc:
        logger.warning("Failed to fetch Google signing keys: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not reach Google authentication keys. Please try again.",
        ) from exc
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired Google credential.",
        ) from exc

    sub = str(claims.get("sub") or "").strip()
    email = str(claims.get("email") or "").strip().lower()
    email_verified = bool(claims.get("email_verified"))
    full_name = str(claims.get("name") or "").strip()

    if not sub or not email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google token is missing required account claims.",
        )
    if not email_verified:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Please verify your Google email address before signing in.",
        )
    if len(full_name) < 2:
        full_name = email.split("@", 1)[0][:80] or "Google User"

    return GoogleIdentity(
        sub=sub,
        email=email,
        full_name=full_name[:120],
        email_verified=True,
    )
