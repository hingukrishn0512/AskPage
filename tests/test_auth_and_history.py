"""Tests for authentication, JWT guards, role/ownership authorization, and history routes."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient

from app.auth.security import (
    create_access_token,
    decode_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from app.db.database import get_db
from app.ingestion.service import delete_document
from app.main import app


def test_password_hashing_and_jwt_roundtrip():
    pw = "SuperSecret!123"
    hashed = hash_password(pw)
    assert hashed != pw
    assert verify_password(pw, hashed) is True
    assert verify_password("wrong", hashed) is False

    uid = uuid.uuid4()
    token = create_access_token(uid, "krishn@example.com", "user")
    decoded = decode_access_token(token)
    assert decoded["sub"] == str(uid)
    assert decoded["email"] == "krishn@example.com"
    assert decoded["role"] == "user"


def test_decode_invalid_token_raises_401():
    import pytest

    with pytest.raises(HTTPException) as exc:
        decode_access_token("not.a.valid.token")
    assert exc.value.status_code == 401


async def test_protected_routes_require_auth():
    """Protected endpoints must reject unauthenticated callers with 401."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r_docs = await client.get("/api/v1/documents")
        r_hist = await client.get("/api/v1/history")
        r_q = await client.post("/api/v1/query", json={"query": "hello world"})
        r_me = await client.get("/api/v1/auth/me")
        r_bench = await client.get("/api/v1/benchmarks")

    assert r_docs.status_code == 401
    assert r_hist.status_code == 401
    assert r_q.status_code == 401
    assert r_me.status_code == 401
    # Public benchmark endpoint remains accessible for the landing page
    assert r_bench.status_code == 200


async def test_cross_user_document_delete_forbidden():
    """User B cannot delete a document owned by User A."""
    owner_a = uuid.uuid4()
    user_b = uuid.uuid4()
    doc_id = uuid.uuid4()

    doc_obj = SimpleNamespace(id=doc_id, user_id=owner_a)
    mock_db = AsyncMock()
    mock_db.execute = AsyncMock(
        return_value=SimpleNamespace(scalar_one_or_none=lambda: doc_obj)
    )

    import pytest

    with pytest.raises(PermissionError):
        await delete_document(mock_db, doc_id, user_id=user_b, is_admin=False)

    # Admin can delete
    await delete_document(mock_db, doc_id, user_id=user_b, is_admin=True)
    mock_db.delete.assert_awaited_once_with(doc_obj)


async def test_history_endpoint_and_auth_me():
    user_id = uuid.uuid4()
    fake_user = SimpleNamespace(
        id=user_id,
        full_name="Krishn Hingu",
        email="krishn@example.com",
        role="user",
        is_active=True,
        created_at=datetime.now(UTC),
    )
    hist_row = SimpleNamespace(
        id=uuid.uuid4(),
        user_id=user_id,
        query="What is RRF k?",
        mode="hybrid_rerank",
        answer="RRF uses k=60 [spec.md, p.1].",
        abstained=False,
        citations_json=[{"doc_name": "spec.md", "page": 1, "chunk_id": "c1", "snippet": "k=60"}],
        telemetry_json={"total_ms": 120.0},
        created_at=datetime.now(UTC),
    )

    async def _fake_db():
        db = AsyncMock()
        db.execute = AsyncMock(
            return_value=SimpleNamespace(
                scalars=lambda: SimpleNamespace(all=lambda: [hist_row])
            )
        )
        yield db

    app.dependency_overrides[get_db] = _fake_db
    app.dependency_overrides[get_current_user] = lambda: fake_user

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            me = await client.get("/api/v1/auth/me")
            assert me.status_code == 200
            assert me.json()["email"] == "krishn@example.com"

            hist = await client.get("/api/v1/history")
            assert hist.status_code == 200
            items = hist.json()
            assert len(items) == 1
            assert items[0]["query"] == "What is RRF k?"
            assert items[0]["citations"][0]["doc_name"] == "spec.md"
    finally:
        app.dependency_overrides.clear()


async def test_delete_document_route_maps_permission_error_to_403():
    fake_user = SimpleNamespace(
        id=uuid.uuid4(),
        full_name="Test",
        email="t@example.com",
        role="user",
        is_active=True,
        created_at=datetime.now(UTC),
    )

    async def _fake_db():
        yield AsyncMock()

    app.dependency_overrides[get_db] = _fake_db
    app.dependency_overrides[get_current_user] = lambda: fake_user

    try:
        with patch(
            "app.api.routes.delete_document",
            new=AsyncMock(side_effect=PermissionError("Forbidden")),
        ):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.delete(f"/api/v1/documents/{uuid.uuid4()}")
        assert resp.status_code == 403
    finally:
        app.dependency_overrides.clear()


def test_metrics_store_isolates_traces_per_user():
    from app.observability.telemetry import MetricsStore, StageTelemetry

    store = MetricsStore()
    store.record(
        StageTelemetry(
            trace_id="t1", query="alpha", mode="hybrid", total_ms=10.0, user_id="user-a"
        )
    )
    store.record(
        StageTelemetry(
            trace_id="t2", query="beta", mode="naive", total_ms=20.0, user_id="user-b"
        )
    )

    sum_a = store.summary(user_id="user-a")
    sum_b = store.summary(user_id="user-b")
    assert sum_a["total_queries"] == 1
    assert sum_a["recent_traces"][0]["query"] == "alpha"
    assert sum_b["total_queries"] == 1
    assert sum_b["recent_traces"][0]["query"] == "beta"

    store.clear_user("user-a")
    assert store.summary(user_id="user-a")["total_queries"] == 0
    assert store.summary(user_id="user-b")["total_queries"] == 1


def test_bcrypt_72_byte_bound_handled_cleanly():
    import pytest

    from app.auth.security import hash_password, verify_password

    with pytest.raises(ValueError, match="72 bytes"):
        hash_password("x" * 73)

    h = hash_password("ValidPass!2026")
    assert verify_password("x" * 80, h) is False
    assert verify_password("ValidPass!2026", h) is True


def test_auth_rate_limiter_blocks_bursts():
    import pytest
    from fastapi import HTTPException

    from app.api.auth_routes import _enforce_rate_limit, reset_auth_rate_limits
    from app.config import get_settings

    settings = get_settings()
    prev_env = settings.app_env
    settings.app_env = "development"
    reset_auth_rate_limits()
    try:
        for _ in range(3):
            _enforce_rate_limit("test:ip:user", max_attempts=3, window_sec=60.0)
        with pytest.raises(HTTPException) as exc:
            _enforce_rate_limit("test:ip:user", max_attempts=3, window_sec=60.0)
        assert exc.value.status_code == 429
    finally:
        reset_auth_rate_limits()
        settings.app_env = prev_env


async def test_account_profile_avatar_and_password_endpoints():
    pw_hash = hash_password("CurrentPass!123")
    fake_user = SimpleNamespace(
        id=uuid.uuid4(),
        full_name="Latika Rao",
        email="latika@example.com",
        role="user",
        is_active=True,
        password_hash=pw_hash,
        avatar_color="#d9531e",
        avatar_icon="initials",
        created_at=datetime.now(UTC),
    )

    async def _fake_db():
        db = AsyncMock()
        db.add = lambda obj: None
        db.commit = AsyncMock()
        db.refresh = AsyncMock()
        yield db

    app.dependency_overrides[get_db] = _fake_db
    app.dependency_overrides[get_current_user] = lambda: fake_user

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # Valid avatar + display name update
            upd = await client.patch(
                "/api/v1/auth/me",
                json={
                    "full_name": "Latika V.",
                    "avatar_color": "#0f766e",
                    "avatar_icon": "shield",
                },
            )
            assert upd.status_code == 200
            body = upd.json()
            assert body["full_name"] == "Latika V."
            assert body["avatar_color"] == "#0f766e"
            assert body["avatar_icon"] == "shield"

            # Unsupported swatch rejected cleanly
            bad = await client.patch(
                "/api/v1/auth/me",
                json={"avatar_color": "#123456"},
            )
            assert bad.status_code == 400

            # Valid 1x1 PNG data URL accepted cleanly
            import base64

            png_1x1 = (
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
                b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
                b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
            )
            png_data_url = f"data:image/png;base64,{base64.b64encode(png_1x1).decode()}"
            up_img = await client.patch(
                "/api/v1/auth/me",
                json={"avatar_image": png_data_url},
            )
            assert up_img.status_code == 200
            assert up_img.json()["avatar_image"] == png_data_url

            # SVG / script data URI rejected cleanly
            bad_svg = await client.patch(
                "/api/v1/auth/me",
                json={"avatar_image": "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4="},
            )
            assert bad_svg.status_code == 400

            # Clearing photo with empty string restores None
            clr_img = await client.patch("/api/v1/auth/me", json={"avatar_image": ""})
            assert clr_img.status_code == 200
            assert clr_img.json()["avatar_image"] is None

            # Wrong current password rejected cleanly with 403 (not 401 session-expired)
            bad_pw = await client.post(
                "/api/v1/auth/change-password",
                json={"current_password": "WrongPassword!", "new_password": "NewPassword!99"},
            )
            assert bad_pw.status_code == 403

            # Valid password change updates stored hash
            ok_pw = await client.post(
                "/api/v1/auth/change-password",
                json={"current_password": "CurrentPass!123", "new_password": "NewPassword!99"},
            )
            assert ok_pw.status_code == 200
            assert verify_password("NewPassword!99", fake_user.password_hash) is True
    finally:
        app.dependency_overrides.clear()


async def test_account_export_and_delete_endpoints():
    pw_hash = hash_password("VaultPass!2026")
    uid = uuid.uuid4()
    fake_user = SimpleNamespace(
        id=uid,
        full_name="Krishn",
        email="krishn@example.com",
        role="user",
        is_active=True,
        password_hash=pw_hash,
        avatar_color="#2563eb",
        avatar_icon="compass",
        created_at=datetime.now(UTC),
    )
    doc_row = SimpleNamespace(
        id=uuid.uuid4(),
        filename="architecture.pdf",
        content_type="application/pdf",
        page_count=4,
        chunk_count=12,
        created_at=datetime.now(UTC),
    )
    hist_row = SimpleNamespace(
        id=uuid.uuid4(),
        query="Explain RRF",
        mode="hybrid_rerank",
        answer="Reciprocal Rank Fusion merges rankings.",
        abstained=False,
        citations_json=[],
        telemetry_json={"total_ms": 95.0},
        created_at=datetime.now(UTC),
    )

    mock_db = AsyncMock()
    mock_db.execute = AsyncMock(
        side_effect=[
            SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: [doc_row])),
            SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: [hist_row])),
        ]
    )
    mock_db.delete = AsyncMock()
    mock_db.commit = AsyncMock()

    async def _fake_db():
        yield mock_db

    app.dependency_overrides[get_db] = _fake_db
    app.dependency_overrides[get_current_user] = lambda: fake_user

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            exp = await client.get("/api/v1/auth/export")
            assert exp.status_code == 200
            exp_data = exp.json()
            assert exp_data["profile"]["email"] == "krishn@example.com"
            assert exp_data["documents"][0]["filename"] == "architecture.pdf"
            assert exp_data["query_history"][0]["query"] == "Explain RRF"

            # Wrong confirm text -> 400
            bad_conf = await client.request(
                "DELETE",
                "/api/v1/auth/me",
                json={"password": "VaultPass!2026", "confirm_text": "remove"},
            )
            assert bad_conf.status_code == 400

            # Wrong password -> 403
            bad_del_pw = await client.request(
                "DELETE",
                "/api/v1/auth/me",
                json={"password": "WrongPassword", "confirm_text": "DELETE"},
            )
            assert bad_del_pw.status_code == 403

            # Valid deletion deletes & commits
            ok_del = await client.request(
                "DELETE",
                "/api/v1/auth/me",
                json={"password": "VaultPass!2026", "confirm_text": "DELETE"},
            )
            assert ok_del.status_code == 200
            assert ok_del.json()["status"] == "account_deleted"
            mock_db.delete.assert_awaited_once_with(fake_user)
            mock_db.commit.assert_awaited()
    finally:
        app.dependency_overrides.clear()


async def test_google_id_token_verification_rs256():
    from datetime import timedelta

    import jwt
    import pytest
    from cryptography.hazmat.primitives.asymmetric import rsa

    from app.auth.google import verify_google_id_token

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    client_id = "test-client-123.apps.googleusercontent.com"
    now = datetime.now(UTC)

    valid_tok = jwt.encode(
        {
            "iss": "https://accounts.google.com",
            "aud": client_id,
            "sub": "google-sub-999",
            "email": "Krishn.Verified@gmail.com",
            "email_verified": True,
            "name": "Krishn Hingu",
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=10)).timestamp()),
        },
        private_key,
        algorithm="RS256",
        headers={"kid": "test-kid-1"},
    )

    unverified_tok = jwt.encode(
        {
            "iss": "https://accounts.google.com",
            "aud": client_id,
            "sub": "google-sub-888",
            "email": "unverified@gmail.com",
            "email_verified": False,
            "name": "Unverified",
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=10)).timestamp()),
        },
        private_key,
        algorithm="RS256",
        headers={"kid": "test-kid-1"},
    )

    fake_jwk_client = SimpleNamespace(
        get_signing_key_from_jwt=lambda _tok: SimpleNamespace(key=public_key)
    )

    with patch("app.auth.google._get_jwks_client", return_value=fake_jwk_client):
        ident = await verify_google_id_token(valid_tok, client_id)
        assert ident.sub == "google-sub-999"
        assert ident.email == "krishn.verified@gmail.com"
        assert ident.full_name == "Krishn Hingu"
        assert ident.email_verified is True

        with pytest.raises(HTTPException) as exc_unv:
            await verify_google_id_token(unverified_tok, client_id)
        assert exc_unv.value.status_code == 403

        with pytest.raises(HTTPException) as exc_aud:
            await verify_google_id_token(valid_tok, "wrong-client.apps.googleusercontent.com")
        assert exc_aud.value.status_code == 401


async def test_google_auth_config_signin_prehijack_guard_and_lifecycle():
    from app.auth.google import GoogleIdentity
    from app.config import get_settings

    settings = get_settings()
    prev_gid = settings.google_client_id
    prev_allow = settings.allow_password_signup_with_google
    settings.google_client_id = "demo-google-client.apps.googleusercontent.com"
    settings.allow_password_signup_with_google = False

    # Case 1: Existing unverified local user gets email verified via Google -> local password cleared (anti-pre-hijack)
    existing_unverified = SimpleNamespace(
        id=uuid.uuid4(),
        full_name="Alice",
        email="alice@gmail.com",
        password_hash=hash_password("AttackerPreSet!123"),
        role="user",
        auth_provider="local",
        google_sub=None,
        email_verified=False,
        is_active=True,
        avatar_color="#d9531e",
        avatar_icon="initials",
        avatar_image=None,
        created_at=datetime.now(UTC),
    )

    mock_db = AsyncMock()
    mock_db.execute = AsyncMock(
        return_value=SimpleNamespace(scalar_one_or_none=lambda: existing_unverified)
    )
    mock_db.add = lambda obj: None
    mock_db.commit = AsyncMock()
    mock_db.refresh = AsyncMock()
    mock_db.delete = AsyncMock()

    async def _fake_db():
        yield mock_db

    app.dependency_overrides[get_db] = _fake_db
    try:
        ident = GoogleIdentity(
            sub="sub-alice-001",
            email="alice@gmail.com",
            full_name="Alice Real",
            email_verified=True,
        )
        with patch("app.api.auth_routes.verify_google_id_token", new=AsyncMock(return_value=ident)):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                cfg = await client.get("/api/v1/auth/config")
                assert cfg.status_code == 200
                assert cfg.json()["google_enabled"] is True
                assert cfg.json()["password_signup_enabled"] is False

                # Direct fake-email password registration blocked when Google Sign-In enforced
                blocked_reg = await client.post(
                    "/api/v1/auth/register",
                    json={"full_name": "Bot", "email": "fake@bot.com", "password": "Password!123"},
                )
                assert blocked_reg.status_code == 403

                # Google login verifies user & neutralizes unverified attacker password
                g_resp = await client.post(
                    "/api/v1/auth/google",
                    json={"id_token": "x" * 30},
                )
                assert g_resp.status_code == 200
                g_body = g_resp.json()
                assert g_body["user"]["email_verified"] is True
                assert g_body["user"]["has_password"] is False
                assert g_body["user"]["auth_provider"] == "google"
                assert existing_unverified.password_hash.startswith("!")

                # Password login on Google-only account returns generic 401 (no enumeration leak)
                pw_login = await client.post(
                    "/api/v1/auth/login",
                    json={"email": "alice@gmail.com", "password": "SomePassword!123"},
                )
                assert pw_login.status_code == 401
                assert pw_login.json()["detail"] == "Invalid email or password."

                # Authenticated Google-only user can delete account via confirm_email + DELETE
                app.dependency_overrides[get_current_user] = lambda: existing_unverified
                bad_del = await client.request(
                    "DELETE",
                    "/api/v1/auth/me",
                    json={"confirm_email": "wrong@gmail.com", "confirm_text": "DELETE"},
                )
                assert bad_del.status_code == 403

                ok_del = await client.request(
                    "DELETE",
                    "/api/v1/auth/me",
                    json={"confirm_email": "alice@gmail.com", "confirm_text": "DELETE"},
                )
                assert ok_del.status_code == 200
                mock_db.delete.assert_awaited_once_with(existing_unverified)
    finally:
        app.dependency_overrides.clear()
        settings.google_client_id = prev_gid
        settings.allow_password_signup_with_google = prev_allow
