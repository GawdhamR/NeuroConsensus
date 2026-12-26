from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import jwt
from fastapi import Depends, Header, HTTPException, Request, status
from jwt import PyJWKClient

from backend.app.settings import Settings, get_settings


class Role(StrEnum):
    VIEWER = "viewer"
    REVIEWER = "reviewer"
    RESEARCHER = "researcher"
    ADMIN = "admin"

ROLE_LEVEL = {Role.VIEWER: 0, Role.REVIEWER: 1, Role.RESEARCHER: 2, Role.ADMIN: 3}


@dataclass(frozen=True)
class AuthContext:
    subject: str
    workspace_id: str
    role: Role
    email: str | None = None


def _decode_oidc(token: str, settings: Settings) -> dict:
    jwks_url = settings.oidc_jwks_url or f"{settings.oidc_issuer.rstrip('/')}/.well-known/jwks.json"
    key = PyJWKClient(jwks_url).get_signing_key_from_jwt(token).key
    return jwt.decode(token, key, algorithms=["RS256", "ES256"], audience=settings.oidc_audience, issuer=settings.oidc_issuer, options={"require": ["exp", "iat", "iss", "aud", "sub"]})


def get_auth_context(
    request: Request,
    authorization: str | None = Header(default=None),
    x_dev_subject: str | None = Header(default=None),
    x_workspace_id: str | None = Header(default=None),
    x_dev_role: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> AuthContext:
    if settings.dev_auth_bypass and settings.environment != "production":
        role_value = x_dev_role or "admin"
        try:
            role = Role(role_value)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"code": "INVALID_DEV_ROLE"}) from exc
        return AuthContext(x_dev_subject or "dev-user", x_workspace_id or "dev-workspace", role)
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail={"code": "AUTH_REQUIRED"})
    token = authorization.split(" ", 1)[1]
    try:
        claims = _decode_oidc(token, settings)
        role = Role(claims.get("role", "viewer"))
        workspace = claims.get("workspace_id")
        if not workspace:
            raise ValueError("workspace_id claim missing")
        subject = str(claims["sub"])
        # Production authorization is backed by durable workspace membership, not only token UI claims.
        from sqlalchemy import select
        from backend.app.database.models import Membership, User
        from backend.app.database.session import SessionLocal
        with SessionLocal() as db:
            user = db.scalar(select(User).where(User.subject == subject))
            if not user:
                raise PermissionError("user is not provisioned")
            membership = db.scalar(
                select(Membership).where(
                    Membership.user_id == user.id,
                    Membership.workspace_id == str(workspace),
                )
            )
            if not membership:
                raise PermissionError("workspace membership is not provisioned")
            role = Role(membership.role)
        return AuthContext(subject, str(workspace), role, claims.get("email"))
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail={"code": "WORKSPACE_MEMBERSHIP_REQUIRED"}) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail={"code": "INVALID_TOKEN"}) from exc


def require_role(min_role: Role):
    def dependency(ctx: AuthContext = Depends(get_auth_context)) -> AuthContext:
        if ROLE_LEVEL[ctx.role] < ROLE_LEVEL[min_role]:
            raise HTTPException(status_code=403, detail={"code": "INSUFFICIENT_ROLE", "required": min_role.value})
        return ctx
    return dependency
