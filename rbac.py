# src/auth/rbac.py
#
# WHY:  In enterprise codebases, not every developer should see every file.
#       An intern shouldn't retrieve chunks from the payments module.
#       A contractor shouldn't see internal infrastructure configs.
#
#       Without RBAC, a RAG system becomes a secret exfiltration tool —
#       one query can retrieve proprietary code that the user has no
#       access to in the actual repository.
#
# WHAT: RBAC is implemented at two levels:
#
#       1. INDEXING: Each CodeDocument gets a `permitted_roles` metadata
#          field based on the file's path pattern.
#          e.g. `payments/**` → roles ["developer", "admin"]
#               `internal/**` → roles ["admin"]
#
#       2. RETRIEVAL: Before returning results, filter out any chunk whose
#          `permitted_roles` doesn't intersect with the user's roles.
#
#       RBACConfig defines path patterns → allowed roles.
#       RBACMiddleware applies the filter to retrieved chunks.
#       UserContext carries the current user's identity and roles.
#
# HOW:  Path matching uses fnmatch glob patterns (same as FileScanner).
#       JWT-based identity extraction is provided for the FastAPI layer.
#       We use python-jose for JWT decoding.

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger

from src.retrieval.retriever import RetrievedChunk

# ─── User identity ────────────────────────────────────────────────────────────

@dataclass
class UserContext:
    """
    Represents the authenticated user making a RAG query.

    In a real system this is populated from a JWT claim or session.
    For local/dev use, defaults to admin access (no restrictions).
    """
    user_id: str = "anonymous"
    roles: list[str] = field(default_factory=lambda: ["admin"])
    email: Optional[str] = None

    @property
    def is_admin(self) -> bool:
        return "admin" in self.roles

    @classmethod
    def admin(cls) -> "UserContext":
        """Dev/testing shortcut — full access."""
        return cls(user_id="admin", roles=["admin", "developer", "viewer"])

    @classmethod
    def from_jwt(cls, token: str, secret: str) -> "UserContext":
        """
        Decode a JWT and extract user_id + roles.

        Expected JWT payload:
            {"sub": "user123", "roles": ["developer"], "email": "..."}

        Raises:
            JWTError if the token is invalid or expired.
        """
        try:
            from jose import jwt as _jwt  # python-jose
            payload = _jwt.decode(token, secret, algorithms=["HS256"])
            return cls(
                user_id=payload.get("sub", "unknown"),
                roles=payload.get("roles", ["viewer"]),
                email=payload.get("email"),
            )
        except Exception as exc:
            logger.warning(f"JWT decode failed: {exc}")
            raise


# ─── RBAC config ──────────────────────────────────────────────────────────────

@dataclass
class PathPermission:
    """Maps a glob path pattern to a set of allowed roles."""
    pattern: str          # e.g. "payments/**", "internal/**", "**"
    allowed_roles: list[str]  # e.g. ["developer", "admin"]


class RBACConfig:
    """
    Defines which roles can access which file paths.

    Patterns are evaluated in order; the FIRST match wins.
    A catch-all pattern `**` at the end allows everything else.

    Example:
        config = RBACConfig([
            PathPermission("payments/**", ["developer", "admin"]),
            PathPermission("infrastructure/**", ["devops", "admin"]),
            PathPermission("**", ["viewer", "developer", "admin"]),  # default
        ])
    """

    def __init__(self, permissions: list[PathPermission]) -> None:
        self.permissions = permissions

    @classmethod
    def permissive(cls) -> "RBACConfig":
        """All roles can access all paths — good for personal/open-source repos."""
        return cls([PathPermission("**", ["viewer", "developer", "admin"])])

    def get_allowed_roles(self, file_path: str) -> list[str]:
        """
        Return the allowed roles for *file_path*.

        Evaluates patterns in order and returns the roles of the first match.
        Falls back to ["admin"] only if no pattern matches (shouldn't happen
        if you have a catch-all).
        """
        for perm in self.permissions:
            if fnmatch.fnmatch(file_path, perm.pattern):
                return perm.allowed_roles
        logger.warning(f"No RBAC pattern matched '{file_path}' — defaulting to admin only")
        return ["admin"]

    def get_metadata_tags(self, file_path: str) -> dict:
        """
        Return metadata dict to attach to a ChromaDB document.

        The `permitted_roles` field is stored as a comma-separated string
        because ChromaDB metadata values must be scalars.
        """
        roles = self.get_allowed_roles(file_path)
        return {"permitted_roles": ",".join(roles)}


# ─── Retrieval filter ─────────────────────────────────────────────────────────

class RBACFilter:
    """
    Filters retrieved chunks based on the user's roles.

    Applied after retrieval, before returning results to the user.
    Chunks without `permitted_roles` metadata are allowed through
    (backward compatible with un-tagged indexes).
    """

    @staticmethod
    def filter(
        chunks: list[RetrievedChunk],
        user: UserContext,
    ) -> list[RetrievedChunk]:
        """
        Return only the chunks the *user* is permitted to see.

        Args:
            chunks: Retrieved chunks (may include restricted ones).
            user:   Current user's identity and roles.

        Returns:
            Filtered list — restricted chunks silently dropped.
            Logs a warning for every dropped chunk.
        """
        if user.is_admin:
            return chunks  # Admins see everything — skip filtering

        allowed: list[RetrievedChunk] = []
        user_roles = set(user.roles)

        for chunk in chunks:
            # permitted_roles is stored as comma-separated string in metadata
            # (ChromaDB metadata values must be scalars, not lists)
            permitted_raw = chunk.metadata.get("permitted_roles", "")
            if not permitted_raw:
                # No tag → allow (backward compatible)
                allowed.append(chunk)
                continue

            permitted = set(permitted_raw.split(","))
            if user_roles & permitted:  # Intersection: user has at least one allowed role
                allowed.append(chunk)
            else:
                logger.warning(
                    f"RBAC: blocking chunk from '{chunk.file_path}' "
                    f"(permitted={permitted}, user={user_roles})"
                )

        if len(allowed) < len(chunks):
            logger.info(
                f"RBAC filtered {len(chunks) - len(allowed)} chunks "
                f"for user '{user.user_id}'"
            )

        return allowed
