"""ICE server configuration (STUN always, TURN when configured).

With TURN_SECRET set, short-lived TURN credentials are generated using the
"TURN REST API" scheme supported by coturn (`use-auth-secret` /
`static-auth-secret`): username = "<expiry-unix-time>:<user-id>",
credential = base64(HMAC-SHA1(secret, username)). Long-lived TURN passwords
are therefore never shipped to browsers.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import time

from app.core.config import get_settings
from app.schemas import IceServer


def ice_servers(user_id: int) -> list[IceServer]:
    s = get_settings()
    servers: list[IceServer] = []
    stun = [u.strip() for u in s.stun_urls.split(",") if u.strip()]
    if stun:
        servers.append(IceServer(urls=stun))
    turn = [u.strip() for u in s.turn_urls.split(",") if u.strip()]
    if turn:
        if s.turn_secret:
            username = f"{int(time.time()) + s.turn_credential_ttl_seconds}:{user_id}"
            digest = hmac.new(s.turn_secret.encode(), username.encode(), hashlib.sha1).digest()
            servers.append(IceServer(urls=turn, username=username, credential=base64.b64encode(digest).decode()))
        elif s.turn_username and s.turn_credential:
            servers.append(IceServer(urls=turn, username=s.turn_username, credential=s.turn_credential))
    return servers
