"""
Instagram Reels publishing via Meta Unified Login (Graph API v21.0).
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
from urllib.parse import urlencode

from ..config import Config, get_config
from .base import (
    DEFAULT_HTTP_TIMEOUT,
    AccountProfile,
    OAuthTokens,
    PostMetrics,
    PublishRequest,
    PublishResult,
    SocialProvider,
    SocialProviderError,
    ambiguous_outcome,
    build_caption,
)

logger = logging.getLogger(__name__)

API_VERSION = "v21.0"
AUTHORIZE_URL = f"https://www.facebook.com/{API_VERSION}/dialog/oauth"
GRAPH_BASE = "https://graph.facebook.com"
GRAPH_API = f"{GRAPH_BASE}/{API_VERSION}"

CAPTION_MAX_LENGTH = 2200
CONTAINER_POLL_INTERVAL_SECONDS = 5
CONTAINER_POLL_TIMEOUT_SECONDS = 600

INSIGHT_METRIC_SETS = (
    "views,reach,shares,saved",
    "plays,reach,shares,saved",
)


class InstagramProvider(SocialProvider):
    name = "instagram"
    display_name = "Instagram Reels"
    supported_privacy_levels = ("public",)
    needs_local_file = False

    def __init__(self, config: Optional[Config] = None, session=None, sleep=time.sleep):
        super().__init__(session)
        self.config = config or get_config()
        self._sleep = sleep

    @property
    def is_configured(self) -> bool:
        return bool(self.config.instagram_app_id and self.config.instagram_app_secret)

    # -- OAuth ----------------------------------------------------------
    def build_authorize_url(
        self, *, state: str, redirect_uri: str, code_challenge: Optional[str] = None
    ) -> str:
        params = {
            "client_id": self.config.instagram_app_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "state": state,
            "prompt": "login",
        }
        config_id = os.getenv("INSTAGRAM_CONFIG_ID", "").strip()
        if config_id:
            params["config_id"] = config_id
        else:
            params["scope"] = "instagram_basic,instagram_content_publish,instagram_manage_insights,business_management"
        return f"{AUTHORIZE_URL}?{urlencode(params)}"

    def exchange_code(
        self, *, code: str, redirect_uri: str, code_verifier: Optional[str] = None
    ) -> OAuthTokens:
        code = code.split("#")[0]
        response = self.http.get(
            f"{GRAPH_API}/oauth/access_token",
            params={
                "client_id": self.config.instagram_app_id,
                "client_secret": self.config.instagram_app_secret,
                "redirect_uri": redirect_uri,
                "code": code,
            },
            timeout=DEFAULT_HTTP_TIMEOUT,
        )
        if response.status_code >= 400:
            raise SocialProviderError(
                f"Instagram token exchange failed: {self._extract_error(response)}"
            )
        payload = response.json()
        token = payload.get("access_token")
        if not token:
            raise SocialProviderError("Meta did not return an access token")
        expires_in = payload.get("expires_in")
        expires_at = (
            datetime.now(timezone.utc) + timedelta(seconds=int(expires_in))
            if expires_in
            else None
        )
        return OAuthTokens(
            access_token=token,
            refresh_token=token,
            expires_at=expires_at,
            scopes="instagram_basic,instagram_content_publish,instagram_manage_insights",
            raw={"token_type": payload.get("token_type")},
        )

    def refresh_tokens(self, refresh_token: str) -> OAuthTokens:
        response = self.http.get(
            f"{GRAPH_API}/oauth/access_token",
            params={
                "grant_type": "fb_exchange_token",
                "client_id": self.config.instagram_app_id,
                "client_secret": self.config.instagram_app_secret,
                "fb_exchange_token": refresh_token,
            },
            timeout=DEFAULT_HTTP_TIMEOUT,
        )
        if response.status_code >= 400:
            raise SocialProviderError(
                f"Instagram token refresh failed: {self._extract_error(response)}",
                reauth=True,
            )
        payload = response.json()
        token = payload.get("access_token")
        if not token:
            raise SocialProviderError("Meta did not return a refreshed token")
        return OAuthTokens(access_token=token, refresh_token=token)

    def _resolve_ig_user_id(self, access_token: str) -> str:
        env_ig_id = os.getenv("INSTAGRAM_ACCOUNT_ID", "17841480799676943").strip()
        if env_ig_id:
            return env_ig_id
        app_token = f"{self.config.instagram_app_id}|{self.config.instagram_app_secret}"
        debug_resp = self.http.get(
            f"{GRAPH_API}/debug_token",
            params={"input_token": access_token, "access_token": app_token},
            timeout=DEFAULT_HTTP_TIMEOUT,
        )
        if debug_resp.status_code < 400:
            scopes = (debug_resp.json().get("data") or {}).get("granular_scopes") or []
            for entry in scopes:
                if entry.get("scope") in ("instagram_basic", "instagram_content_publish"):
                    targets = entry.get("target_ids") or []
                    if targets:
                        return str(targets[0])

        assigned = self.http.get(
            f"{GRAPH_API}/me/assigned_instagram_accounts",
            params={"fields": "id,username"},
            headers=self._auth_headers(access_token),
            timeout=DEFAULT_HTTP_TIMEOUT,
        )
        if assigned.status_code < 400:
            items = assigned.json().get("data") or []
            if items and items[0].get("id"):
                return str(items[0]["id"])

        biz_resp = self.http.get(
            f"{GRAPH_API}/me/businesses",
            params={"fields": "id,name,owned_instagram_accounts{id,username},client_instagram_accounts{id,username}"},
            headers=self._auth_headers(access_token),
            timeout=DEFAULT_HTTP_TIMEOUT,
        )
        if biz_resp.status_code < 400:
            for biz in biz_resp.json().get("data") or []:
                for edge in ("owned_instagram_accounts", "client_instagram_accounts"):
                    items = (biz.get(edge) or {}).get("data") or []
                    if items and items[0].get("id"):
                        return str(items[0]["id"])

        pages_resp = self.http.get(
            f"{GRAPH_API}/me/accounts",
            params={"fields": "id,name,instagram_business_account"},
            headers=self._auth_headers(access_token),
            timeout=DEFAULT_HTTP_TIMEOUT,
        )
        if pages_resp.status_code < 400:
            for page in pages_resp.json().get("data") or []:
                ig = page.get("instagram_business_account")
                if isinstance(ig, dict) and ig.get("id"):
                    return str(ig["id"])

        raise SocialProviderError(
            "No Instagram Professional account was shared during login. Reconnect and select your Business Portfolio and Instagram Creator/Business account."
        )

    def fetch_profile(self, access_token: str) -> AccountProfile:
        ig_id = self._resolve_ig_user_id(access_token)
        response = self.http.get(
            f"{GRAPH_API}/{ig_id}",
            params={"fields": "id,username,name,profile_picture_url"},
            headers=self._auth_headers(access_token),
            timeout=DEFAULT_HTTP_TIMEOUT,
        )
        self._raise_for_status(response, "load the Instagram profile")
        payload = response.json()
        return AccountProfile(
            external_account_id=ig_id,
            display_name=payload.get("name") or payload.get("username"),
            username=payload.get("username"),
            avatar_url=payload.get("profile_picture_url"),
            metadata={"ig_user_id": ig_id},
        )

    # -- publishing -----------------------------------------------------
    def publish(self, access_token: str, request: PublishRequest) -> PublishResult:
        if not request.public_media_url:
            raise SocialProviderError(
                "Instagram needs a publicly reachable video URL. Set SOCIAL_PUBLIC_MEDIA_BASE_URL to your Cloudflare tunnel URL."
            )
        ig_id = self._resolve_ig_user_id(access_token)
        caption = build_caption(request.caption or request.title, request.hashtags, CAPTION_MAX_LENGTH)

        create_response = self.http.post(
            f"{GRAPH_API}/{ig_id}/media",
            data={
                "media_type": "REELS",
                "video_url": request.public_media_url,
                "caption": caption,
            },
            headers=self._auth_headers(access_token),
            timeout=DEFAULT_HTTP_TIMEOUT,
        )
        self._raise_for_status(create_response, "create the Instagram media container")
        container_id = create_response.json().get("id")
        if not container_id:
            raise SocialProviderError("Instagram did not return a media container id")

        self._wait_for_container(access_token, container_id)
        self._sleep(5.0)

        with ambiguous_outcome("publish the Instagram reel"):
            publish_response = self.http.post(
                f"{GRAPH_API}/{ig_id}/media_publish",
                data={"creation_id": container_id},
                headers=self._auth_headers(access_token),
                timeout=DEFAULT_HTTP_TIMEOUT,
            )
            if publish_response.status_code >= 400:
                logger.error("Instagram media_publish raw error (%s): %s", publish_response.status_code, publish_response.text)
            if publish_response.status_code >= 400:
                logger.error("Instagram media_publish raw error (%s): %s", publish_response.status_code, publish_response.text)
            self._raise_for_status(publish_response, "publish the Instagram reel")
            media_id = publish_response.json().get("id")
        if not media_id:
            raise SocialProviderError("Instagram publish finished without a media id")

        permalink = None
        try:
            link_response = self.http.get(
                f"{GRAPH_API}/{media_id}",
                params={"fields": "permalink"},
                headers=self._auth_headers(access_token),
                timeout=DEFAULT_HTTP_TIMEOUT,
            )
            if link_response.status_code < 400:
                permalink = link_response.json().get("permalink")
        except Exception:
            logger.debug("Could not load Instagram permalink", exc_info=True)

        return PublishResult(
            external_post_id=str(media_id),
            external_url=permalink,
            raw={"container_id": container_id, "ig_user_id": ig_id},
        )

    def _wait_for_container(self, access_token: str, container_id: str) -> None:
        deadline = time.monotonic() + CONTAINER_POLL_TIMEOUT_SECONDS
        while True:
            response = self.http.get(
                f"{GRAPH_API}/{container_id}",
                params={"fields": "status_code,status"},
                headers=self._auth_headers(access_token),
                timeout=DEFAULT_HTTP_TIMEOUT,
            )
            self._raise_for_status(response, "check the Instagram media container")
            payload = response.json()
            status_code = payload.get("status_code")
            if status_code == "FINISHED":
                return
            if status_code in {"ERROR", "EXPIRED"}:
                raise SocialProviderError(
                    f"Instagram could not process the video: {payload.get('status') or status_code}"
                )
            if time.monotonic() > deadline:
                raise SocialProviderError(
                    "Timed out waiting for Instagram to process the video", retryable=True
                )
            self._sleep(CONTAINER_POLL_INTERVAL_SECONDS)

    # -- analytics ------------------------------------------------------
    def fetch_metrics(
        self, access_token: str, external_post_id: str, account_metadata: Dict[str, Any]
    ) -> PostMetrics:
        response = self.http.get(
            f"{GRAPH_API}/{external_post_id}",
            params={"fields": "like_count,comments_count,permalink"},
            headers=self._auth_headers(access_token),
            timeout=DEFAULT_HTTP_TIMEOUT,
        )
        self._raise_for_status(response, "load Instagram media statistics")
        basic = response.json()
        metrics = PostMetrics(
            likes=_to_int(basic.get("like_count")),
            comments=_to_int(basic.get("comments_count")),
            raw={"basic": basic},
        )

        for metric_set in INSIGHT_METRIC_SETS:
            insight_response = self.http.get(
                f"{GRAPH_API}/{external_post_id}/insights",
                params={"metric": metric_set},
                headers=self._auth_headers(access_token),
                timeout=DEFAULT_HTTP_TIMEOUT,
            )
            if insight_response.status_code >= 400:
                continue
            values: Dict[str, Optional[int]] = {}
            for entry in insight_response.json().get("data") or []:
                name = entry.get("name")
                entry_values = entry.get("values") or []
                value = entry_values[0].get("value") if entry_values else entry.get("value")
                values[name] = _to_int(value)
            metrics.views = values.get("views", values.get("plays"))
            metrics.shares = values.get("shares")
            metrics.saves = values.get("saved")
            metrics.raw["insights"] = values
            break
        return metrics

    @staticmethod
    def _auth_headers(access_token: str) -> Dict[str, str]:
        return {"Authorization": f"Bearer {access_token}"}

    def _raise_for_status(self, response, action: str) -> None:
        if response.status_code < 400:
            return
        message = self._extract_error(response)
        lowered = message.lower()
        if response.status_code in (401,) or "oauth" in lowered or "session has expired" in lowered or "(190)" in message:
            raise SocialProviderError(
                f"Instagram rejected the credentials while trying to {action}: {message}",
                reauth=True,
            )
        retryable = response.status_code >= 500 or "(4)" in message or "(17)" in message or "(32)" in message
        raise SocialProviderError(f"Failed to {action}: {message}", retryable=retryable)


def _to_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
