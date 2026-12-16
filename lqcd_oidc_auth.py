# OIDC Server side authentication for LQCD MCP servers
import httpx
import requests
import os
import json
import time
import globus_sdk
from typing import Any
from fastapi import FastAPI, Request, HTTPException, Body
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import JSONResponse

# lqcd logger
from lqcd_logger import lqcd_logger

# import common data models
from common_data import OIDCAuthInfo

# Global authentication information
__auth_info: OIDCAuthInfo | None = None


def get_oidc_auth_info() -> OIDCAuthInfo | None:
    """Return the loaded OIDCAuthInfo configuration (or None if not loaded)."""
    return __auth_info


# Read a json file pointed by en env variable
# to get authentication information and convert to OIDCAuthInfo
def read_oidc_auth_info():
    global __auth_info
    file_path = os.getenv("LQCDMCP_OIDC_INFO_FILE", None)
    if file_path is None:
        lqcd_logger.error("Error: LQCDMCP_OIDC_INFO_FILE is not set.")
        __auth_info = None
        return

    try:
        with open(file_path, "r") as f:
            auth_info = json.load(f)
    except FileNotFoundError:
        lqcd_logger.error(f"Error: The file '{file_path}' was not found.")
        __auth_info = None
        return
    except IOError as e:
        lqcd_logger.error(f"Error reading file: {e}")
        __auth_info = None
        return

    # Allow environment variables to populate or override missing credentials
    if not auth_info.get("client_id") and os.getenv("GLOBUS_CLIENT_ID"):
        auth_info["client_id"] = os.getenv("GLOBUS_CLIENT_ID")
    if not auth_info.get("globus_rs_id") and os.getenv("GLOBUS_RS_ID"):
        auth_info["globus_rs_id"] = os.getenv("GLOBUS_RS_ID")
    if not auth_info.get("globus_rs_secret") and os.getenv("GLOBUS_RS_SECRET"):
        auth_info["globus_rs_secret"] = os.getenv("GLOBUS_RS_SECRET")

    # If scope contains {GLOBUS_RS_ID}, substitute with actual globus_rs_id
    if auth_info.get("globus_rs_id") and "{GLOBUS_RS_ID}" in auth_info.get("scope", ""):
        auth_info["scope"] = auth_info["scope"].replace("{GLOBUS_RS_ID}", auth_info["globus_rs_id"])

    try:
        info: OIDCAuthInfo = OIDCAuthInfo(**auth_info)
    except ValueError as e:
        lqcd_logger.error(f"Error parsing JSON: {e}")
        __auth_info = None
        return

    # Finally set the global auth info
    __auth_info = info
    lqcd_logger.info("OIDC authentication information loaded successfully.")


# Load user account mapping from a JSON file
__user_account_mapping: dict[str, Any] = {}
__user_account_mapping_mtime: float = 0.0


def load_user_account_mapping(force: bool = False):
    global __user_account_mapping, __user_account_mapping_mtime
    file_path = os.getenv("LQCDMCP_USERID_MAP_FILE", None)
    if file_path is None:
        lqcd_logger.error("Error: LQCDMCP_USERID_MAP_FILE is not set.")
        return {}

    try:
        current_mtime = os.path.getmtime(file_path)
        if not force and current_mtime == __user_account_mapping_mtime and __user_account_mapping:
            return __user_account_mapping

        with open(file_path, "r") as f:
            __user_account_mapping = json.load(f)
            __user_account_mapping_mtime = current_mtime
            lqcd_logger.info(f"User account mapping loaded/reloaded from '{file_path}' (mtime: {current_mtime}).")
    except Exception as e:
        lqcd_logger.error(f"Error loading user account mapping: {e}")
        return {}
    return __user_account_mapping


# Look up local account by user id (supports both old string format and new dict format)
def get_local_account(user_id: str) -> str | None:
    load_user_account_mapping()
    val = __user_account_mapping.get(user_id, None)
    if isinstance(val, dict):
        return val.get("account", None)
    elif isinstance(val, str):
        return val
    return None


# Check if user has MCP launch privilege
def can_user_launch_mcp(user_id: str) -> bool:
    """Check whether user identity (e.g. email) or local account has MCP launch permission."""
    load_user_account_mapping()
    val = __user_account_mapping.get(user_id, None)
    if isinstance(val, dict):
        return bool(val.get("mcp", False))
    elif isinstance(val, str):
        return False

    # Also check if user_id passed is already the local account name
    for _, config in __user_account_mapping.items():
        if isinstance(config, dict) and config.get("account") == user_id:
            return bool(config.get("mcp", False))

    return False


def extract_globus_session_assurance(introspect_data: Any) -> dict[str, Any]:
    """
    Extract sanitized MFA, High Assurance, IdP, and auth_time assertions from a
    Globus RS token introspection response (include='identity_set_detail,session_info').
    """
    data = _as_dict(introspect_data)
    session_info = _as_dict(data.get("session_info"))
    authentications = _as_dict(session_info.get("authentications"))

    # Map identity_id -> identity metadata from identity_set_detail for readable logging
    id_detail_map: dict[str, dict[str, Any]] = {}
    identity_set_detail = data.get("identity_set_detail")
    if isinstance(identity_set_detail, list):
        for item in identity_set_detail:
            if isinstance(item, dict) and item.get("sub"):
                id_detail_map[str(item["sub"])] = item

    now = time.time()
    parsed_auths: list[dict[str, Any]] = []
    idp_domains: set[str] = set()
    latest_auth_time: int | None = None

    for identity_id, raw_auth in authentications.items():
        if not isinstance(raw_auth, dict):
            continue
        detail = id_detail_map.get(str(identity_id), {})
        username = (
            detail.get("username")
            or raw_auth.get("username")
            or raw_auth.get("email")
            or ""
        )
        if "@" in username:
            idp_domains.add(username.rsplit("@", 1)[1].lower())

        acr_raw = raw_auth.get("acr")
        amr_raw = raw_auth.get("amr")
        if isinstance(amr_raw, (list, tuple)):
            amr_list = [str(v) for v in amr_raw if v is not None]
        elif isinstance(amr_raw, str) and amr_raw.strip():
            amr_list = [amr_raw.strip()]
        else:
            amr_list = []

        acr_str = str(acr_raw).strip() if acr_raw is not None else ""
        high_assurance = bool(raw_auth.get("high_assurance", False))

        # REFEDS MFA (e.g. https://refeds.org/profile/mfa), AMR "mfa", or HA flag
        mfa_asserted = (
            high_assurance
            or any(v.lower() == "mfa" for v in amr_list)
            or ("mfa" in acr_str.lower())
        )

        auth_time_val = raw_auth.get("auth_time")
        auth_time_int: int | None = None
        age_seconds: int | None = None
        if isinstance(auth_time_val, (int, float)) and not isinstance(auth_time_val, bool):
            auth_time_int = int(auth_time_val)
            age_seconds = max(0, int(now - auth_time_int))
            if latest_auth_time is None or auth_time_int > latest_auth_time:
                latest_auth_time = auth_time_int

        parsed_auths.append(
            {
                "identity_id": str(identity_id),
                "username": username or None,
                "idp": raw_auth.get("idp") or detail.get("identity_provider"),
                "idp_name": detail.get("identity_provider_display_name"),
                "acr": acr_str or None,
                "amr": amr_list,
                "high_assurance": high_assurance,
                "mfa_asserted": mfa_asserted,
                "auth_time": auth_time_int,
                "age_seconds": age_seconds,
            }
        )

    return {
        "session_id": session_info.get("session_id"),
        "mfa_asserted": any(a["mfa_asserted"] for a in parsed_auths),
        "high_assurance": any(a["high_assurance"] for a in parsed_auths),
        "latest_auth_time": latest_auth_time,
        "auth_age_seconds": (
            max(0, int(now - latest_auth_time))
            if latest_auth_time is not None
            else None
        ),
        "idp_domains": sorted(idp_domains),
        "authentications": parsed_auths,
    }


def validate_globus_rs_token(token: str) -> tuple[bool, dict | None]:
    """
    Validates a Globus token using Resource Server (RS) Introspection.
    Returns (True, user_info) if valid, or (False, error_dict) if invalid/not configured.
    """
    if __auth_info is None:
        return False, None
    rs_id = __auth_info.globus_rs_id
    rs_secret = __auth_info.globus_rs_secret
    scope_suffix = __auth_info.globus_rs_scope_suffix
    
    if not rs_id or not rs_secret:
        lqcd_logger.info("Globus RS ID or Secret is not set.")
        return False, None

    try:
        client = globus_sdk.ConfidentialAppAuthClient(rs_id, rs_secret)

        introspect = client.oauth2_token_introspect(
            token, include="identity_set_detail,session_info"
        )

        if not introspect.get("active"):
            lqcd_logger.warning("Globus RS token is not active")
            return False, {"message": "Globus RS token is inactive"}

        exp = introspect.get("exp")
        if exp and time.time() >= exp:
            lqcd_logger.warning("Globus RS token has expired")
            return False, {"message": "Globus RS token has expired"}

        nbf = introspect.get("nbf")
        # Allow 60 seconds leeway for clock skew between servers
        if nbf and (time.time() + 60) < nbf:
            lqcd_logger.warning("Globus RS token not yet valid")
            return False, {"message": "Globus RS token not yet valid"}

        token_scopes = introspect.get("scope", "").split()
        expected_scope = f"https://auth.globus.org/scopes/{rs_id}/{scope_suffix}" if scope_suffix else None
        if expected_scope and expected_scope not in token_scopes:
            lqcd_logger.warning(
                f"Globus RS token missing required scope: {expected_scope}"
            )
            return False, {"message": f"Token missing scope: {expected_scope}"}

        # Extract user identity & IdP session assurance assertions (MFA, ACR/AMR, HA, auth_time)
        introspect_data = getattr(introspect, "data", introspect)
        session_assurance = extract_globus_session_assurance(introspect_data)

        user_identity = introspect.get("username")
        session_info = introspect.get("session_info", {})
        authentications = session_info.get("authentications", {})
        if not user_identity and authentications:
            first_auth = next(iter(authentications.values()), {})
            user_identity = first_auth.get("email") or first_auth.get("username")
        if not user_identity:
            user_identity = introspect.get("sub")

        lqcd_logger.info(
            "Globus session assurance for '%s': mfa_asserted=%s, high_assurance=%s, "
            "auth_age_s=%s, idp_domains=%s, authentications=%s",
            user_identity or "unknown",
            session_assurance["mfa_asserted"],
            session_assurance["high_assurance"],
            session_assurance["auth_age_seconds"],
            session_assurance["idp_domains"],
            session_assurance["authentications"],
        )

        # Optional server-side MFA / freshness / IdP domain policy enforcement
        require_mfa = os.getenv("GLOBUS_REQUIRE_MFA", "false").strip().lower() == "true"
        max_auth_age = int(os.getenv("GLOBUS_MAX_AUTH_AGE_SECONDS", "0") or "0")
        allowed_domains_raw = os.getenv("GLOBUS_ALLOWED_IDP_DOMAINS", "").strip()
        allowed_domains = {
            d.strip().lower() for d in allowed_domains_raw.split(",") if d.strip()
        }

        if require_mfa and not session_assurance["mfa_asserted"]:
            msg = (
                f"MFA required: Globus session for '{user_identity}' did not assert MFA "
                f"(authentications={session_assurance['authentications']})."
            )
            lqcd_logger.warning(f"SECURITY ALERT: {msg}")
            return False, {
                "policy_rejected": True,
                "message": "Multi-factor authentication (MFA) is required. Please re-authenticate with an MFA-enabled IdP.",
                "session_assurance": session_assurance,
            }

        if max_auth_age > 0:
            age = session_assurance["auth_age_seconds"]
            if age is None or age > max_auth_age:
                msg = (
                    f"Session freshness required: Globus auth_age_seconds={age} exceeds "
                    f"GLOBUS_MAX_AUTH_AGE_SECONDS={max_auth_age} for '{user_identity}'."
                )
                lqcd_logger.warning(f"SECURITY ALERT: {msg}")
                return False, {
                    "policy_rejected": True,
                    "message": f"Your login session is too old (max {max_auth_age}s). Please sign in again.",
                    "session_assurance": session_assurance,
                }

        if allowed_domains:
            observed_domains = set(session_assurance["idp_domains"])
            if not (observed_domains & allowed_domains):
                msg = (
                    f"IdP domain policy rejected '{user_identity}': observed={sorted(observed_domains)}, "
                    f"allowed={sorted(allowed_domains)}."
                )
                lqcd_logger.warning(f"SECURITY ALERT: {msg}")
                return False, {
                    "policy_rejected": True,
                    "message": "Your Globus session did not authenticate through an allowed institutional IdP.",
                    "session_assurance": session_assurance,
                }

        if user_identity:
            user_info = {
                "username": user_identity,
                "email": user_identity if "@" in user_identity else None,
                "sub": introspect.get("sub"),
                "preferred_username": user_identity,
                "globus_introspect": introspect_data,
                "session_assurance": session_assurance,
            }
            lqcd_logger.info(f"Globus RS Token is valid for identity: {user_identity}")
            return True, user_info

        return False, {"message": "Could not identify Globus user from token"}
    except Exception as e:
        lqcd_logger.warning(f"Globus RS Introspection error: {e}")
        return False, None


# Helper function to validate OIDC or Globus RS token
def validate_authorized_token(token: str):
    """
    Validates an OIDC token by trying Globus RS Introspection first (if configured),
    falling back to OIDC userinfo verification.

    Args:
        token (str): The token to validate.

    Returns:
        tuple[bool, dict | None]: (is_valid, user_data_or_error_info)
    """
    token = token.strip()
    if token.startswith("Bearer "):
        token = token[len("Bearer ") :].strip()

    # 1. Try Globus RS Introspection if configured
    is_rs_valid, rs_user_info = validate_globus_rs_token(token)
    if is_rs_valid and rs_user_info:
        return True, rs_user_info
    if isinstance(rs_user_info, dict) and rs_user_info.get("policy_rejected"):
        return False, rs_user_info

    # 2. Fall back to standard OIDC UserInfo validation
    if __auth_info is None:
        lqcd_logger.error("OIDC authentication information is not loaded.")
        return False, {"message": "OIDC auth info not loaded"}

    # Use a simple, low-permission endpoint like 'user' or 'octocat'
    url = __auth_info.token_verify_url

    headers = {
        "Authorization": f"Bearer {token}",  # Use Bearer for fine-grained PATs and JWTs
        "User-Agent": "jlab-lqcd-mcp-proxy/1.0",
    }

    try:
        response = requests.get(url, headers=headers)

        if response.status_code == 200:
            lqcd_logger.debug(f"UserInfo Response: {response.text}")
            lqcd_logger.info("Token is valid and active.")
            return True, response.json()
        elif response.status_code == 401:
            lqcd_error_msg = response.json().get("message", "Unauthorized") if response.headers.get("content-type", "").startswith("application/json") else response.text
            lqcd_logger.error(
                f"Token is invalid or expired: {lqcd_error_msg}"
            )
            return False, response.json() if response.headers.get("content-type", "").startswith("application/json") else {"message": response.text}
        elif response.status_code == 403:
            # A 403 can mean insufficient scope or rate limiting
            message = response.json().get("message", "Forbidden") if response.headers.get("content-type", "").startswith("application/json") else response.text
            lqcd_logger.error(
                f"Token is valid but lacks sufficient permissions or is rate-limited: {message}"
            )
            return False, response.json() if response.headers.get("content-type", "").startswith("application/json") else {"message": response.text}
        else:
            lqcd_logger.error(
                f"An unexpected error occurred. Status code: {response.status_code}, Message: {response.text}"
            )
            return False, {
                "status_code": response.status_code,
                "message": response.text,
            }

    except requests.exceptions.RequestException as e:
        lqcd_logger.error(f"A connection error occurred: {e}")
        return False, None


def _as_dict(val: Any) -> dict:
    """Safely extracts a dictionary from a dict or an object with a .data attribute (like GlobusHTTPResponse)."""
    if isinstance(val, dict):
        return val
    if hasattr(val, "data"):
        data = getattr(val, "data")
        if isinstance(data, dict):
            return data
    return {}


def map_user_info_to_account(user_info: dict) -> str | None:
    """
    Maps user identity info (from OIDC UserInfo or Globus introspection) to a local Linux account.
    Checks primary identity fields as well as all linked Globus identities and session authentications.
    """
    candidate_keys: list[str] = []

    def add_candidate(val: Any) -> None:
        if isinstance(val, str) and val.strip() and val.strip() not in candidate_keys:
            candidate_keys.append(val.strip())

    # 1. Primary candidate keys from user_info
    for key in ("username", "email", "preferred_username", "sub", "login"):
        add_candidate(user_info.get(key))

    # 2. Add all linked identities and session authentications from Globus introspection
    introspect_raw = user_info.get("globus_introspect", user_info)
    introspect = _as_dict(introspect_raw)

    session_info = _as_dict(introspect.get("session_info"))
    authentications = _as_dict(session_info.get("authentications"))
    for auth_detail in authentications.values():
        if isinstance(auth_detail, dict):
            for key in ("username", "email", "sub"):
                add_candidate(auth_detail.get(key))

    identity_set_detail = introspect.get("identity_set_detail")
    if isinstance(identity_set_detail, list):
        for item in identity_set_detail:
            if isinstance(item, dict):
                for key in ("username", "email", "sub"):
                    add_candidate(item.get(key))

    # 3. Check each candidate key against the mapping file
    for key in candidate_keys:
        lqcd_logger.debug(f"Checking candidate key in user_info: {key}")
        account = get_local_account(key)
        if account:
            lqcd_logger.info(f"Mapped token identity '{key}' to local account '{account}'.")
            return account
        else:
            lqcd_logger.debug(f"No local account found for candidate key: {key}")

    lqcd_logger.warning(
        f"Token is valid but no candidate identity matched user mapping. Checked: {candidate_keys}"
    )
    return None


def validate_and_map_user_token(token: str) -> str | None:
    """
    Validates token via Globus RS Introspection or OIDC UserInfo,
    and returns the mapped local Linux account username.
    Checks primary identity as well as any linked Globus identities.
    """
    valid, user_info = validate_authorized_token(token)
    if not valid or not isinstance(user_info, dict):
        return None

    return map_user_info_to_account(user_info)



# Use fastapi router to define a router to handle authentication here
from fastapi import APIRouter

auth_router = APIRouter()


@auth_router.get("/auth/info")
async def get_auth_flow_info():
    """Returns OIDC settings including the flow type to guide the client."""
    if __auth_info is None:
        raise HTTPException(status_code=500, detail="OIDC is not loaded")

    flow_type = (
        "auth_code" if not __auth_info.device_authorization_url else "device_code"
    )
    request_mfa = (
        os.getenv("GLOBUS_REQUEST_MFA", "").strip().lower() == "true"
        or os.getenv("GLOBUS_REQUIRE_MFA", "false").strip().lower() == "true"
    )
    required_domain = (
        os.getenv("GLOBUS_SESSION_REQUIRED_DOMAIN", "").strip()
        or os.getenv("GLOBUS_ALLOWED_IDP_DOMAINS", "").strip()
    )
    return {
        "provider": __auth_info.provider,
        "flow_type": flow_type,
        "authorization_url": __auth_info.authorization_url,
        "redirect_uri": __auth_info.redirect_uri,
        "client_id": __auth_info.client_id,
        "scope": __auth_info.scope,
        "globus_rs_id": __auth_info.globus_rs_id,
        "globus_rs_scope_suffix": __auth_info.globus_rs_scope_suffix,
        "request_mfa": request_mfa,
        "session_required_single_domain": required_domain,
    }


@auth_router.post("/auth/code-exchange")
async def exchange_auth_code(code: str, code_verifier: str | None = None):
    """Exchanges an authorization code for an OIDC token with optional PKCE verification."""
    if __auth_info is None:
        raise HTTPException(status_code=500, detail="OIDC is not loaded")

    async with httpx.AsyncClient() as client:
        data = {
            "client_id": __auth_info.client_id,
            "code": code,
            "grant_type": "authorization_code",
            "redirect_uri": __auth_info.redirect_uri
            or "https://auth.globus.org/v2/web/auth-code",
        }
        if __auth_info.client_secret:
            data["client_secret"] = __auth_info.client_secret
        if code_verifier:
            data["code_verifier"] = code_verifier

        resp = await client.post(
            __auth_info.token_url,
            data=data,
            headers={"Accept": "application/json"},
        )
        return resp.json()


@auth_router.post("/auth/device-code")
async def start_auth_device_flow():
    """Step 1: Proxy requests verification codes from OIDC provider."""
    if __auth_info is None:
        raise HTTPException(status_code=500, detail="OIDC is not loaded")
    if not __auth_info.device_authorization_url:
        raise HTTPException(
            status_code=400, detail="Device flow not supported for this provider"
        )

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            __auth_info.device_authorization_url,
            data={
                "client_id": __auth_info.client_id,
                "client_secret": __auth_info.client_secret,
                "scope": __auth_info.scope,
            },
            headers={"Accept": "application/json"},
        )
        return resp.json()


@auth_router.post("/auth/poll")
async def poll_auth_token(device_code: str):
    if __auth_info is None:
        raise HTTPException(status_code=500, detail="OIDC is not loaded")
    if not __auth_info.device_authorization_url:
        raise HTTPException(
            status_code=400, detail="Device flow not supported for this provider"
        )

    """Step 2: Proxy polls OIDC provider for the access token using its Secret."""
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            __auth_info.token_url,
            data={
                "client_id": __auth_info.client_id,
                "client_secret": __auth_info.client_secret,
                "device_code": device_code,
                "grant_type": __auth_info.grant_type,
            },
            headers={"Accept": "application/json"},
        )
        return resp.json()


@auth_router.post("/auth/introspect")
async def introspect_token(token: str = Body(..., embed=True)):
    """Validates token, retrieves user identity and expiration details."""
    if __auth_info is None:
        raise HTTPException(status_code=500, detail="OIDC is not loaded")

    # 1. Use the existing validate_authorized_token to verify the token and get identity details
    valid, user_info = validate_authorized_token(token)
    if not valid:
        return {"active": False}

    response_data: dict[str, Any] = {"active": True}
    if isinstance(user_info, dict):
        response_data.update(user_info)

    # 2. For providers supporting standard introspection (Globus, CILogon),
    # query their introspection endpoint to get expiration, scope, etc.
    provider = __auth_info.provider.lower()
    if provider in ("globus", "cilogon"):
        if provider == "globus":
            introspect_url = "https://auth.globus.org/v2/oauth2/token/introspect"
        else:
            introspect_url = "https://cilogon.org/oauth2/introspect"

        async with httpx.AsyncClient() as client:
            data = {
                "token": token,
                "client_id": __auth_info.client_id,
            }
            if __auth_info.client_secret:
                data["client_secret"] = __auth_info.client_secret

            try:
                headers = {"Accept": "application/json"}
                if __auth_info.client_id and __auth_info.client_secret:
                    import base64
                    creds = f"{__auth_info.client_id}:{__auth_info.client_secret}"
                    encoded_creds = base64.b64encode(creds.encode("utf-8")).decode("utf-8")
                    headers["Authorization"] = f"Basic {encoded_creds}"

                resp = await client.post(
                    introspect_url,
                    data=data,
                    headers=headers,
                    timeout=10.0
                )
                if resp.status_code == 200:
                    intro_data = resp.json()
                    # Merge introspection fields (exp, iat, scope, etc.)
                    for key in ("exp", "iat", "scope", "client_id", "iss", "sub"):
                        if key in intro_data:
                            response_data[key] = intro_data[key]
            except Exception as e:
                lqcd_logger.warning(f"Failed to query provider introspection endpoint: {e}")

    return response_data


@auth_router.get("/auth/whoami")
async def auth_whoami(request: Request):
    """
    Read-only authenticated endpoint returning the verified OIDC/Globus identity
    and its mapped local Slurm account for the presented Bearer token.
    Replaces the removed `validate_user` MCP tool for CLI client verification.
    """
    auth_header = request.headers.get("authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Authorization header with Bearer token is required.",
        )

    token = auth_header[len("Bearer ") :].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Empty Bearer token.")

    valid, user_info = validate_authorized_token(token)
    if not valid or not isinstance(user_info, dict):
        detail_msg = (
            user_info.get("message")
            if isinstance(user_info, dict) and user_info.get("policy_rejected")
            else "Invalid or expired Bearer token."
        )
        raise HTTPException(
            status_code=401,
            detail=detail_msg,
        )

    user_login = (
        user_info.get("email")
        or user_info.get("preferred_username")
        or user_info.get("sub")
        or user_info.get("login")
        or "unknown"
    )
    local_account = map_user_info_to_account(user_info)
    if local_account is None and user_login != "unknown":
        local_account = get_local_account(user_login)

    allow_mcp = can_user_launch_mcp(user_login) or (
        can_user_launch_mcp(local_account) if local_account else False
    )
    resp_payload: dict[str, Any] = {
        "user_id": user_login,
        "user_account": local_account,
        "allow_mcp": allow_mcp,
    }
    if user_info.get("session_assurance") is not None:
        resp_payload["session_assurance"] = user_info["session_assurance"]
    return resp_payload
