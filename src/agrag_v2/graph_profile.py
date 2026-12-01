"""The packaged, byte-identical ADR-013 profile."""
from importlib.resources import files
from hashlib import sha256

from .contracts import strict_json

PROFILE_BYTES = files("agrag_v2").joinpath("graph-local-v2-profile.json").read_bytes()
PROFILE_SHA256 = sha256(PROFILE_BYTES).hexdigest()
PROFILE = strict_json(PROFILE_BYTES)
