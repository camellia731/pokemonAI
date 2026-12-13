"""Verify the selected Modal workspace before Cycle 03 may use it."""
import asyncio
import os
import sys


OLD_WORKSPACE = 'camelliam821'
CREDENTIAL_ENV = ('MODAL_TOKEN_ID', 'MODAL_TOKEN_SECRET', 'MODAL_OAUTH_REFRESH_TOKEN',
                  'MODAL_OAUTH_CLIENT_ID', 'MODAL_OAUTH_JWT_KEY')


def select(profile, expected=None):
    if not profile or profile.casefold() in ('default', OLD_WORKSPACE):
        raise ValueError('Specify a separate named Modal profile for Cycle 03.')
    if expected and expected.casefold() == OLD_WORKSPACE:
        raise ValueError('Cycle 03 cannot use the previous workspace.')
    if any(os.environ.get(key) for key in CREDENTIAL_ENV):
        raise ValueError('Run in a process without credential environment overrides; use the named profile.')
    os.environ['MODAL_PROFILE'] = profile


def verify(profile, expected=None):
    select(profile, expected)
    from google.protobuf.empty_pb2 import Empty
    from modal import config
    from modal.client import _Client

    if profile != config._profile or profile not in config.config_profiles():
        raise ValueError(f'Modal profile {profile!r} is unavailable. Authenticate that profile first.')

    async def lookup():
        # The same workspace-name RPC used by Modal's profile list, scoped to one profile.
        client = await _Client.from_env()
        response = await client._stub.WorkspaceNameLookup(Empty(), retry=None, timeout=10)
        return response.username

    workspace = asyncio.run(lookup())
    if not workspace or workspace.casefold() == OLD_WORKSPACE or (expected and workspace != expected):
        raise ValueError(f'Refusing Cycle 03 for active workspace {workspace!r}, expected {expected!r}.')
    return workspace


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--inspect':
        print('Cycle 03 verified workspace:', verify(sys.argv[2]), flush=True)
        raise SystemExit(0)
    if len(sys.argv) != 3 or not sys.argv[2]:
        raise SystemExit('Deploy with manage.py deploy --profile PROFILE --workspace WORKSPACE.')
    print('Cycle 03 verified workspace:', verify(sys.argv[1], sys.argv[2]), flush=True)
