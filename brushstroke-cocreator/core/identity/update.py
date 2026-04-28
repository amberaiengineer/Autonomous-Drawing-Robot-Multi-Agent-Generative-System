from core.state.identity import IdentityState


def update_identity(identity: IdentityState, tag: str) -> IdentityState:
    tags = set(identity.style_tags)
    tags.add(tag)
    identity.style_tags = sorted(tags)
    return identity
