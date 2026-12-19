import uuid
from datetime import datetime


def _generate_id() -> str:
    """Generate an ID string using the current global ID factory."""
    return uuid.uuid4().hex

def _generate_timestamp() -> str:
    """Generate a timestamp string using the current global
    timestamp factory."""
    return datetime.now().isoformat()