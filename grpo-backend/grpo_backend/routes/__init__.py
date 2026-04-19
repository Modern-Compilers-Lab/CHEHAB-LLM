"""API route modules.

Each module registers an ``APIRouter`` that ``main`` mounts under either the
root path (``/health``, ``/readiness``) or the configured API prefix (e.g.
``/v1/predict``).
"""
