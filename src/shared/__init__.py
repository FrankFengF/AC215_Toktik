"""Shared code used by every ScriptCue container.

- schemas.py   : pydantic models for Brief, Script, PreferencePair, Manifest (plan 3.5)
- io_utils.py  : read/write helpers that work on ./data (local) or gs:// (gcs)
- manifest.py  : build / write / read the manifest.json each stage outputs

Containers copy this folder next to their own code (see each Dockerfile), so
`from shared.schemas import Brief` works the same locally, in tests and in Docker.
"""
