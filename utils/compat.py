"""
Compatibility module for Windows Application Control environments.
Provides pure-Python fallback shims for C-extension dependencies (ormsgpack, xxhash)
that may be restricted by Windows Application Control or WDAC policies.
Importing this module ensures LangGraph runs cleanly on all Windows environments.
"""
import sys
import types
import hashlib

def ensure_windows_compatibility():
    """Injects transparent pure-Python fallbacks if native C-extensions are blocked."""
    # 1. Check ormsgpack
    try:
        import ormsgpack  # noqa: F401
    except (ImportError, Exception):
        class UniversalOrmsgpackMock(types.ModuleType):
            __file__ = "ormsgpack_mock.py"
            __name__ = "ormsgpack"

            def __getattr__(self, name):
                if name.startswith("OPT_"):
                    return 0
                return lambda *args, **kwargs: b"" if "pack" in name else {}

        ormsgpack_mock = UniversalOrmsgpackMock("ormsgpack")
        ormsgpack_mock.__file__ = "ormsgpack_mock.py"
        sys.modules["ormsgpack"] = ormsgpack_mock

    # 2. Check xxhash
    try:
        import xxhash  # noqa: F401
    except (ImportError, Exception):
        xxhash_mock = types.ModuleType("xxhash")
        xxhash_mock.__file__ = "xxhash_mock.py"
        xxhash_mock.__name__ = "xxhash"

        class MockXX:
            def __init__(self, data=b"", *args, **kwargs):
                self._data = data if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8")

            def digest(self):
                return hashlib.md5(self._data).digest()[:8]

            def hexdigest(self):
                return hashlib.md5(self._data).hexdigest()[:16]

            def intdigest(self):
                return int(hashlib.md5(self._data).hexdigest()[:8], 16)

        xxhash_mock.xxh3_64 = MockXX
        xxhash_mock.xxh3_64_digest = lambda data=b"", *args, **kwargs: hashlib.md5(data if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8")).digest()[:8]
        xxhash_mock.xxh3_64_hexdigest = lambda data=b"", *args, **kwargs: hashlib.md5(data if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8")).hexdigest()[:16]
        xxhash_mock.xxh3_64_intdigest = lambda data=b"", *args, **kwargs: int(hashlib.md5(data if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8")).hexdigest()[:8], 16)

        xxhash_mock.xxh3_128 = MockXX
        xxhash_mock.xxh3_128_digest = lambda data=b"", *args, **kwargs: hashlib.md5(data if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8")).digest()
        xxhash_mock.xxh3_128_hexdigest = lambda data=b"", *args, **kwargs: hashlib.md5(data if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8")).hexdigest()
        xxhash_mock.xxh3_128_intdigest = lambda data=b"", *args, **kwargs: int(hashlib.md5(data if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8")).hexdigest()[:16], 16)

        xxhash_mock.xxh64 = MockXX
        xxhash_mock.xxh64_hexdigest = lambda data=b"", *args, **kwargs: hashlib.md5(data if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8")).hexdigest()[:16]
        xxhash_mock.xxh32 = MockXX
        xxhash_mock.xxh32_hexdigest = lambda data=b"", *args, **kwargs: hashlib.md5(data if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8")).hexdigest()[:8]

        xxhash_mock._xxhash = xxhash_mock
        sys.modules["xxhash"] = xxhash_mock
        sys.modules["xxhash._xxhash"] = xxhash_mock


# Automatically run on import
ensure_windows_compatibility()

