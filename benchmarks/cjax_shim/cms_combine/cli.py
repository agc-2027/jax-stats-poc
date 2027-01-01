from . import LIB, link_library


def runtime_environment():
    prefix = link_library()
    return {"ROOT_INCLUDE_PATH": str(prefix / "include"), "LD_LIBRARY_PATH": f"{LIB}:{prefix / 'lib'}"}
