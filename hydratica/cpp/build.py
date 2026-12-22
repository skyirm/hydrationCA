"""Build the C++/Cython kernel.

    python -m hydratica.cpp.build            # build in place (hydratica/cpp/*.pyd)
    pip install -e .                          # editable install, also builds the kernel

Compiler: MSVC if cl.exe is on PATH, otherwise MinGW g++ (--compiler=mingw32).  Two MinGW
patches are applied: distutils adds ucrt/vcruntime import libs that msvcrt-based MinGW lacks,
and <random> drags in libwinpthread-1.dll, which Python >= 3.8 does not resolve via PATH (it
does search the directory of the extension), so the DLL is copied next to the .pyd.
Set HYDRATICA_NO_CPP=1 to skip the kernel (the NumPy engine is used instead).
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))   # project root (contains pyproject.toml)


def cpp_enabled():
    return os.environ.get("HYDRATICA_NO_CPP", "") not in ("1", "true", "yes")


def _mingw_requested(argv):
    if any(a == "--compiler=mingw32" for a in argv):
        return True
    if any(a.startswith("--compiler") for a in argv):
        return False
    return shutil.which("cl") is None and shutil.which("g++") is not None


def make_extension():
    """The Extension, with the source path relative to the cwd (setuptools' wheel and
    editable builds refuse absolute paths), so call from the project root."""
    import numpy
    from setuptools import Extension
    mingw = _mingw_requested(sys.argv[1:])
    comp = ["-O3", "-std=c++17", "-DMS_WIN64"] if mingw else ["/O2", "/std:c++17", "/EHsc", "/bigobj"]
    link = ["-std=c++17", "-static-libgcc", "-static-libstdc++"] if mingw else []
    return Extension(
        "hydratica_core",
        [os.path.relpath(os.path.join(HERE, "hydratica_core.pyx"), os.getcwd())],
        language="c++",
        include_dirs=[numpy.get_include(), HERE],
        extra_compile_args=comp,
        extra_link_args=link,
    )


def copy_mingw_dll(dest_dir):
    """Put libwinpthread-1.dll next to the extension (MinGW builds only)."""
    gpp = shutil.which("g++")
    dll = os.path.join(os.path.dirname(gpp), "libwinpthread-1.dll") if gpp else None
    if dll and os.path.exists(dll) and os.path.isdir(dest_dir):
        shutil.copy(dll, dest_dir)
        print("copied", dll, "->")


def make_build_ext():
    from distutils.cygwinccompiler import Mingw32CCompiler
    from setuptools.command.build_ext import build_ext as _build_ext

    class build_ext(_build_ext):
        def build_extensions(self):
            if isinstance(self.compiler, Mingw32CCompiler):   # msvcrt-based MinGW has no ucrt
                self.compiler.dll_libraries = [l for l in self.compiler.dll_libraries if l.startswith("python")]
            super().build_extensions()

        def run(self):
            super().run()
            if isinstance(getattr(self, "compiler", None), Mingw32CCompiler):
                for ext in self.extensions:
                    target = self.get_ext_fullpath(ext.name)
                    if os.path.exists(target):
                        copy_mingw_dll(os.path.dirname(target))

    return build_ext


def setup_kwargs():
    """Keyword arguments for setuptools.setup(); call from the project root."""
    if not cpp_enabled():
        print("HYDRATICA_NO_CPP set: building without the C++ kernel (NumPy engine only)")
        return {}
    from Cython.Build import cythonize
    kwargs = dict(ext_modules=cythonize([make_extension()], language_level=3),
                  cmdclass={"build_ext": make_build_ext()})
    # no MSVC on this machine but a MinGW g++: select the mingw32 compiler for build_ext
    if os.name == "nt" and not any(a.startswith("--compiler") for a in sys.argv[1:]) and _mingw_requested(sys.argv[1:]):
        sys.argv += ["build_ext", "--compiler=mingw32"]
    return kwargs


def main(argv=None):
    """python -m hydratica.cpp.build [build_ext options]"""
    from setuptools import setup
    from Cython.Build import cythonize
    argv = list(sys.argv[1:] if argv is None else argv)
    if not cpp_enabled():
        print("HYDRATICA_NO_CPP set: nothing to build")
        return
    os.chdir(ROOT)                                   # so the relative source path resolves
    if not any(a.startswith("--compiler") for a in argv) and shutil.which("cl") is None:
        argv.append("--compiler=mingw32")
    setup(name="hydratica_core", ext_modules=cythonize([make_extension()], language_level=3),
          cmdclass={"build_ext": make_build_ext()},
          script_args=["build_ext", "--build-lib", HERE, "--force"] + argv)   # argv: options of build_ext


if __name__ == "__main__":
    main(sys.argv[1:])
