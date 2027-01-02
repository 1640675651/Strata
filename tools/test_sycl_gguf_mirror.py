"""CPU-only GGUF mirror test. Run with Python 3 and x64 MSVC (Windows) or c++ (Linux)."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ENGINE = Path(__file__).resolve().parents[1] / "engine"
SYCL = ENGINE / "sycl"
WINDOWS = sys.platform == "win32"
COMPILER = "cl.exe" if WINDOWS else "c++"


def write_fixture(folder):
    # Compile the host-side definitions verbatim. The fixture replaces the GPU
    # allocator and the model layout, so it needs neither oneAPI nor a model.
    header = (SYCL / "include/strata/core/gguf_expert_source.hpp").read_text(encoding="utf-8")
    source = (SYCL / "src/core/gguf_expert_source.cpp").read_text(encoding="utf-8")
    start = source.index("namespace {")
    worker = source[start:source.index("GgufExpertSource::~GgufExpertSource", start)]
    start = header.index("class ReadBatch {")
    batch = header[start:header.index("int64_t reads() const", start)]
    start = source.index("int64_t GgufExpertSource::mirror(")
    methods = source[start:source.index("\nnamespace {", start)]
    for name, code in (("worker", worker), ("batch", batch), ("methods", methods)):
        (folder / (name + ".inc")).write_text(code, encoding="utf-8")


@unittest.skipUnless(sys.platform in ("win32", "linux") and shutil.which(COMPILER),
                     "requires an x64 MSVC developer shell on Windows or c++ on Linux")
class GgufMirror(unittest.TestCase):
    def test_mirror(self):
        with tempfile.TemporaryDirectory(prefix="strata-mirror-") as tmp:
            folder = Path(tmp)
            write_fixture(folder)
            test = str(SYCL / "tools/gguf_mirror_test.cpp")
            include = str(ENGINE / "include")
            if WINDOWS:
                exe = folder / "gguf_mirror_test.exe"
                cmd = [COMPILER, "/nologo", "/std:c++17", "/O2", "/MD", "/utf-8", "/EHsc",
                       "/I" + include, "/I" + tmp, test]
            else:
                exe = folder / "gguf_mirror_test"
                cmd = [COMPILER, "-std=c++17", "-O2", "-pthread", "-I", include, "-I", tmp,
                       test, "-o", str(exe)]
            subprocess.run(cmd, cwd=folder, check=True, timeout=120)
            subprocess.run([str(exe)], cwd=folder, check=True, timeout=45)


if __name__ == "__main__":
    unittest.main()
