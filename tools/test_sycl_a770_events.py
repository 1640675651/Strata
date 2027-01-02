"""Run with Python unittest. No SYCL SDK, Level Zero loader or GPU required."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
SYCL = HERE.parent / 'engine' / 'sycl'
CORE = SYCL / 'src' / 'core'
SOURCE = SYCL / 'tools' / 'a770_events_test.cpp'


@unittest.skipUnless(shutil.which('cl' if os.name == 'nt' else 'c++'),
                     "requires an x64 MSVC developer shell on Windows or c++ on Linux")
class A770EventsTests(unittest.TestCase):
    def check_events(self, enabled):
        with tempfile.TemporaryDirectory(prefix="strata-events-") as tmp:
            folder = Path(tmp)
            for include in ['sycl/sycl.hpp', 'sycl/ext/oneapi/backend/level_zero.hpp',
                            'level_zero/ze_api.h']:
                stub = folder / include
                stub.parent.mkdir(parents=True, exist_ok=True)
                stub.touch()
            exe = folder / ('test.exe' if os.name == 'nt' else 'test')
            define = ['-DSTRATA_SYCL_A770_EVENTS=1'] if enabled else []
            options = [*define, '-I'+str(folder), '-I'+str(CORE), str(SOURCE)]
            if os.name == 'nt':
                command = ['cl', '/nologo', '/EHsc', '/std:c++17', '/Fe:'+str(exe), *options]
            else:
                command = ['c++', '-std=c++17', '-pthread', '-o', str(exe), *options]
            subprocess.run(command, cwd=folder, check=True, timeout=45)
            subprocess.run([str(exe)], cwd=folder, check=True, timeout=10)

    def test_event_protocol(self):
        self.check_events(True)

    def test_build_without_callbacks(self):
        self.check_events(False)


if __name__ == '__main__':
    unittest.main()
