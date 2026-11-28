import os
from glob import glob
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import find_packages, setup

package_name = "src"
version = "0.1.0"


def get_extensions():
    ext_modules = []

    extra_compile_args = ["-std=c++17"]
    if os.getenv("DEBUG_BUILD", None):
        extra_compile_args += ["-O0", "-g", "-UNDEBUG"]
    else:
        extra_compile_args += ["-O3"]

    ext_modules.append(
        Pybind11Extension(
            name=f"{package_name}.ans",
            sources=glob(f"{package_name}/core/cpp_exts/rans/*.cpp"),
            language="c++",
            include_dirs=[f"{package_name}/core/cpp_exts/rans"],
            extra_compile_args=extra_compile_args,
        )
    )

    ext_modules.append(
        Pybind11Extension(
            name=f"{package_name}._CXX",
            sources=glob(f"{package_name}/core/cpp_exts/ops/*.cpp"),
            language="c++",
            extra_compile_args=extra_compile_args,
        )
    )

    return ext_modules


setup(
    name="unidc",
    version=version,
    python_requires=">=3.10",
    packages=find_packages(include=[package_name, f"{package_name}.*"]),
    ext_modules=get_extensions(),
    cmdclass={"build_ext": build_ext},
)
