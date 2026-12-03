"""The stream and memory pool of a context are created and destroyed whole, also after a failure."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from compiler.emission.common.resources import read_scoped_runtime

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"
MOCK = r"""
#pragma once
#include <cassert>
#include <cstdint>
using cudaError_t=int;
constexpr int cudaSuccess=0,cudaErrorMemoryAllocation=1,cudaErrorUnknown=3,
    cudaStreamNonBlocking=1,cudaDevAttrMemoryPoolsSupported=1,
    cudaMemAllocationTypePinned=1,cudaMemLocationTypeDevice=1,cudaMemPoolAttrReleaseThreshold=1;
struct Stream {int device;};
struct Pool {int device;uint64_t threshold=0;};
using cudaStream_t=Stream*;
using cudaMemPool_t=Pool*;
struct cudaMemPoolProps {int allocType; struct {int type,id;} location;};
namespace fake {
inline int device=0,streams=0,pools=0,fail_at=0,stage=0;
inline bool supported=true;
inline bool fail(){return fail_at && ++stage==fail_at;}
}
inline int cudaStreamCreateWithFlags(cudaStream_t *out,int) {
    if(fake::fail())return cudaErrorMemoryAllocation;
    *out=new Stream{fake::device};++fake::streams;return 0;
}
inline int cudaStreamDestroy(cudaStream_t stream) {
    assert(stream && stream->device==fake::device);--fake::streams;delete stream;return 0;
}
inline int cudaDeviceGetAttribute(int *out,int,int device) {
    assert(device==fake::device);if(fake::fail())return cudaErrorUnknown;*out=fake::supported;return 0;
}
inline int cudaMemPoolCreate(cudaMemPool_t *out,const cudaMemPoolProps *props) {
    assert(props->location.id==fake::device);if(fake::fail())return cudaErrorMemoryAllocation;
    *out=new Pool{fake::device};++fake::pools;return 0;
}
inline int cudaMemPoolSetAttribute(cudaMemPool_t pool,int,const void *value) {
    assert(pool->device==fake::device);if(fake::fail())return cudaErrorUnknown;
    pool->threshold=*static_cast<const uint64_t*>(value);return 0;
}
inline int cudaMemPoolDestroy(cudaMemPool_t pool) {
    assert(pool && pool->device==fake::device);--fake::pools;delete pool;return 0;
}
"""
PROGRAM = r"""
#include "scoped_cuda_resources.hpp"
#include <cstring>
int main(int argc,char **argv) {
    using namespace fort_scoped::cuda_resources;
    assert(argc==2);
    Resources a;
    const char *mode=argv[1];
    if(!std::strcmp(mode,"failures")) {
        // A failure at any step leaves resources that destroy takes back whole.
        for(int i=1;i<=4;++i) {
            fake::stage=0;fake::fail_at=i;
            assert(create(0,a)!=cudaSuccess);
            assert(destroy(a)==0 && !a.stream && !a.pool && !fake::streams && !fake::pools);
        }
        return 0;
    }
    if(!std::strcmp(mode,"no-pools"))fake::supported=false;
    fake::device=1;
    assert(create(1,a)==0 && a.stream);
    assert(bool(a.pool)==fake::supported);
    if(a.pool)assert(a.pool->threshold==retained_limit);
    assert(destroy(a)==0 && !a.stream && !a.pool && !fake::streams && !fake::pools);
}
"""


@pytest.fixture(scope="module")
def resource_program(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    directory = tmp_path_factory.mktemp("cuda_resources")
    (directory / "cuda_runtime.h").write_text(MOCK)
    (directory / "main.cpp").write_text(PROGRAM)
    binary = directory / "resources"
    result = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(directory),
            "-I",
            str(RUNTIME),
            str(directory / "main.cpp"),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return binary


@pytest.mark.parametrize("mode", ["pools", "failures", "no-pools"])
def test_context_resources_are_created_and_destroyed_whole(
    resource_program, mode
):
    result = subprocess.run(
        [str(resource_program), mode],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_resource_header_is_published_by_independent_runtime_interface():
    sources, manifest = read_scoped_runtime()
    assert (
        sources["scoped_cuda_resources.hpp"]
        == (RUNTIME / "scoped_cuda_resources.hpp").read_text()
    )
    assert "scoped_cuda_resources.hpp" in manifest["headers"]
