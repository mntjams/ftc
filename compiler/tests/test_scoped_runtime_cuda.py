"""Actual CUDA acceptance using separately compiled public-ABI consumers."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"

PRODUCER = r"""
#include "scoped_runtime.h"
#include <cuda_runtime.h>
namespace {
__global__ void kernel(const double *a, double *b) {
    const int i=threadIdx.x;
    if (i<8) b[i]=2*a[i];
}
}
extern "C" int producer(fort_scope_t context, fort_buffer_t a, fort_buffer_t b) {
    fort_scope_access read{}; read.flags=FORT_SCOPE_READ_ALL;
    fort_scope_access write{}; write.flags=FORT_SCOPE_WRITE_ALL|FORT_SCOPE_OVERWRITE_ALL;
    void *pa=nullptr, *pb=nullptr, *stream=nullptr;
    int previous=0, status=0;
    if ((status=fort_scope_device_begin(context,a,&read,&pa))) return status;
    if ((status=fort_scope_device_begin(context,b,&write,&pb))) return status;
    if ((status=fort_scope_gpu_enter(context,&previous,&stream))) return status;
    kernel<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(static_cast<double *>(pa),static_cast<double *>(pb));
    if (cudaGetLastError()!=cudaSuccess) return FORT_SCOPE_EXECUTION;
    if ((status=fort_scope_note_launch(context))) return status;
    if ((status=fort_scope_device_end(context,a))) return status;
    if ((status=fort_scope_device_end(context,b))) return status;
    return fort_scope_gpu_leave(context,previous);
}
"""

CONSUMER = r"""
#include "scoped_runtime.h"
#include <cuda_runtime.h>
namespace {
__global__ void kernel(const double *a, const double *b, double *out) {
    const int i=threadIdx.x;
    if (i<8) out[i]=a[i]+b[i];
}
}
extern "C" int consumer(fort_scope_t context, fort_buffer_t a, fort_buffer_t b, fort_buffer_t output) {
    fort_scope_access read{}; read.flags=FORT_SCOPE_READ_ALL;
    fort_scope_access write{}; write.flags=FORT_SCOPE_WRITE_ALL|FORT_SCOPE_OVERWRITE_ALL;
    void *pa=nullptr, *pb=nullptr, *po=nullptr, *stream=nullptr;
    int previous=0, status=0;
    if ((status=fort_scope_device_begin(context,a,&read,&pa))) return status;
    if ((status=fort_scope_device_begin(context,b,&read,&pb))) return status;
    if ((status=fort_scope_device_begin(context,output,&write,&po))) return status;
    if ((status=fort_scope_gpu_enter(context,&previous,&stream))) return status;
    kernel<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(static_cast<double *>(pa),static_cast<double *>(pb),static_cast<double *>(po));
    if (cudaGetLastError()!=cudaSuccess) return FORT_SCOPE_EXECUTION;
    if ((status=fort_scope_note_launch(context))) return status;
    if ((status=fort_scope_device_end(context,a))) return status;
    if ((status=fort_scope_device_end(context,b))) return status;
    if ((status=fort_scope_device_end(context,output))) return status;
    return fort_scope_gpu_leave(context,previous);
}
"""

MAIN = r"""
#include "scoped_runtime.h"
#include "scoped_cuda_resources.hpp"
#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" int producer(fort_scope_t,fort_buffer_t,fort_buffer_t);
extern "C" int consumer(fort_scope_t,fort_buffer_t,fort_buffer_t,fort_buffer_t);
void check(int status) {
    if (status) { std::fprintf(stderr,"status=%d: %s\n",status,fort_scope_error()); std::abort(); }
}
__global__ void interior(double *array) {
    int n=blockIdx.x*blockDim.x+threadIdx.x;
    if (n>=256) return;
    const int i=n%4, j=n/4%4, k=n/16%4, l=n/64;
    if (i>=1 && i<3 && j>=1 && j<3 && k>=1 && k<3 && l==1) array[n]+=1000;
}
__global__ void stencil_union(double *array) {
    const int n=blockIdx.x*blockDim.x+threadIdx.x;
    if (n>=8*7*6) return;
    const int i=n%8, j=n/8%7, k=n/(8*7);
    // The ten shifted source rectangles form this cross; every cell executes
    // once, including cells appearing in several original read rectangles.
    if (i<6 && ((j<6 && k>=1 && k<4) || (j>=1 && j<5 && k<5))) array[n]+=1000;
}
__global__ void source_read_update(double *array, int first, int last, double increment) {
    const int index=threadIdx.x;
    if (index>=first && index<last) array[index]+=increment;
}
void source_reads() {
    fort_scope_t context=0; check(fort_scope_create(0,&context));
    double values[8]; for(int i=0;i<8;++i) values[i]=i;
    size_t extents[]={8}; int64_t lower[]={-3};
    fort_scope_layout layout{1,FORT_SCOPE_REAL64,8,values,extents,lower,1};
    fort_buffer_t buffer=0; check(fort_scope_register(context,1,1,&layout,0,&buffer));
    size_t first[]={2},last[]={4}; fort_scope_section section{first,last};
    check(fort_scope_admit_source_reads_v1(context,buffer,&section,1));
    for(int round=0;round<2;++round) {
        if(round) {
            fort_scope_stats before{},after{}; check(fort_scope_stats_get(context,&before));
            first[0]=1;last[0]=6;
            check(fort_scope_admit_source_reads_v1(context,buffer,&section,1));
            check(fort_scope_admit_source_reads_v1(context,buffer,&section,1));
            check(fort_scope_stats_get(context,&after));
            assert(before.waits==after.waits && before.upload_bytes==after.upload_bytes &&
                   before.download_bytes==after.download_bytes);
        }
        fort_scope_access access{}; access.read_count=access.write_count=1;
        access.reads=access.writes=&section;
        void *pointer=nullptr,*stream=nullptr;int previous=0;
        check(fort_scope_device_begin(context,buffer,&access,&pointer));
        check(fort_scope_gpu_enter(context,&previous,&stream));
        source_read_update<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(
            static_cast<double *>(pointer),int(first[0]),int(last[0]),round?1.0:100.0);
        assert(cudaGetLastError()==cudaSuccess);
        check(fort_scope_note_launch(context));check(fort_scope_device_end(context,buffer));
        check(fort_scope_gpu_leave(context,previous));
    }
    size_t halo_lo[]={0},halo_hi[]={1};fort_scope_section halo{halo_lo,halo_hi};
    fort_scope_access missing{};missing.read_count=1;missing.reads=&halo;
    assert(fort_scope_host_begin(context,buffer,&missing)==FORT_SCOPE_UNINITIALIZED);
    fort_scope_access read{};read.read_count=1;read.reads=&section;
    check(fort_scope_host_begin(context,buffer,&read));check(fort_scope_host_end(context,buffer));
    fort_scope_stats stats{};check(fort_scope_stats_get(context,&stats));
    assert(stats.launches==2 && stats.upload_bytes==40 && stats.download_bytes==40);
    check(fort_scope_close(context));
    const double expected[]={0,2,103,104,5,6,6,7};
    for(int i=0;i<8;++i) assert(values[i]==expected[i]);
    std::puts("source reads preserve pending device values and untouched halos");
}
void chain() {
    double a[8], b[8]={}, out[8]={};
    for (int i=0;i<8;++i) a[i]=i+1;
    fort_scope_t context=0;
    check(fort_scope_create(0,&context));
    size_t extents[1]={8}; int64_t bounds[1]={-2};
    fort_scope_layout layout{1,FORT_SCOPE_REAL64,8,a,extents,bounds,1};
    fort_buffer_t ha=0,hb=0,ho=0;
    check(fort_scope_register(context,1,1,&layout,1,&ha));
    layout.host=b; check(fort_scope_register(context,2,1,&layout,0,&hb));
    layout.host=out; check(fort_scope_register(context,3,1,&layout,0,&ho));
    check(producer(context,ha,hb));
    check(consumer(context,ha,hb,ho));
    fort_scope_stats stats{};
    check(fort_scope_stats_get(context,&stats));
    assert(stats.allocations==3 && stats.uploads==1 && stats.downloads==0 && stats.launches==2);
    fort_scope_access read{}; read.flags=FORT_SCOPE_READ_ALL;
    check(fort_scope_host_begin(context,hb,&read));
    for (int i=0;i<8;++i) assert(b[i]==2*a[i]);
    check(fort_scope_host_end(context,hb));
    check(consumer(context,ha,hb,ho));
    check(fort_scope_stats_get(context,&stats));
    assert(stats.uploads==1 && stats.downloads==1 && stats.launches==3);
    fort_scope_access update{}; update.flags=FORT_SCOPE_READ_ALL|FORT_SCOPE_WRITE_ALL;
    check(fort_scope_host_begin(context,hb,&update));
    for (int i=0;i<8;++i) b[i]*=10; // Original native intermediate transform.
    check(fort_scope_host_end(context,hb));
    check(consumer(context,ha,hb,ho));
    check(fort_scope_stats_get(context,&stats));
    assert(stats.uploads==2 && stats.downloads==1 && stats.launches==4);
    assert(stats.upload_bytes==128 && stats.download_bytes==64);
    check(fort_scope_close(context));
    for (int i=0;i<8;++i) assert(out[i]==21*a[i]);
    assert(fort_scope_wait(context)==FORT_SCOPE_STALE);
    std::puts("independent modules: correct; shared uploads=1; CPU read reuploads=0; transform uploads=1");
}
void invocation_reuse() {
    void *previous_stream=nullptr;
    double a[8], b[8], out[8]; // Deliberately reuse all original host addresses.
    for (int invocation=0;invocation<3;++invocation) {
        for (int i=0;i<8;++i) { a[i]=100*invocation+i+1; b[i]=-9; out[i]=-11; }
        fort_scope_t context=0;
        check(fort_scope_create(0,&context));
        size_t extents[1]={8}; int64_t bounds[1]={-2-7*invocation};
        fort_scope_layout layout{1,FORT_SCOPE_REAL64,8,a,extents,bounds,1};
        fort_buffer_t ha=0,hb=0,ho=0;
        // Numeric identities and allocation generations also repeat: neither
        // permits freshness to survive the preceding context's close.
        check(fort_scope_register(context,1,1,&layout,1,&ha));
        layout.host=b; check(fort_scope_register(context,2,1,&layout,0,&hb));
        layout.host=out; check(fort_scope_register(context,3,1,&layout,0,&ho));
        check(producer(context,ha,hb));
        check(consumer(context,ha,hb,ho));
        int previous=0; void *stream=nullptr;
        check(fort_scope_gpu_enter(context,&previous,&stream));
        assert(stream && (!previous_stream || stream==previous_stream));
        previous_stream=stream;
        check(fort_scope_gpu_leave(context,previous));
        fort_scope_stats stats{}; check(fort_scope_stats_get(context,&stats));
        assert(stats.allocations==3 && stats.uploads==1 && stats.upload_bytes==sizeof(a));
        assert(stats.downloads==0 && stats.launches==2);
        check(fort_scope_close(context));
        for (int i=0;i<8;++i) assert(b[i]==2*a[i] && out[i]==3*a[i]);
        assert(fort_scope_wait(context)==FORT_SCOPE_STALE);
        const auto &idle=fort_scoped::cuda_resources::cache().idle.at(0);
        assert(idle.retained_bytes<=fort_scoped::cuda_resources::retained_limit);
    }
    std::puts("invocation reuse: changed data and bounds; fresh uploads; bounded idle resources");
}
void close_publication(bool host_boundary) {
    double a[8],b[8]={},out[8]={};
    for (int i=0;i<8;++i) a[i]=i+1;
    fort_scope_t context=0; check(fort_scope_create(0,&context));
    size_t extents[1]={8}; int64_t bounds[1]={-5};
    fort_scope_layout layout{1,FORT_SCOPE_REAL64,8,a,extents,bounds,1};
    fort_buffer_t ha=0,hb=0,ho=0;
    check(fort_scope_register(context,1,1,&layout,1,&ha));
    layout.host=b; check(fort_scope_register(context,2,1,&layout,0,&hb));
    layout.host=out; check(fort_scope_register(context,3,1,&layout,0,&ho));
    check(producer(context,ha,hb)); check(consumer(context,ha,hb,ho));
    fort_scope_scratch_lease_v1 scratch{};
    check(fort_scope_scratch_acquire_v1(context,256,&scratch));
    check(fort_scope_scratch_release_v1(context,scratch.token));
    uint64_t boundary_waits=0;
    if (host_boundary) {
        fort_scope_completion_stats_v1 before{},after{};
        check(fort_scope_completion_stats_get_v1(context,&before));
        fort_scope_access read{}; read.flags=FORT_SCOPE_READ_ALL;
        check(fort_scope_host_begin(context,hb,&read));
        for (int i=0;i<8;++i) assert(b[i]==2*a[i]);
        check(fort_scope_host_end(context,hb));
        check(fort_scope_completion_stats_get_v1(context,&after));
        fort_scope_stats stats{}; check(fort_scope_stats_get(context,&stats));
        // A ready event completes the host boundary without a blocking wait.
        assert(after.event_records==before.event_records+1);
        assert(after.event_queries==before.event_queries+1);
        assert(after.stream_waits==before.stream_waits);
        assert(after.event_waits==before.event_waits || after.event_waits==before.event_waits+1);
        assert(stats.waits==after.event_waits && stats.waits<=1 && stats.downloads==1);
        boundary_waits=stats.waits;
    }
    check(fort_scope_close(context));
    for (int i=0;i<8;++i) assert(b[i]==2*a[i] && out[i]==3*a[i]);
    int supported=0;
    assert(cudaDeviceGetAttribute(&supported,cudaDevAttrMemoryPoolsSupported,0)==cudaSuccess);
    std::printf("observed boundary waits: %llu\n",static_cast<unsigned long long>(boundary_waits));
    std::printf("expected waits: %llu\n",static_cast<unsigned long long>(
        host_boundary ? boundary_waits+1 : (!supported ? 2 : 1)));
}
void sections() {
    double host[256];
    for (int i=0;i<256;++i) host[i]=i;
    size_t extents[4]={4,4,4,4}; int64_t bounds[4]={-2,-3,-4,-5};
    fort_scope_layout layout{4,FORT_SCOPE_REAL64,8,host,extents,bounds,1};
    fort_scope_t context=0; fort_buffer_t buffer=0;
    check(fort_scope_create(0,&context));
    check(fort_scope_register(context,1,1,&layout,1,&buffer));
    size_t lo[4]={1,1,1,1}, hi[4]={3,3,3,2};
    fort_scope_section section{lo,hi};
    fort_scope_access work{}; work.read_count=work.write_count=1; work.reads=work.writes=&section;
    void *pointer=nullptr, *stream=nullptr; int previous=0;
    check(fort_scope_device_begin(context,buffer,&work,&pointer));
    check(fort_scope_gpu_enter(context,&previous,&stream));
    interior<<<2,128,0,static_cast<cudaStream_t>(stream)>>>(static_cast<double *>(pointer));
    assert(cudaGetLastError()==cudaSuccess);
    check(fort_scope_note_launch(context));
    check(fort_scope_device_end(context,buffer));
    check(fort_scope_gpu_leave(context,previous));
    fort_scope_access read{}; read.flags=FORT_SCOPE_READ_ALL;
    check(fort_scope_host_begin(context,buffer,&read));
    check(fort_scope_host_end(context,buffer));
    for (int n=0;n<256;++n) {
        int i=n%4,j=n/4%4,k=n/16%4,l=n/64;
        bool inside=i>=1 && i<3 && j>=1 && j<3 && k>=1 && k<3 && l==1;
        assert(host[n]==n+(inside?1000:0));
    }
    fort_scope_stats stats{};
    check(fort_scope_stats_get(context,&stats));
    assert(stats.upload_bytes==64 && stats.download_bytes==64 && stats.uploads==1 && stats.downloads==1);
    check(fort_scope_close(context));
    std::puts("4D pitched copies: correct; H2D=64 bytes; D2H=64 bytes; one copy each");
}
void coalesced_stencil() {
    double host[8*7*6]; bool touched[8*7*6]={};
    for (int n=0;n<8*7*6;++n) host[n]=n;
    const int shifts[10][3]={{0,0,0},{-1,0,0},{0,1,0},{-1,1,0},{0,-1,0},
                             {-1,-1,0},{0,0,1},{-1,0,1},{0,0,-1},{-1,0,-1}};
    const int interior_extents[3]={5,4,3};
    size_t lo[10][3], hi[10][3]; fort_scope_section sections[10];
    for (int box=0;box<10;++box) {
        for (int axis=0;axis<3;++axis) {
            lo[box][axis]=1+shifts[box][axis];
            hi[box][axis]=interior_extents[axis]+1+shifts[box][axis];
        }
        sections[box]={lo[box],hi[box]};
        for (size_t k=lo[box][2];k<hi[box][2];++k)
            for (size_t j=lo[box][1];j<hi[box][1];++j)
                for (size_t i=lo[box][0];i<hi[box][0];++i) touched[i+8*(j+7*k)]=true;
    }
    size_t cells=0;
    for (bool value:touched) cells+=value;
    assert(cells==156);
    size_t extents[3]={8,7,6}; int64_t bounds[3]={-2,-5,-9};
    fort_scope_layout layout{3,FORT_SCOPE_REAL64,8,host,extents,bounds,1};
    fort_scope_t context=0; fort_buffer_t buffer=0;
    check(fort_scope_create(0,&context));
    check(fort_scope_register_sections(context,1,1,&layout,sections,10,&buffer));
    fort_scope_access work{};
    work.read_count=work.write_count=10; work.reads=work.writes=sections;
    void *pointer=nullptr, *stream=nullptr; int previous=0;
    check(fort_scope_device_begin(context,buffer,&work,&pointer));
    fort_scope_stats stats{}; check(fort_scope_stats_get(context,&stats));
    assert(stats.allocations==1 && stats.uploads==3 && stats.upload_bytes==cells*sizeof(double));
    check(fort_scope_gpu_enter(context,&previous,&stream));
    stencil_union<<<3,128,0,static_cast<cudaStream_t>(stream)>>>(static_cast<double *>(pointer));
    assert(cudaGetLastError()==cudaSuccess);
    check(fort_scope_note_launch(context));
    check(fort_scope_device_end(context,buffer));
    check(fort_scope_gpu_leave(context,previous));
    fort_scope_access whole{}; whole.flags=FORT_SCOPE_READ_ALL;
    assert(fort_scope_host_begin(context,buffer,&whole)==FORT_SCOPE_UNINITIALIZED);
    check(fort_scope_stats_get(context,&stats));
    assert(stats.downloads==0 && stats.download_bytes==0);
    fort_scope_access read{}; read.read_count=10; read.reads=sections;
    check(fort_scope_host_begin(context,buffer,&read));
    check(fort_scope_host_end(context,buffer));
    check(fort_scope_stats_get(context,&stats));
    assert(stats.uploads==3 && stats.downloads==3 && stats.launches==1);
    assert(stats.upload_bytes==cells*sizeof(double) && stats.download_bytes==cells*sizeof(double));
    check(fort_scope_close(context));
    for (int n=0;n<8*7*6;++n) assert(host[n]==n+(touched[n]?1000:0));
    std::puts("coalesced stencil: exact coverage; negative bounds; undefined corners; three copies each");
}
int main(int argc,char **argv) {
    if (argc>1 && !std::strcmp(argv[1],"lazy")) {
        fort_scope_t context=0; check(fort_scope_create(0,&context));
        double a[8]={}; size_t shape[1]={8}; int64_t bounds[1]={0};
        fort_scope_layout layout{1,FORT_SCOPE_REAL64,8,a,shape,bounds,1}; fort_buffer_t buffer=0;
        check(fort_scope_register(context,1,1,&layout,1,&buffer));
        fort_scope_access read{}; read.flags=FORT_SCOPE_READ_ALL;
        check(fort_scope_host_begin(context,buffer,&read)); check(fort_scope_host_end(context,buffer));
        size_t empty_shape[2]={static_cast<size_t>(-1),0}; int64_t empty_bounds[2]={-2,-2};
        fort_scope_layout empty_layout{2,FORT_SCOPE_REAL64,8,nullptr,empty_shape,empty_bounds,1};
        fort_buffer_t empty_buffer=0; void *empty_pointer=nullptr;
        check(fort_scope_register(context,2,1,&empty_layout,1,&empty_buffer));
        check(fort_scope_device_begin(context,empty_buffer,&read,&empty_pointer));
        assert(!empty_pointer); check(fort_scope_device_end(context,empty_buffer));
        fort_scope_stats stats{}; check(fort_scope_stats_get(context,&stats));
        assert(stats.allocations==0 && stats.uploads==0 && stats.downloads==0 && stats.waits==0);
        check(fort_scope_close(context)); std::puts("native-only scope: no CUDA initialization"); return 0;
    }
    int count=0;
    if (cudaGetDeviceCount(&count)!=cudaSuccess || count<1) {
        std::fprintf(stderr,"CUDA device unavailable\n"); return 77;
    }
    if (argc>1 && !std::strcmp(argv[1],"probe")) return 0;
    if (argc>1 && (!std::strcmp(argv[1],"close-publication") || !std::strcmp(argv[1],"publish-boundary")))
        close_publication(!std::strcmp(argv[1],"publish-boundary"));
    else if (argc>1 && !std::strcmp(argv[1],"invocation-reuse")) invocation_reuse();
    else if (argc>1 && !std::strcmp(argv[1],"source-reads")) source_reads();
    else if (argc>1 && !std::strcmp(argv[1],"coalesced-stencil")) coalesced_stencil();
    else if (argc>1 && !std::strcmp(argv[1],"sections")) sections(); else chain();
}
"""


@pytest.fixture(scope="module")
def cuda_runtime_executable(tmp_path_factory):
    nvcc = shutil.which("nvcc")
    host = shutil.which("g++-14") or shutil.which("g++")
    if not nvcc or not host:
        pytest.skip("CUDA toolkit unavailable")
    directory = tmp_path_factory.mktemp("scoped_cuda")
    objects = []
    for name, code in (
        ("producer", PRODUCER),
        ("consumer", CONSUMER),
        ("main", MAIN),
        ("runtime", None),
    ):
        source = directory / (name + ".cu")
        if code is not None:
            source.write_text(code)
        else:
            source = RUNTIME / "scoped_runtime.cu"
        target = directory / (name + ".o")
        command = [
            nvcc,
            "-std=c++17",
            "-ccbin",
            host,
            "-arch=sm_86",
            "-I",
            str(RUNTIME),
            "-c",
            str(source),
            "-o",
            str(target),
        ]
        if name == "runtime":
            command.insert(1, "-DFORT_SCOPE_TEST_FAULTS")
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0, result.stdout + result.stderr
        objects.append(str(target))
    result = subprocess.run(
        [nvcc, "-ccbin", host, *objects, "-o", str(directory / "run")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return directory / "run"


@pytest.mark.cuda
@pytest.mark.parametrize(
    "mode",
    [
        "chain",
        "sections",
        "coalesced-stencil",
        "invocation-reuse",
        "source-reads",
        "lazy",
    ],
)
def test_scoped_cuda_public_consumers(cuda_runtime_executable, mode):
    result = subprocess.run(
        [str(cuda_runtime_executable), mode],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode == 77:
        pytest.skip(result.stderr.strip())
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.cuda
def test_native_only_and_empty_scope_with_cuda_devices_hidden(
    cuda_runtime_executable,
):
    import os

    result = subprocess.run(
        [str(cuda_runtime_executable), "lazy"],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "FORT_RUNTIME_TRACE": "1",
        },
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "initialize" not in result.stderr


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["close-publication", "publish-boundary"])
def test_close_combines_stream_ordered_retirement_without_delaying_host_boundary(
    cuda_runtime_executable, mode
):
    import os
    import re

    result = subprocess.run(
        [str(cuda_runtime_executable), mode],
        capture_output=True,
        text=True,
        env={**os.environ, "FORT_RUNTIME_TRACE": "1"},
        timeout=30,
    )
    (cuda_runtime_executable.parent / (mode + ".stdout")).write_text(
        result.stdout
    )
    (cuda_runtime_executable.parent / (mode + ".stderr")).write_text(
        result.stderr
    )
    if result.returncode == 77:
        pytest.skip(result.stderr.strip())
    assert result.returncode == 0, result.stdout + result.stderr
    expected = int(re.search(r"expected waits: (\d+)", result.stdout)[1])
    boundary_waits = int(
        re.search(r"observed boundary waits: (\d+)", result.stdout)[1]
    )
    completions = [
        json.loads(line.removeprefix("FORT_SCOPED evidence "))
        for line in result.stderr.splitlines()
        if line.startswith("FORT_SCOPED evidence ")
    ]
    (completion,) = [
        event
        for event in completions
        if event["event"] == "completion_statistics"
    ]
    assert completion["complete"]
    assert completion["event_waits"] == boundary_waits
    assert completion["stream_waits"] == expected - boundary_waits
    assert (
        len(re.findall(r"^FORT_SCOPED wait ", result.stderr, re.MULTILINE))
        == expected
    )
    assert (
        len(re.findall(r"^FORT_SCOPED download ", result.stderr, re.MULTILINE))
        == 2
    )
