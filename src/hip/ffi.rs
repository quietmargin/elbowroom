//! The functions of the HIP runtime that the engine calls, and the values they take.

use std::ffi::{c_char, c_void};

pub(super) const HIP_MEMCPY_HOST_TO_DEVICE: u32 = 1;

pub(super) const HIP_MEMCPY_DEVICE_TO_HOST: u32 = 2;

pub(super) const HIP_EXT_ANY_ORDER_LAUNCH: u32 = 1;

pub(super) const HIP_MEMCPY_DEVICE_TO_DEVICE: u32 = 3;

#[link(name = "amdhip64")]
extern "C" {
    pub(super) fn hipInit(flags: u32) -> i32;
    pub(super) fn hipGetErrorString(err: i32) -> *const c_char;
    pub(super) fn hipModuleLoadData(module: *mut *mut c_void, image: *const c_void) -> i32;
    pub(super) fn hipModuleUnload(module: *mut c_void) -> i32;
    pub(super) fn hipModuleGetFunction(func: *mut *mut c_void, module: *mut c_void, name: *const c_char) -> i32;
    pub(super) fn hipModuleLaunchKernel(
        func: *mut c_void,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        block_y: u32,
        block_z: u32,
        shared_mem_bytes: u32,
        stream: *mut c_void,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> i32;
    /// takes the grid in threads, not in blocks
    pub(super) fn hipExtModuleLaunchKernel(
        func: *mut c_void,
        threads_x: u32,
        threads_y: u32,
        threads_z: u32,
        block_x: u32,
        block_y: u32,
        block_z: u32,
        shared_mem_bytes: usize,
        stream: *mut c_void,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
        start_event: *mut c_void,
        stop_event: *mut c_void,
        flags: u32,
    ) -> i32;
    pub(super) fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
    pub(super) fn hipMemset(dst: *mut c_void, value: i32, size: usize) -> i32;
    pub(super) fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> i32;
    pub(super) fn hipHostFree(ptr: *mut c_void) -> i32;
    pub(super) fn hipHostRegister(ptr: *mut c_void, size: usize, flags: u32) -> i32;
    pub(super) fn hipHostUnregister(ptr: *mut c_void) -> i32;
    pub(super) fn hipHostGetDevicePointer(dev: *mut *mut c_void, host: *mut c_void, flags: u32) -> i32;
    pub(super) fn hipFree(ptr: *mut c_void) -> i32;
    pub(super) fn hipMemcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: u32) -> i32;
    pub(super) fn hipDeviceSynchronize() -> i32;
    pub(super) fn hipStreamQuery(stream: *mut c_void) -> i32;
    pub(super) fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    pub(super) fn hipDeviceGetPCIBusId(pci_bus_id: *mut c_char, len: i32, device: i32) -> i32;
    pub(super) fn hipStreamCreate(stream: *mut *mut c_void) -> i32;
    pub(super) fn hipStreamDestroy(stream: *mut c_void) -> i32;
    pub(super) fn hipMemcpyAsync(dst: *mut c_void, src: *const c_void, size: usize, kind: u32, stream: *mut c_void) -> i32;
}
