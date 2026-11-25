// LUPINE_TEST_CONNECTIONS 2
// Multi-device VMM test to verify device ID translation in cuMemCreate,
// cuMemSetAccess, cuMemGetAccess, and cuMemGetAllocationGranularity.
// The issue was that LUPINE's VMM API interceptors were not translating
// virtual device IDs to server-local device IDs in CUmemAllocationProp
// and CUmemLocation structures, causing CUDA_ERROR_INVALID_DEVICE on
// the second (and subsequent) servers.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>

#define CHECK(call)                                                            \
  do {                                                                         \
    CUresult result = (call);                                                  \
    if (result != CUDA_SUCCESS) {                                              \
      const char *error_name = nullptr;                                        \
      cuGetErrorName(result, &error_name);                                     \
      std::fprintf(stderr, "%s failed: %s (line %d)\n", #call,                 \
                   error_name ? error_name : "?", __LINE__);                   \
      return 1;                                                                \
    }                                                                          \
  } while (0)
#define REQUIRE(condition)                                                     \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::fprintf(stderr, "%s failed (line %d)\n", #condition, __LINE__);     \
      return 1;                                                                \
    }                                                                          \
  } while (0)

int main() {
  CHECK(cuInit(0));
  int count = 0;
  CHECK(cuDeviceGetCount(&count));
  REQUIRE(count >= 2);

  // Test device 0
  CUdevice device0 = 0;
  CHECK(cuDeviceGet(&device0, 0));
  CUcontext ctx0 = nullptr;
  CHECK(cuDevicePrimaryCtxRetain(&ctx0, device0));
  CHECK(cuCtxSetCurrent(ctx0));

  // Test device 1
  CUdevice device1 = 1;
  CHECK(cuDeviceGet(&device1, 1));
  CUcontext ctx1 = nullptr;
  CHECK(cuDevicePrimaryCtxRetain(&ctx1, device1));

  // ===== Test cuMemGetAllocationGranularity on device 1 =====
  CHECK(cuCtxSetCurrent(ctx0));
  CUmemAllocationProp prop1 = {};
  prop1.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop1.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop1.location.id = device1;
  size_t granularity = 0;
  CHECK(cuMemGetAllocationGranularity(&granularity, &prop1,
                                       CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
  REQUIRE(granularity > 0);
  std::printf("cuMemGetAllocationGranularity on device 1: granularity=%zu\n",
              granularity);

  // ===== Test cuMemCreate on device 1 =====
  CHECK(cuCtxSetCurrent(ctx0));
  size_t size = granularity;
  CUmemGenericAllocationHandle handle = 0;
  CHECK(cuMemCreate(&handle, size, &prop1, 0));
  REQUIRE(handle != 0);
  std::printf("cuMemCreate on device 1: handle=%llu\n", (unsigned long long)handle);

  // ===== Test cuMemSetAccess with device 1 =====
  CHECK(cuCtxSetCurrent(ctx1));
  CUdeviceptr pointer = 0;
  CHECK(cuMemAddressReserve(&pointer, size, 0, 0, 0));
  CHECK(cuMemMap(pointer, size, 0, handle, 0));
  std::printf("cuMemMap mapped at address: %p\n", (void *)pointer);

  CUmemAccessDesc access = {};
  access.location = prop1.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CHECK(cuMemSetAccess(pointer, size, &access, 1));
  std::printf("cuMemSetAccess succeeded for device 1\n");

  // ===== Test cuMemGetAccess on device 1 =====
  unsigned long long access_flags = CU_MEM_ACCESS_FLAGS_PROT_NONE;
  CHECK(cuMemGetAccess(&access_flags, &prop1.location, pointer));
  REQUIRE(access_flags == CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  std::printf("cuMemGetAccess verified device 1 has READWRITE access\n");

  // ===== Verify memory is accessible =====
  CHECK(cuMemsetD32(pointer, 0x12345678, 1));
  unsigned int value = 0;
  CHECK(cuMemcpyDtoH(&value, pointer, sizeof(value)));
  REQUIRE(value == 0x12345678);
  std::printf("Memory write/read verification passed: 0x%08x\n", value);

  // ===== Cleanup =====
  CHECK(cuMemUnmap(pointer, size));
  CHECK(cuMemRelease(handle));
  CHECK(cuMemAddressFree(pointer, size));

  CHECK(cuDevicePrimaryCtxRelease(device0));
  CHECK(cuDevicePrimaryCtxRelease(device1));

  std::puts("multi-device VMM test: PASS");
  return 0;
}
