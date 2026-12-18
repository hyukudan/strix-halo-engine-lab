include_guard(GLOBAL)
# Sources of the two-rank transports and the device-buffer communicator, relative to the
# repository root. The engine build and the isolated reference build compile the same list.
set(STRIX_DIST_SOURCES
    src/dist_communicator.cpp src/dist_rdma.cpp src/dist_gpu_direct.cpp src/dist_gpu_direct_setup.cpp
    src/dist_gpu_direct_copy.hip src/dist_host_copy.hip src/dist_staged_ready.hip src/linux_gpu_queue.cpp
    src/xport/device_crc32c.hip)
set(STRIX_DIST_STREAM_SOURCES src/dist_stream_socket.cpp src/xport/run_ahead.cpp)
