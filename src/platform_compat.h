#pragma once

// cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake
// cmake --build build --config Release

#ifdef _WIN32
#include <windows.h>
#include <winsock2.h>
#include <ws2tcpip.h>

static inline void sleep_ms(unsigned int ms)
{
    Sleep(ms);
}

static inline void socket_close_portable(int s)
{
    closesocket(s);
}

static inline void winsock_init_once(void)
{
    static int inited = 0;
    if (!inited)
    {
        WSADATA wsaData;
        WSAStartup(MAKEWORD(2, 2), &wsaData);
        inited = 1;
    }
}

static inline int malloc_trim(size_t pad)
{
    (void)pad;
    return 1; // Always succeed, no-op on Windows
}

// Seconds since an arbitrary fixed point; unaffected by wall clock changes.
static inline double monotonic_seconds(void)
{
    return (double)GetTickCount64() / 1000.0;
}

static inline void get_exe_dir(char *buf, size_t buflen)
{
    DWORD n = GetModuleFileNameA(NULL, buf, (DWORD)buflen);
    if (n > 0 && n < buflen)
    {
        for (int i = (int)n - 1; i >= 0; --i)
        {
            if (buf[i] == '\\' || buf[i] == '/')
            {
                buf[i] = 0;
                break;
            }
        }
    }
    else if (buflen)
    {
        buf[0] = 0;
    }
}

#else
#include <unistd.h>
#include <time.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <malloc.h>

static inline void sleep_ms(unsigned int ms)
{
    struct timespec ts = {ms / 1000, (ms % 1000) * 1000000};
    nanosleep(&ts, NULL);
}

static inline void socket_close_portable(int s) { close(s); }

// Seconds since an arbitrary fixed point; unaffected by wall clock changes.
static inline double monotonic_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static inline void winsock_init_once(void) { (void)0; }

#endif

/*
 * Lower the scheduling priority of the calling thread so mining yields to
 * interactive programs. level: 0 normal (no change), 1 below normal, 2 low,
 * 3 idle (the CPU_PRIORITY_* values in config.h). On Linux the nice value is
 * per thread, so setpriority(PRIO_PROCESS, 0, ...) only affects this thread.
 */
#ifdef _WIN32
static inline void set_current_thread_cpu_priority(int level)
{
    static const int priorities[] = {THREAD_PRIORITY_NORMAL, THREAD_PRIORITY_BELOW_NORMAL,
                                     THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_IDLE};
    if (level > 0 && level < 4)
        SetThreadPriority(GetCurrentThread(), priorities[level]);
}
#else
#include <sys/resource.h>
static inline void set_current_thread_cpu_priority(int level)
{
    static const int nice_values[] = {0, 5, 10, 19};
    if (level > 0 && level < 4)
        setpriority(PRIO_PROCESS, 0, nice_values[level]);
}
#endif
