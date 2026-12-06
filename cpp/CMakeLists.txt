cmake_minimum_required(VERSION 3.20)
project(llmash CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The C runtime is a DLL beside the program, not linked in: a statically
# linked one makes Microsoft Defender flag the binary as Wacatac (measured,
# 1/75 either way, but Microsoft is the one that blocks installs).
option(LLMASH_STATIC_CRT "link the C runtime statically" OFF)
if (LLMASH_STATIC_CRT)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# VERSION at the repository root is the one source of the version number.
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../VERSION LLMASH_VERSION LIMIT_COUNT 1)
string(STRIP "${LLMASH_VERSION}" LLMASH_VERSION)
string(REGEX REPLACE "\\+.*$" "" LLMASH_VERSION_NUMBER "${LLMASH_VERSION}")
string(REPLACE "." "," LLMASH_VERSION_COMMAS "${LLMASH_VERSION_NUMBER}")
set(LLMASH_VERSION_COMMAS "${LLMASH_VERSION_COMMAS},0")

# cpp-httplib is vendored in its split form: the header declares, httplib.cpp
# defines. Without the .cpp every Client call is an unresolved symbol.
add_library(llmash_vendor STATIC vendor/httplib.cpp)
target_include_directories(llmash_vendor PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/vendor)
if (WIN32)
    target_link_libraries(llmash_vendor PUBLIC ws2_32 crypt32)
endif()

# Everything that is plain C++ and builds anywhere.
set(LLMASH_PORTABLE
    src/http.cpp
    src/terminal.cpp
    src/update.cpp
    src/draft.cpp
    src/cli_run.cpp
    src/launch.cpp
    src/cli_commands.cpp
    src/cli_console.cpp
    src/cmd_models.cpp
    src/cmd_doctor.cpp
    src/cli_process.cpp
    src/cli_http.cpp
    src/cli_util.cpp
    src/winproc.cpp
    src/runtime_host.cpp
    src/remote.cpp
    src/serve.cpp
    src/config.cpp
    src/gguf.cpp
    src/registry.cpp
    src/help.cpp
    src/log.cpp
    src/version.cpp
    src/sha256.cpp
    src/table.cpp
    src/progress.cpp
    src/ablate_view.cpp
    src/pull.cpp
    src/gguf_io.cpp
    src/rco.cpp
    src/mlx4.cpp
    src/caps.cpp
    src/classify.cpp
    src/manager.cpp
    src/api_logic.cpp
    src/private_file.cpp
    src/api.cpp
    src/chat.cpp
    src/cli_format.cpp
)

# Windows-only for now: the tray, the shell integration, WinHTTP, the console
# modes and the process work. A macOS build gets the portable half and its
# tests; the rest is what a mac port has left to do.
set(LLMASH_WINDOWS
    src/readline.cpp
    src/cli_win.cpp
    src/tray.cpp
    src/tray_process.cpp
    src/shortcut.cpp
)

set(LLMASH_SOURCES ${LLMASH_PORTABLE})
if (WIN32)
    list(APPEND LLMASH_SOURCES ${LLMASH_WINDOWS})
else()
    list(APPEND LLMASH_SOURCES src/posix_todo.cpp)
endif()

add_library(llmash_core STATIC ${LLMASH_SOURCES})
target_include_directories(llmash_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(llmash_core PUBLIC llmash_vendor)
target_compile_definitions(llmash_core PUBLIC LLMASH_VERSION="${LLMASH_VERSION}")

if (NOT WIN32)
    find_package(CURL REQUIRED)
    # glibc 2.34 folded the pthread symbols into libc; older ones still need
    # the separate library, so a build there fails to link without this.
    set(THREADS_PREFER_PTHREAD_FLAG ON)
    find_package(Threads REQUIRED)
    target_link_libraries(llmash_core PUBLIC CURL::libcurl Threads::Threads)
endif()

if (WIN32)
    target_compile_definitions(llmash_core PUBLIC
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
        UNICODE
        _UNICODE)
    target_link_libraries(llmash_core PUBLIC shlwapi user32 shell32 advapi32 ws2_32 psapi winhttp iphlpapi)
endif()

# Icon and version resource, one per executable so OriginalFilename is right.
if (WIN32)
    enable_language(RC)
    set(LLMASH_ICON "${CMAKE_CURRENT_SOURCE_DIR}/../assets/icon.ico")
    foreach(exe llmash llmashw)
        set(LLMASH_EXE "${exe}.exe")
        configure_file(${CMAKE_CURRENT_SOURCE_DIR}/../assets/llmash.rc.in ${CMAKE_CURRENT_BINARY_DIR}/${exe}.rc @ONLY)
    endforeach()
    set(LLMASH_RC  ${CMAKE_CURRENT_BINARY_DIR}/llmash.rc)
    set(LLMASHW_RC ${CMAKE_CURRENT_BINARY_DIR}/llmashw.rc)
endif()

add_executable(llmash src/main.cpp ${LLMASH_RC})
target_link_libraries(llmash PRIVATE llmash_core)

if (WIN32)
# the same program without a console, for the tray and the background server
add_executable(llmashw src/main.cpp ${LLMASHW_RC})
target_link_libraries(llmashw PRIVATE llmash_core)
if (MSVC)
    set_target_properties(llmashw PROPERTIES LINK_FLAGS "/SUBSYSTEM:WINDOWS /ENTRY:mainCRTStartup")
endif()

# Control Flow Guard, and a manifest that says which Windows versions this was
# built for. Both are what a normal desktop program carries and neither was
# here: measured against notepad.exe, which has CFG, ours did not.
if (MSVC)
    foreach(exe llmash llmashw)
        target_compile_options(${exe} PRIVATE /guard:cf)
        target_link_options(${exe} PRIVATE
            /GUARD:CF
            /MANIFEST:EMBED
            "/MANIFESTINPUT:${CMAKE_CURRENT_SOURCE_DIR}/../assets/llmash.manifest")
    endforeach()
    target_compile_options(llmash_core PRIVATE /guard:cf)
    target_compile_options(llmash_vendor PRIVATE /guard:cf)
endif()

endif()

enable_testing()
set(LLMASH_TESTS test_main api_logic_test api_test chat_test gguf_io_test rco_test classify_test mlx4_test)
if (WIN32)
    list(APPEND LLMASH_TESTS cli_run_test test_cli_doctor_models tray_test cli_commands_test pull_test readline_test)
endif()
foreach(t ${LLMASH_TESTS})
    add_executable(${t} src/${t}.cpp)
    target_link_libraries(${t} PRIVATE llmash_core)
    add_test(NAME ${t} COMMAND ${t})
endforeach()
