cmake_minimum_required(VERSION 3.22.1)
project(desertraceway)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(native_app_glue STATIC
    ${ANDROID_NDK}/sources/android/native_app_glue/android_native_app_glue.c
)
target_include_directories(native_app_glue PUBLIC
    ${ANDROID_NDK}/sources/android/native_app_glue
)

add_library(desertraceway SHARED
    main.cpp
)

target_include_directories(desertraceway PRIVATE
    ${ANDROID_NDK}/sources/android/native_app_glue
)

target_link_libraries(desertraceway
    native_app_glue
    android
    log
    EGL
    GLESv3
    m
)

set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -u ANativeActivity_onCreate")
