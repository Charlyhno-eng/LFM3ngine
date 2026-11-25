include(ExternalProject)

function(mini_link_x11_musl launcher)
    find_program(MINI_MUSL_GCC musl-gcc REQUIRED)
    find_program(MINI_XORG_MAKE NAMES gmake make REQUIRED)
    find_path(MINI_XORG_HEADERS X11/keysym.h REQUIRED)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)

    set(prefix "${CMAKE_CURRENT_BINARY_DIR}/x11-musl")
    set(xorg https://xorg.freedesktop.org/archive/individual)
    set(libdir "${prefix}/lib")
    set(build ${MINI_XORG_MAKE})
    set(install ${MINI_XORG_MAKE} install)
    set(logs LOG_CONFIGURE ON LOG_BUILD ON LOG_INSTALL ON LOG_OUTPUT_ON_FAILURE ON)
    # The release tarballs include generated Autotools files with ordered timestamps.
    if(POLICY CMP0135)
        set(archive_timestamps DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    endif()
    set(configure
        ${CMAKE_COMMAND} -E env
        "CC=${MINI_MUSL_GCC}"
        "CFLAGS=-Os -fPIC -ffunction-sections -fdata-sections -idirafter${MINI_XORG_HEADERS}"
        "LDFLAGS=-static"
        "PKG_CONFIG=${PKG_CONFIG_EXECUTABLE}"
        "PKG_CONFIG_PATH=${libdir}/pkgconfig:${prefix}/share/pkgconfig"
        "PYTHON=${Python3_EXECUTABLE}"
        <SOURCE_DIR>/configure --prefix=${prefix} --libdir=${libdir})

    ExternalProject_Add(mini-musl-xcb-proto
        URL ${xorg}/proto/xcb-proto-1.17.0.tar.xz
        URL_HASH SHA256=2c1bacd2110f4799f74de6ebb714b94cf6f80fb112316b1219480fd22562148c
        ${archive_timestamps}
        ${logs}
        CONFIGURE_COMMAND ${configure}
        BUILD_COMMAND ${build}
        INSTALL_COMMAND ${install})

    ExternalProject_Add(mini-musl-xau
        URL ${xorg}/lib/libXau-1.0.12.tar.xz
        URL_HASH SHA256=74d0e4dfa3d39ad8939e99bda37f5967aba528211076828464d2777d477fc0fb
        ${archive_timestamps}
        ${logs}
        CONFIGURE_COMMAND ${configure} --enable-static --disable-shared
        BUILD_COMMAND ${build} COMMAND ${install}
        BUILD_BYPRODUCTS "${libdir}/libXau.a"
        INSTALL_COMMAND "")

    ExternalProject_Add(mini-musl-xdmcp
        URL ${xorg}/lib/libXdmcp-1.1.5.tar.xz
        URL_HASH SHA256=d8a5222828c3adab70adf69a5583f1d32eb5ece04304f7f8392b6a353aa2228c
        ${archive_timestamps}
        ${logs}
        CONFIGURE_COMMAND ${configure} --enable-static --disable-shared
        BUILD_COMMAND ${build} COMMAND ${install}
        BUILD_BYPRODUCTS "${libdir}/libXdmcp.a"
        INSTALL_COMMAND "")

    ExternalProject_Add(mini-musl-xcb
        URL ${xorg}/lib/libxcb-1.17.0.tar.xz
        URL_HASH SHA256=599ebf9996710fea71622e6e184f3a8ad5b43d0e5fa8c4e407123c88a59a6d55
        ${archive_timestamps}
        ${logs}
        DEPENDS mini-musl-xcb-proto mini-musl-xau mini-musl-xdmcp
        CONFIGURE_COMMAND ${configure} --enable-static --disable-shared --disable-devel-docs
        BUILD_COMMAND ${build} COMMAND ${install}
        BUILD_BYPRODUCTS "${libdir}/libxcb.a"
        INSTALL_COMMAND "")

    add_dependencies(${launcher} mini-musl-xcb)
    set(compiler "/bin/sh;${CMAKE_CURRENT_FUNCTION_LIST_DIR}/x11-musl-cc.sh;${MINI_MUSL_GCC}")
    set_target_properties(${launcher} PROPERTIES
        C_COMPILER_LAUNCHER "${compiler}"
        C_LINKER_LAUNCHER "${compiler}")
    target_include_directories(${launcher} PRIVATE "${prefix}/include")
    target_compile_options(${launcher} PRIVATE
        "-idirafter${MINI_XORG_HEADERS}"
        -ffunction-sections -fdata-sections $<$<CONFIG:Release>:-Os>)
    target_link_options(${launcher} PRIVATE
        -static-pie LINKER:--gc-sections LINKER:-z,relro,-z,now)
    target_link_libraries(${launcher} PRIVATE
        "${libdir}/libxcb.a" "${libdir}/libXau.a" "${libdir}/libXdmcp.a")
endfunction()
