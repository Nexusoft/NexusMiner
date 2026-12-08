add_library(network STATIC "src/network/create_component.cpp"
                           "src/network/endpoint.cpp"
                           "src/network/tls/tls_context.cpp"
                           "src/network/tls/tls_socket_wrapper.cpp")

target_include_directories(network
    PUBLIC 
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
        $<INSTALL_INTERFACE:inc>
    PRIVATE src
        ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(network NexusMiner_platform asio spdlog OpenSSL::SSL OpenSSL::Crypto)

set(NEXUSMINER_NOISE_CORE_SOURCE "" CACHE PATH "Matching LLL-TAO checkout for the optional mining Noise transport")
if(NEXUSMINER_NOISE_CORE_SOURCE)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR CMAKE_CROSSCOMPILING OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
        message(FATAL_ERROR "The mining Noise pilot requires a native 64-bit Linux build")
    endif()
    find_program(NEXUSMINER_CARGO cargo REQUIRED)
    set(noise_source "${NEXUSMINER_NOISE_CORE_SOURCE}/src/LLP/mining-noise")
    set(noise_target "${CMAKE_CURRENT_BINARY_DIR}/noise-target")
    set(noise_library "${noise_target}/release/libnexus_mining_noise.a")
    foreach(file Cargo.toml Cargo.lock nexus_mining_noise.h)
        if(NOT EXISTS "${noise_source}/${file}")
            message(FATAL_ERROR "Missing matching Noise source: ${noise_source}/${file}")
        endif()
    endforeach()
    file(GLOB noise_sources CONFIGURE_DEPENDS "${noise_source}/src/*.rs")
    add_custom_command(OUTPUT "${noise_library}"
        COMMAND "${NEXUSMINER_CARGO}" build --locked --release
            --manifest-path "${noise_source}/Cargo.toml" --target-dir "${noise_target}"
        DEPENDS ${noise_sources} "${noise_source}/Cargo.toml" "${noise_source}/Cargo.lock"
        VERBATIM)
    add_custom_target(mining_noise_library DEPENDS "${noise_library}")
    add_dependencies(network mining_noise_library)
    target_sources(network PRIVATE src/network/noise/mining_noise_client.cpp
                                   src/network/noise/mining_noise_pin.cpp)
    target_include_directories(network PUBLIC "${noise_source}")
    target_compile_definitions(network PUBLIC NEXUSMINER_ENABLE_NOISE)
    target_link_libraries(network "${noise_library}" ${CMAKE_DL_LIBS} Threads::Threads m)
    add_nexusminer_test(NAME mining_noise_socket_test
        SOURCES mining_noise_socket_test.cpp
        LINK_LIBS network asio spdlog)
endif()

add_nexusminer_test(NAME tls_connection_test
    SOURCES tls_connection_test.cpp
    LINK_LIBS network asio spdlog OpenSSL::SSL OpenSSL::Crypto)