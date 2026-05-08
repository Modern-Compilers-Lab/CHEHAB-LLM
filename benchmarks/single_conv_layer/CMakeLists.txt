file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/benchmarks/single_conv_layer/he)
add_executable(single_conv_layer single_conv_layer.cpp)
target_link_libraries(single_conv_layer PRIVATE fheco)

set(SOURCE_FILE_2 ${CMAKE_SOURCE_DIR}/benchmarks/utils.cpp)
set(DESTINATION_FILE_2 ${CMAKE_SOURCE_DIR}/build/benchmarks/single_conv_layer/he/utils.cpp)
set(SOURCE_FILE_3 ${CMAKE_SOURCE_DIR}/benchmarks/utils.hpp)
set(DESTINATION_FILE_3 ${CMAKE_SOURCE_DIR}/build/benchmarks/single_conv_layer/he/utils.hpp)
set(SOURCE_FILE_4 ${CMAKE_SOURCE_DIR}/benchmarks/single_conv_layer/he/CMakeLists.txt)
set(DESTINATION_FILE_4 ${CMAKE_SOURCE_DIR}/build/benchmarks/single_conv_layer/he/CMakeLists.txt)
set(SOURCE_FILE_5 ${CMAKE_SOURCE_DIR}/benchmarks/single_conv_layer/fhe_io_example.txt)
set(DESTINATION_FILE_5 ${CMAKE_SOURCE_DIR}/build/benchmarks/single_conv_layer/fhe_io_example.txt)

add_custom_target(copy_utils_cpp_single_conv_layer ALL
    COMMAND ${CMAKE_COMMAND} -E copy ${SOURCE_FILE_2} ${DESTINATION_FILE_2}
    COMMENT "Copying utils.cpp for single_conv_layer")
add_custom_target(copy_utils_hpp_single_conv_layer ALL
    COMMAND ${CMAKE_COMMAND} -E copy ${SOURCE_FILE_3} ${DESTINATION_FILE_3}
    COMMENT "Copying utils.hpp for single_conv_layer")
add_custom_target(copy_he_cmake_single_conv_layer ALL
    COMMAND ${CMAKE_COMMAND} -E copy ${SOURCE_FILE_4} ${DESTINATION_FILE_4}
    COMMENT "Copying he/CMakeLists.txt for single_conv_layer")
add_custom_target(copy_io_single_conv_layer ALL
    COMMAND ${CMAKE_COMMAND} -E copy ${SOURCE_FILE_5} ${DESTINATION_FILE_5}
    COMMENT "Copying fhe_io_example.txt for single_conv_layer")
