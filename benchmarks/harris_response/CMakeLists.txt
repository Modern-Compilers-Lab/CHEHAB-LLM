file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/benchmarks/harris_response/he)
add_executable(harris_response harris_response.cpp)
target_link_libraries(harris_response PRIVATE fheco)

set(SOURCE_FILE_2 ${CMAKE_SOURCE_DIR}/benchmarks/utils.cpp)
set(DESTINATION_FILE_2 ${CMAKE_SOURCE_DIR}/build/benchmarks/harris_response/he/utils.cpp)
set(SOURCE_FILE_3 ${CMAKE_SOURCE_DIR}/benchmarks/utils.hpp)
set(DESTINATION_FILE_3 ${CMAKE_SOURCE_DIR}/build/benchmarks/harris_response/he/utils.hpp)
set(SOURCE_FILE_4 ${CMAKE_SOURCE_DIR}/benchmarks/harris_response/he/CMakeLists.txt)
set(DESTINATION_FILE_4 ${CMAKE_SOURCE_DIR}/build/benchmarks/harris_response/he/CMakeLists.txt)
set(SOURCE_FILE_5 ${CMAKE_SOURCE_DIR}/benchmarks/harris_response/fhe_io_example.txt)
set(DESTINATION_FILE_5 ${CMAKE_SOURCE_DIR}/build/benchmarks/harris_response/fhe_io_example.txt)

add_custom_target(copy_utils_cpp_harris_response ALL
    COMMAND ${CMAKE_COMMAND} -E copy ${SOURCE_FILE_2} ${DESTINATION_FILE_2}
    COMMENT "Copying utils.cpp for harris_response")
add_custom_target(copy_utils_hpp_harris_response ALL
    COMMAND ${CMAKE_COMMAND} -E copy ${SOURCE_FILE_3} ${DESTINATION_FILE_3}
    COMMENT "Copying utils.hpp for harris_response")
add_custom_target(copy_he_cmake_harris_response ALL
    COMMAND ${CMAKE_COMMAND} -E copy ${SOURCE_FILE_4} ${DESTINATION_FILE_4}
    COMMENT "Copying he/CMakeLists.txt for harris_response")
add_custom_target(copy_io_harris_response ALL
    COMMAND ${CMAKE_COMMAND} -E copy ${SOURCE_FILE_5} ${DESTINATION_FILE_5}
    COMMENT "Copying fhe_io_example.txt for harris_response")
