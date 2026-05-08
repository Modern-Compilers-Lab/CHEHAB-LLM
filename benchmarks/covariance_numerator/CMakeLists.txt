file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/benchmarks/covariance_numerator/he)
add_executable(covariance_numerator covariance_numerator.cpp)
target_link_libraries(covariance_numerator PRIVATE fheco)

set(SOURCE_FILE_2 ${CMAKE_SOURCE_DIR}/benchmarks/utils.cpp)
set(DESTINATION_FILE_2 ${CMAKE_SOURCE_DIR}/build/benchmarks/covariance_numerator/he/utils.cpp)
set(SOURCE_FILE_3 ${CMAKE_SOURCE_DIR}/benchmarks/utils.hpp)
set(DESTINATION_FILE_3 ${CMAKE_SOURCE_DIR}/build/benchmarks/covariance_numerator/he/utils.hpp)
set(SOURCE_FILE_4 ${CMAKE_SOURCE_DIR}/benchmarks/covariance_numerator/he/CMakeLists.txt)
set(DESTINATION_FILE_4 ${CMAKE_SOURCE_DIR}/build/benchmarks/covariance_numerator/he/CMakeLists.txt)
set(SOURCE_FILE_5 ${CMAKE_SOURCE_DIR}/benchmarks/covariance_numerator/fhe_io_example.txt)
set(DESTINATION_FILE_5 ${CMAKE_SOURCE_DIR}/build/benchmarks/covariance_numerator/fhe_io_example.txt)

add_custom_target(copy_utils_cpp_covariance_numerator ALL
    COMMAND ${CMAKE_COMMAND} -E copy ${SOURCE_FILE_2} ${DESTINATION_FILE_2}
    COMMENT "Copying utils.cpp for covariance_numerator")
add_custom_target(copy_utils_hpp_covariance_numerator ALL
    COMMAND ${CMAKE_COMMAND} -E copy ${SOURCE_FILE_3} ${DESTINATION_FILE_3}
    COMMENT "Copying utils.hpp for covariance_numerator")
add_custom_target(copy_he_cmake_covariance_numerator ALL
    COMMAND ${CMAKE_COMMAND} -E copy ${SOURCE_FILE_4} ${DESTINATION_FILE_4}
    COMMENT "Copying he/CMakeLists.txt for covariance_numerator")
add_custom_target(copy_io_covariance_numerator ALL
    COMMAND ${CMAKE_COMMAND} -E copy ${SOURCE_FILE_5} ${DESTINATION_FILE_5}
    COMMENT "Copying fhe_io_example.txt for covariance_numerator")
