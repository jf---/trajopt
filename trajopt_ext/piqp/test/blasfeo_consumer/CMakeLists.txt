cmake_minimum_required(VERSION 3.15)
project(piqp_blasfeo_consumer LANGUAGES CXX)

# Resolves PIQP's BLASFEO dependency in config mode through blasfeo_DIR
find_package(piqp REQUIRED)

get_target_property(PIQP_INTERFACE_DEFINITIONS piqp::piqp INTERFACE_COMPILE_DEFINITIONS)
if(NOT
   "PIQP_HAS_BLASFEO"
   IN_LIST
   PIQP_INTERFACE_DEFINITIONS)
  message(FATAL_ERROR "PIQP found at ${piqp_DIR} was not built with BLASFEO (no PIQP_HAS_BLASFEO on piqp::piqp)")
endif()

add_executable(${PROJECT_NAME} piqp_blasfeo_consumer.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE piqp::piqp)
